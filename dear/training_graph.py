"""Experimental static DeAR training steps, with NCCL inside P/Q CUDA graphs.

One graph consumes the previous factor and produces the current factor. The
existing autograd hooks submit encoding/RS DURING backward, never in a post-BP
loop. Python bookkeeping and dynamic Adam coefficients stay outside capture.
"""
import hashlib
import json
import os
from pathlib import Path

import torch
import helix_nvtx
from forward_update_graph import ForwardUpdateGraphs, adam_step_size, execute, tensor_signature


def factor_pair(step):
    return ('q', 'p') if step % 2 == 0 else ('p', 'q')


def validate_schedule(trace, groups, modules, module_groups=None):
    """Check recorded CPU submission dependencies, not GPU wall-clock times."""
    encoded, packed, gradients, submitted, updated = set(), set(), set(), [], []
    gathered, waited = [], set()
    for kind, value in trace:
        if kind == 'ag':
            if value != len(gathered) or value >= len(groups):
                raise RuntimeError('AG must be submitted once in ascending group order')
            gathered.append(value)
        elif kind == 'ag_wait':
            if value not in gathered or value in waited:
                raise RuntimeError('Each AG consumer wait must follow its submission exactly once')
            waited.add(value)
        elif kind == 'update':
            if module_groups is not None and module_groups[value] not in waited:
                raise RuntimeError('Module update must follow its own AG consumer wait')
            if value in updated:
                raise RuntimeError('Training graph updated a module twice: ' + value)
            updated.append(value)
        elif kind == 'gradient':
            if value in gradients:
                raise RuntimeError('Training graph gradient hook ran twice: ' + value)
            gradients.add(value)
        elif kind == 'encoded':
            if value not in gradients or value in encoded:
                raise RuntimeError('Encoding must follow exactly one gradient hook')
            encoded.add(value)
        elif kind == 'packed':
            if value not in encoded or value in packed:
                raise RuntimeError('Packing must follow exactly one encoding')
            packed.add(value)
        elif kind == 'rs':
            if value in submitted or not set(groups[value]).issubset(packed):
                raise RuntimeError('RS submitted before all group inputs were encoded')
            submitted.append(value)
    expected = {name for group in groups for name in group}
    if encoded != expected or packed != expected or gradients != expected or set(submitted) != set(range(len(groups))):
        raise RuntimeError('Missing gradient/encoding/RS in the static training step')
    if set(updated) != set(modules) or len(updated) != len(modules):
        raise RuntimeError('Not every registered module was updated exactly once')
    if gathered != list(range(len(groups))):
        raise RuntimeError('AG must be submitted once in ascending group order')
    if module_groups is not None and waited != set(range(len(groups))):
        raise RuntimeError('Every AG group needs its own consumer wait')
    return submitted


def contract_digest(contract):
    payload = json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()
    digest = hashlib.sha256(payload).digest()
    return [int.from_bytes(digest[i:i+4], 'little') for i in range(0, 32, 4)]


class TrainingGraphs:
    def __init__(self, optimizer, model, loss_fn, rs, ag, world_size, rank_id,
                 mode='full', warmup_steps=4):
        if mode not in ('eager', 'full') or warmup_steps < 4 or warmup_steps % 2:
            raise ValueError('training_graph requires eager/full and an even warmup >= 4')
        if optimizer._forward_update_graphs is not None:
            raise ValueError('Disable forward_update_graph before enabling training_graph')
        if optimizer._overlap_profiler.enabled or optimizer.exclude_allgather or optimizer.exclude_reducescatter:
            raise ValueError('Training graphs require the uninstrumented full RS/AG algorithm')
        for communication in (rs, ag):
            if communication._nstreams != 1 or not communication._event_sync_enabled:
                raise ValueError('Training graphs require one event-synchronized RS and AG stream')
            for method in ('waitCurrentStream', 'waitEventOnCurrentStream', 'clearEvents', 'allGather'):
                if not hasattr(communication.merged_comm, method):
                    raise ValueError('comm_core lacks training graph event support: ' + method)
        if world_size < 1 or not model.training:
            raise ValueError('Training graph requires model.train() and a valid world size')
        if getattr(model, 'is_gradient_checkpointing', False):
            raise ValueError('Activation checkpointing is not supported by this prototype')
        self.opt, self.model, self.loss_fn = optimizer, model, loss_fn
        self.rs, self.ag = rs, ag
        self.world_size, self.rank_id, self.mode = world_size, rank_id, mode
        self.warmup_steps, self.warmups = warmup_steps, 0
        # Reuse the production fixed-layout decoder adapter, without building
        # nested module graphs or calling ModuleUpdatePlan.replay().
        self.builder = ForwardUpdateGraphs(optimizer, world_size, rank_id)
        self.stream = torch.cuda.Stream()
        self.device = next(model.parameters()).device
        self.executing = False
        self.started = False
        self.plans, self.warmup_traces = {}, {}
        self.batch, self.input_signature = None, None
        self.trace, self.entries, self.slices = [], {}, {}
        self.params = list(optimizer._register_parameters)
        if len({id(p) for p in self.params}) != len(self.params):
            raise ValueError('Training graph requires unique registered parameter objects')
        if {id(p) for p in self.params} != {id(p) for p in model.parameters() if p.requires_grad}:
            raise ValueError('All trainable parameters must participate in the DeAR hooks')
        self.coefficients = torch.empty(len(self.params), device=self.device, dtype=torch.float32)
        self.host = [torch.empty(len(self.params), pin_memory=True, dtype=torch.float32) for _ in range(2)]
        self.copy_done = [torch.cuda.Event() for _ in range(2)]
        self.pending, self.slot = [False, False], 0
        optimizer._training_graph_controller = self

    def ready(self):
        # Both compressed P/Q memories and both NCCL layouts must already have
        # been exercised by real eager training, including the delayed update.
        return self.opt._num_steps > self.opt._compression.warmup_steps + 2

    def note(self, kind, value):
        if self.executing:
            self.trace.append((kind, value))

    def update_module(self, name, group_idx):
        self.note('update', name)
        entries = self.entries[name]
        if self.opt._module_group_idx[name][0] != group_idx:
            raise RuntimeError('Module changed communication group')
        execute(entries, self.coefficients[self.slices[name]], self.world_size)

    def _reset_flags(self):
        opt = self.opt
        opt._ag_group_handles = [None] * opt._num_groups
        opt._ag_wait_enqueued = [False] * opt._num_groups
        opt._rs_group_handles = [None] * opt._num_groups
        opt._rs_launch_order = []
        opt._param_group_flags = [[0] * len(g) for g in opt._param_group_flags]
        opt._module_group_flags = [0] * opt._num_groups
        opt._step_update_done = False

    def _input_key(self, batch):
        return tuple((k, tuple(v.shape), tuple(v.stride()), str(v.dtype), str(v.device))
                     for k, v in sorted(batch.items()))

    def _initialize(self, batch):
        # This is a one-time boundary, before capture. Drain pending eager AG;
        # its previous RS shards are still valid, so AG may be reissued once.
        torch.cuda.synchronize(self.device)
        self.rs.clear_synchronized()
        self.ag.clear_synchronized()
        self._reset_flags()
        if any(not v.is_cuda or v.device != self.device for v in batch.values()):
            raise ValueError('Static training inputs must reside on the model CUDA device')
        self.batch = {k: v.detach().clone() for k, v in batch.items()}
        self.input_signature = self._input_key(batch)
        self.all_entries = {}
        self.all_signatures = {}
        for factor in ('p', 'q'):
            self.opt._active_compression_factor = factor
            entries, slices, offset = {}, {}, 0
            for name in self.opt._module_direct_parameters:
                entries[name] = self.builder._entries(name, self.opt._module_group_idx[name][0])
                slices[name] = slice(offset, offset + len(entries[name]))
                offset += len(entries[name])
            assert offset == len(self.params)
            self.all_entries[factor] = entries
            self.slices = slices
            self.all_signatures[factor] = self._state_signature(entries)
        self.ordered_entries = [e for entries in self.all_entries['p'].values() for e in entries]
        self.started = True

    def _state_signature(self, entries):
        codec = self.opt._compression
        buffers = tuple((f, tuple(tensor_signature(t) for group in
                         self.opt._compression_buffers_for_factor(f) for t in group)) for f in ('p', 'q'))
        return (self.opt._ag_submit_mode,
                tuple((n, m.training) for n, m in self.model.named_modules()),
                torch.backends.cuda.matmul.allow_tf32,
                tuple((n, ForwardUpdateGraphs.signature(v)) for n, v in entries.items()),
                tuple((str(k), tensor_signature(v)) for k, v in sorted(codec.residuals.items())),
                tuple((n, tensor_signature(v)) for n, v in self.model.named_buffers()), buffers)

    def _prepare_coefficients(self):
        slot = self.slot
        if self.pending[slot]:
            self.copy_done[slot].synchronize()
        next_steps = []
        for i, entry in enumerate(self.ordered_entries):
            # Read live groups, since a captured Python dict would hide LR changes.
            group = self.opt.param_to_group[entry.param]
            if group != entry.group:
                raise RuntimeError('AdamW hyperparameters changed; restart graph experiment')
            step = entry.state['step']
            if not isinstance(step, int) or isinstance(step, bool) or step < 0:
                raise RuntimeError('Training graph AdamW requires nonnegative Python steps')
            next_steps.append(step + 1)
            self.host[slot][i] = adam_step_size(group, step + 1)
        self.coefficients.copy_(self.host[slot], non_blocking=True)
        self.copy_done[slot].record()
        self.pending[slot] = True
        self.slot = 1 - slot
        return next_steps

    def _agree_capture(self, step, factor):
        """Uniform collective decision on every rank BEFORE entering capture."""
        contract = dict(step=step, factor=factor, inputs=self.input_signature,
                        ag_submit_mode=self.opt._ag_submit_mode,
                        groups=self.opt._compression_param_groups,
                        trace=self.warmup_traces[factor])
        values = contract_digest(contract)
        send = torch.tensor(values, device=self.device, dtype=torch.int64)
        recv = torch.empty(len(values) * self.world_size, device=self.device, dtype=torch.int64)
        # An out-of-capture control collective, not part of the measured step.
        self.ag.merged_comm.waitCurrentStream()
        self.ag.merged_comm.allGather(send, recv)
        self.ag.merged_comm.synchronize()
        self.ag.clear_synchronized()
        rows = recv.view(self.world_size, -1).cpu().tolist()
        if any(row != values for row in rows):
            raise RuntimeError('Ranks disagree on graph step, shapes or hook/collective schedule')

    def _execute(self, step):
        opt = self.opt
        self._reset_flags()
        consume, produce = factor_pair(step)
        opt._active_compression_factor = consume
        opt._prepare_active_compression_layout(step - 1, consume)
        self.entries = self.all_entries[consume]
        self.trace = []
        self.executing = True
        try:
            # Both side streams fork from the capture origin. No CPU waits and
            # no imports/stream allocation/communicator creation inside capture.
            self.ag.merged_comm.waitCurrentStream()
            self.rs.merged_comm.waitCurrentStream()
            # hook mode seeds group zero; the unchanged forward hooks enqueue
            # each following AG during warmup/capture. Replay retains their GPU
            # work and event edges, without running Python hooks again.
            initial_groups = range(opt._num_groups) if opt._ag_submit_mode == 'all' else (0,)
            for group_idx in initial_groups:
                opt._allgather_one_group(group_idx)
            for p in self.params:
                p.grad = None
            loss = self.loss_fn(self.batch)
            self.note('forward_loss_done', '')
            loss.backward()  # production grad hooks encode/pack/submit RS here
            self.note('backward_done', '')
            if len(opt._rs_launch_order) != opt._num_groups:
                raise RuntimeError('Every communication group must issue exactly one RS')
            # Rejoin RS into the capturing compute stream before capture ends.
            # AG is already joined by the original per-group forward waits.
            if not self.rs.wait_event_on_current_stream(opt._rs_launch_order[-1][1]):
                raise RuntimeError('Cannot join RS back into the training graph origin')
            if not all(opt._ag_wait_enqueued):
                raise RuntimeError('An AG side branch was not joined by its forward consumer')
            validate_schedule(self.trace, opt._compression_param_groups, self.entries,
                              {name: opt._module_group_idx[name][0] for name in self.entries})
            self.rs.clear_synchronized()
            self.ag.clear_synchronized()
            return loss
        finally:
            self.executing = False

    def _write_audit(self):
        report_dir = os.environ.get('HELIX_REPORT_DIR')
        if not report_dir:
            return
        root = Path(report_dir)
        root.mkdir(parents=True, exist_ok=True)
        payload = dict(mode=self.mode, rank=self.rank_id, ag_submit_mode=self.opt._ag_submit_mode,
                       timing_basis='capture-time CPU submission order, not GPU execution times',
                       plans={f: dict(capture_step=p['step'], trace=p['trace']) for f,p in self.plans.items()})
        (root / ('training_graph_rank%d.json' % self.rank_id)).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    def run(self, batch):
        if not self.ready() or torch.is_autocast_enabled() or not torch.is_grad_enabled():
            raise RuntimeError('Training graph requires steady-state FP32 training with grad enabled')
        if not self.started:
            self._initialize(batch)
        if self._input_key(batch) != self.input_signature:
            raise RuntimeError('Training input shape/stride/dtype/device changed')
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        step = self.opt._num_steps
        consume, factor = factor_pair(step)
        self.entries = self.all_entries[consume]
        # Rebuild views for pointer/layout checks; never silently use a stale
        # signature if optimizer state or compression storage was replaced.
        # _entries reads the active factor; select the expected consume phase.
        self.opt._active_compression_factor = consume
        fresh = {n: self.builder._entries(n, self.opt._module_group_idx[n][0]) for n in self.entries}
        if self._state_signature(fresh) != self.all_signatures[consume]:
            raise RuntimeError('Training graph parameter/factor/state layout changed')
        with torch.cuda.stream(self.stream):
            for name, value in batch.items():
                self.batch[name].copy_(value)
            next_steps = self._prepare_coefficients()
            if self.mode == 'eager' or self.warmups < self.warmup_steps:
                with helix_nvtx.range('training_graph_warmup', step=step, factor=factor):
                    loss = self._execute(step)
                trace = list(self.trace)
                if factor in self.warmup_traces and trace != self.warmup_traces[factor]:
                    raise RuntimeError('Warmup hook order is not static')
                self.warmup_traces[factor] = trace
                self.warmups += 1
            else:
                if factor not in self.plans:
                    self._agree_capture(step, factor)
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with helix_nvtx.range('training_graph_capture', step=step, factor=factor):
                        with torch.cuda.graph(graph, stream=self.stream):
                            loss = self._execute(step)
                    trace = list(self.trace)
                    if trace != self.warmup_traces[factor]:
                        raise RuntimeError('Captured hook order differs from the warmed schedule')
                    self.plans[factor] = dict(graph=graph, loss=loss, trace=trace, step=step)
                    self._write_audit()
                    if self.rank_id == 0:
                        print('[Training graph] captured produce=%s consume=%s step=%d groups=%d' %
                              (factor, consume, step, self.opt._num_groups), flush=True)
                with helix_nvtx.range('training_graph_replay', step=step, factor=factor):
                    self.plans[factor]['graph'].replay()
                loss = self.plans[factor]['loss']
            # Capture did not perform a training update. This advance occurs
            # exactly once after a real eager launch or graph replay was queued.
            for entry, value in zip(self.ordered_entries, next_steps):
                entry.state['step'] = value
            self.opt._num_steps = step + 1
            self.opt._active_compression_factor = factor
            self._reset_flags()
        caller.wait_stream(self.stream)
        return loss
