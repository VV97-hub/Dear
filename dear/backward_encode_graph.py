"""Per-compressed-tensor HalfRankK graphs. BP and NCCL remain eager.

The required gradient+residual add writes directly into a fixed workspace.
Dense parameters stay on the original pack path, and compressed parameters
replay as soon as their own gradient is ready. P/Q captures are built at the
post-BP barrier; bootstrap uses the original per-parameter implementation.
"""
from types import SimpleNamespace
import torch
import os
import json
from pathlib import Path
import helix_nvtx
from forward_update_graph import tensor_signature


@torch.no_grad()
def prepare_input(entry, grad):
    # Preserve arbitrary input strides: reshape the fixed outputs, not grad.
    # This replaces the old grad->static copy plus graph-internal residual add.
    torch.add(grad, entry.residual.view_as(grad), out=entry.work.view_as(grad))


@torch.no_grad()
def execute(entries, factor, orthogonalize):
    for e in entries:
        if factor == 'p':
            orthogonalize(e.q)
            e.p.copy_(e.work @ e.q)
            value = e.p.contiguous().clone()
        else:
            orthogonalize(e.p)
            e.q.copy_(e.work.t() @ e.p)
            value = e.q.contiguous().clone()
        e.residual.copy_(e.work - e.p @ e.q.t())
        e.packed.copy_(value.reshape(-1))
        if e.padding.numel():
            e.padding.zero_()


def scratch_entries(entries):
    def clone_factor(t):
        if t is None:
            return None
        return torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype).copy_(t)
    return [SimpleNamespace(name=e.name, work=e.work.clone(),
                p=clone_factor(e.p), q=clone_factor(e.q),
                residual=None if e.residual is None else e.residual.clone(),
                packed=e.packed.clone(), padding=e.padding.clone()) for e in entries]


class ModuleEncodePlan:
    def __init__(self, entries, factor, orthogonalize):
        self.entries = entries
        self.stream = torch.cuda.current_stream(entries[0].work.device).cuda_stream
        self.graph = torch.cuda.CUDAGraph()
        # Caller has synchronized all in-flight RS before any capture setup.
        scratch = scratch_entries(entries)
        stream = torch.cuda.Stream(device=entries[0].work.device)
        stream.wait_stream(torch.cuda.current_stream(entries[0].work.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                execute(scratch, factor, orthogonalize)
        stream.synchronize()
        with torch.cuda.graph(self.graph, stream=stream):
            execute(entries, factor, orthogonalize)
        torch.cuda.current_stream(entries[0].work.device).wait_stream(stream)

    def replay(self):
        if torch.cuda.current_stream(self.entries[0].work.device).cuda_stream != self.stream:
            raise RuntimeError('Backward module graphs require the original compute stream')
        self.graph.replay()


class BackwardEncodeGraphs:
    def __init__(self, opt, rank_id):
        from compression import HalfRankKReducer
        codec = opt._compression
        if (not isinstance(codec, HalfRankKReducer) or codec.rank_schedule is not None
                or codec.update_norm_stable_rank or opt._refresh_k
                or not opt._event_sync_enabled):
            raise ValueError('backward_encode_graph=module requires fixed HalfRankK, refresh_k=0, event_sync=1')
        self.opt, self.rank_id = opt, rank_id
        self.plans, self.workspaces, self.owners = {}, {}, {}
        self.parameters, self.compressed = {}, set()
        self.step = None
        self.seen, self.done = set(), set()
        self.expected = {}
        self.input_streams = {}
        self.captures = self.replays = 0
        self.compute_stream = None

    def _initialize(self):
        for module, params in self.opt._module_direct_parameters.items():
            self.expected[module] = tuple(self.opt._param_names[p] for p in params)
            for p in params:
                name = self.opt._param_names[p]
                if name in self.owners:
                    raise RuntimeError('Backward graph parameter has multiple module owners')
                self.owners[name] = module
                self.parameters[name] = p
                if self.opt._compression.should_compress_tensor(p, name=name):
                    self.compressed.add(name)

    def _entries(self, name, factor):
        opt, codec = self.opt, self.opt._compression
        offsets = opt._compression_offsets_for_factor(factor)
        buffers, _ = opt._compression_buffers_for_factor(factor)
        param = self.parameters[name]
        key = (name, tuple(param.shape))
        r = codec.rank_memory[key]
        p, q = codec.p_memory[key][:, :r], codec.q_memory[key][:, :r]
        count = p.numel() if factor == 'p' else q.numel()
        group, start, end = offsets[name]
        return [SimpleNamespace(name=name, work=self.workspaces[name], p=p, q=q,
            residual=codec.residuals[key], packed=buffers[group][start:start+count],
            padding=buffers[group][start+count:end])]

    @staticmethod
    def signature(entries):
        return tuple((e.name, tuple(None if t is None else tensor_signature(t) for t in
                     (e.work, e.p, e.q, e.residual, e.packed, e.padding))) for e in entries)

    def on_gradient(self, param, grad):
        if torch.is_autocast_enabled() or grad.dtype != torch.float32 or not grad.is_cuda:
            raise RuntimeError('Backward module graphs require CUDA FP32 gradients without autocast')
        if not self.owners:
            self._initialize()
        opt = self.opt
        if self.step is None:
            self.step = opt._num_steps
        if self.step != opt._num_steps:
            raise RuntimeError('Backward graph batch was not finalized')
        name = opt._param_names[param]
        if name in self.seen:
            raise RuntimeError('Repeated gradient hook / accumulation is not supported: '+name)
        stream = torch.cuda.current_stream(grad.device).cuda_stream
        if self.compute_stream is None:
            self.compute_stream = stream
        if self.compute_stream != stream:
            raise RuntimeError('Backward module graphs require one compute stream')
        if grad.shape != param.shape:
            raise RuntimeError('Backward gradient stream or shape changed: '+name)
        self.seen.add(name)
        if name not in self.compressed:
            # Caller packs directly and uses the unchanged per-group RS gate.
            return False
        if name not in self.workspaces:
            self.workspaces[name] = torch.zeros(
                (param.shape[0], param.numel() // param.shape[0]),
                device=param.device, dtype=param.dtype)
            self.input_streams[name] = stream
        if self.input_streams[name] != stream:
            raise RuntimeError('Backward gradient stream or shape changed: '+name)
        factor = opt._compression_factor_kind(self.step)
        key = (name, factor)
        if key not in self.plans:
            # Original encoding still runs once per parameter during bootstrap.
            return False
        signature, plan = self.plans[key]
        entries = self._entries(name, factor)
        if self.signature(entries) != signature:
            raise RuntimeError('Backward graph factor/buffer layout changed: '+name)
        with helix_nvtx.range('backward_graph_prepare', name=name, factor=factor):
            prepare_input(entries[0], grad)
        with helix_nvtx.range('backward_graph_replay', name=name, module_name=self.owners[name], factor=factor):
            plan.replay()
        self.done.add(name)
        self.replays += 1
        opt._mark_encoded_and_submit_rs(name)
        return True

    def finish_step(self):
        if self.step is None:
            return
        if self.seen != set(self.owners):
            raise RuntimeError('Missing gradients for backward graphs: '+str(sorted(set(self.owners)-self.seen)))
        factor = self.opt._compression_factor_kind(self.step)
        pending = [n for n in self.parameters if n in self.compressed and (n, factor) not in self.plans]
        if pending:
            if torch.cuda.current_stream().cuda_stream != self.compute_stream:
                raise RuntimeError('Backward graph barrier must use the gradient compute stream')
            # Event-based RS->AG fences alone do not wait on the host. Capture
            # setup must not overlap outstanding NCCL work. Bootstrap cost only.
            torch.cuda.synchronize()
            for name in pending:
                entries = self._entries(name, factor)
                signature = self.signature(entries)
                plan = ModuleEncodePlan(entries, factor, self.opt._compression._orthogonalize_factor)
                self.plans[(name, factor)] = (signature, plan)
                self.captures += 1
            if self.rank_id == 0:
                print('[Backward graph] captured factor=%s step=%d tensors=%d total=%d' %
                      (factor, self.step, len(pending), self.captures), flush=True)
        elif self.done != self.compressed:
            raise RuntimeError('Not all backward encoding graphs replayed')
        report_step = bool(pending) or self.step % 100 == 0 or self.replays == len(self.compressed)
        if self.rank_id == 0 and report_step:
            print('[Backward graph] step=%d factor=%s plans=%d cumulative_replays=%d' %
                  (self.step, factor, len(self.plans), self.replays), flush=True)
        if report_step:
            report_dir = os.environ.get('HELIX_REPORT_DIR')
            if report_dir:
                root = Path(report_dir)
                root.mkdir(parents=True, exist_ok=True)
                report = dict(step=self.step, factor=factor, modules=len(self.expected),
                              compressed_tensors=len(self.compressed), input_preparation='add_residual_out',
                              plans=len(self.plans), replays=self.replays,
                              input_bytes=sum(t.numel()*t.element_size() for t in self.workspaces.values()),
                              gradient_staging_bytes=0,
                              max_memory_allocated=torch.cuda.max_memory_allocated(),
                              max_memory_reserved=torch.cuda.max_memory_reserved())
                (root/('backward_graph_rank%d.json' % self.rank_id)).write_text(json.dumps(report,indent=2))
        self.step = None
        self.seen.clear()
        self.done.clear()
