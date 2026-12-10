"""Experimental module-local HalfRankK decode/average/AdamW CUDA graphs.

No communication is captured. The caller must enqueue the existing AG wait on
the current compute stream before run(). CPU step bookkeeping is deliberately
outside replay. Capture/warmup never numerically updates live tensors.
"""
import math
from types import SimpleNamespace
import torch
import helix_nvtx


def adam_step_size(group, next_step):
    beta1, beta2 = group['betas']
    return group['lr'] * math.sqrt(1 - beta2 ** next_step) / (1 - beta1 ** next_step)


def tensor_signature(t):
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device))


@torch.no_grad()
def execute(entries, coefficients, world_size):
    """GPU body only; no CPU step increments, metadata or live dict mutations."""
    for i, entry in enumerate(entries):
        if entry.factor is not None:
            with helix_nvtx.range('factor_load_copy', name=entry.name):
                target = entry.p_factor if entry.factor == 'p' else entry.q_factor
                target.copy_(entry.packed.view_as(target))
            with helix_nvtx.range('reconstruct_matmul', name=entry.name):
                grad = (entry.p_factor @ entry.q_factor.t()).view_as(entry.param)
        else:
            grad = entry.packed.view_as(entry.param)
        with helix_nvtx.range('gradient_average', name=entry.name):
            grad.div_(world_size)
        with helix_nvtx.range('optimizer_update', name=entry.name):
            group = entry.group
            beta1, beta2 = group['betas']
            if group['weight_decay'] != 0:
                entry.param.mul_(1 - group['lr'] * group['weight_decay'])
            entry.mean.mul_(beta1).add_(grad, alpha=1 - beta1)
            entry.square.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            entry.square.clamp_(min=0.0)
            denom = entry.square.sqrt().add(group['eps'])
            update = entry.mean / denom
            # Tensor coefficient is refreshed each replay. Keeps multiply/add in
            # one kernel; unlike alpha=Python-float it isn't frozen by capture.
            entry.param.addcmul_(update, coefficients[i], value=-1)


def scratch_entries(entries):
    """Clones include packed dense inputs (averaging modifies those in-place)."""
    result = []
    for e in entries:
        result.append(SimpleNamespace(
            name=e.name, factor=e.factor, group=e.group,
            param=e.param.detach().clone(), mean=e.mean.clone(), square=e.square.clone(),
            packed=e.packed.clone(),
            p_factor=torch.empty_strided(e.p_factor.shape, e.p_factor.stride(), device=e.p_factor.device,
                                        dtype=e.p_factor.dtype).copy_(e.p_factor) if e.p_factor is not None else None,
            q_factor=torch.empty_strided(e.q_factor.shape, e.q_factor.stride(), device=e.q_factor.device,
                                        dtype=e.q_factor.dtype).copy_(e.q_factor) if e.q_factor is not None else None))
    return result


class ModuleUpdatePlan:
    def __init__(self, entries, world_size):
        self.entries = entries
        self.world_size = world_size
        device = entries[0].param.device
        self.compute_stream = torch.cuda.current_stream(device).cuda_stream
        self.coefficients = torch.ones(len(entries), device=device, dtype=torch.float32)
        # Reusing pinned memory requires waiting for its previous async H2D,
        # NOT for the whole graph. A two-slot ring keeps this out of most calls.
        self.host_slots = [torch.empty(len(entries), dtype=torch.float32, pin_memory=True) for _ in range(2)]
        self.copy_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.copy_pending = [False, False]
        self.slot = 0
        self.graph = torch.cuda.CUDAGraph()
        self.replays = 0
        scratch = scratch_entries(entries)
        stream = torch.cuda.Stream(device=device)
        # One-time setup only. No in-flight NCCL work may overlap capture setup.
        torch.cuda.synchronize(device)
        with torch.cuda.stream(stream):
            for _ in range(3):
                execute(scratch, self.coefficients, world_size)
        stream.synchronize()
        with torch.cuda.graph(self.graph, stream=stream):
            execute(entries, self.coefficients, world_size)
        # Capture records GPU work; it does not execute the parameter updates.
        torch.cuda.current_stream(device).wait_stream(stream)

    def replay(self):
        if torch.cuda.current_stream(self.coefficients.device).cuda_stream != self.compute_stream:
            raise RuntimeError('Module update graphs must replay on the original compute stream')
        slot = self.slot
        if self.copy_pending[slot]:
            self.copy_events[slot].synchronize()
        steps = []
        for i, e in enumerate(self.entries):
            step = e.state['step']
            if not isinstance(step, int) or isinstance(step, bool) or step < 0:
                raise RuntimeError('Graph AdamW expects a nonnegative Python integer step')
            steps.append(step + 1)
            self.host_slots[slot][i] = adam_step_size(e.group, step + 1)
        self.coefficients.copy_(self.host_slots[slot], non_blocking=True)
        self.copy_events[slot].record(torch.cuda.current_stream(self.coefficients.device))
        self.copy_pending[slot] = True
        self.graph.replay()
        for e, step in zip(self.entries, steps):
            e.state['step'] = step
            e.param.grad = None
        self.slot = (slot + 1) % len(self.host_slots)
        self.replays += 1


class ForwardUpdateGraphs:
    def __init__(self, optimizer, world_size, rank_id):
        self.optimizer = optimizer
        self.world_size = world_size
        self.rank_id = rank_id
        self.plans = {}
        compression = optimizer._compression
        from compression import HalfRankKReducer
        if not isinstance(compression, HalfRankKReducer):
            raise ValueError('forward_update_graph=module requires HalfRankK')
        if compression.rank_schedule is not None or compression.update_norm_stable_rank:
            raise ValueError('forward_update_graph=module requires fixed compression rank')
        if (optimizer._refresh_k or optimizer._ag_submit_mode not in ('all', 'hook')
                or not optimizer._event_sync_enabled):
            raise ValueError('forward_update_graph=module requires refresh_k=0, ag_submit_mode=all/hook, event_sync=1')
        if not torch.cuda.is_available():
            raise ValueError('forward_update_graph=module requires CUDA')

    def _entries(self, module_name, group_idx):
        opt = self.optimizer
        compression = opt._compression
        factor = opt._active_compression_factor
        opt._prepare_active_compression_layout(opt._num_steps - 1, factor)
        offsets = opt._compression_offsets_for_factor(factor)
        buffers, _ = opt._compression_buffers_for_factor(factor)
        entries = []
        for param in opt._module_direct_parameters[module_name]:
            if not param.is_cuda or param.dtype != torch.float32 or not param.is_contiguous():
                raise ValueError('Graph prototype requires contiguous CUDA FP32 parameters')
            group = opt.param_to_group[param]
            if 'momentum' in group:
                raise ValueError('Graph prototype implements AdamW only')
            name = opt._param_names[param]
            state = opt.state[param]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(param)
                state['exp_avg_sq'] = torch.zeros_like(param)
            own_group, start, _ = offsets[name]
            if own_group != group_idx:
                raise RuntimeError('Parameter/group layout mismatch')
            low_rank = compression.should_compress_tensor(param, name=name)
            pf = qf = None
            if low_rank:
                key = (name, tuple(param.shape))
                r = compression.rank_memory[key]
                pf = compression.p_memory[key][:, :r]
                qf = compression.q_memory[key][:, :r]
                count = pf.numel() if factor == 'p' else qf.numel()
            else:
                count = param.numel()
            packed = buffers[group_idx][start:start + count]
            entries.append(SimpleNamespace(name=name, param=param, group=dict(group), state=state,
                                            mean=state['exp_avg'], square=state['exp_avg_sq'], packed=packed,
                                            factor=factor if low_rank else None, p_factor=pf, q_factor=qf))
        return entries

    @staticmethod
    def signature(entries):
        return tuple((e.name, e.factor, tuple(tensor_signature(t) for t in
                     (e.param, e.mean, e.square, e.packed) + ((e.p_factor, e.q_factor) if e.factor else ())),
                     e.group['lr'], tuple(e.group['betas']), e.group['eps'], e.group['weight_decay'], id(e.state)) for e in entries)

    def run(self, module_name, group_idx):
        if torch.is_autocast_enabled():
            raise ValueError('This FP32 graph prototype does not support autocast')
        entries = self._entries(module_name, group_idx)
        key = (module_name, self.optimizer._active_compression_factor)
        signature = (self.optimizer._ag_submit_mode, torch.backends.cuda.matmul.allow_tf32,
                     self.signature(entries))
        if key not in self.plans:
            with helix_nvtx.range('forward_graph_capture', module_name=module_name, group_idx=group_idx):
                plan = ModuleUpdatePlan(entries, self.world_size)
            self.plans[key] = (signature, plan)
            if self.rank_id == 0:
                print('[Forward graph] captured module=%s factor=%s params=%d' %
                      (module_name, key[1], len(entries)), flush=True)
        expected, plan = self.plans[key]
        if signature != expected:
            raise RuntimeError('Graph input/state pointers, layouts or AdamW hyperparameters changed; rebuild optimizer for this prototype')
        with helix_nvtx.range('forward_graph_replay', module_name=module_name, group_idx=group_idx,
                              factor=key[1], consume_step=self.optimizer._num_steps):
            plan.replay()
