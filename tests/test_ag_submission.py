"""Execute the production scheduling methods with deterministic GPU queues.

No torch/CUDA installation needed. This tests ordering/lifetime and failure
paths, not NCCL transport, tensor numerics or GPU performance.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def extract_class(path, name, methods, namespace):
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    assert len(body) == len(methods)
    for method in body:
        method.decorator_list = []
    cls.bases = []
    cls.decorator_list = []
    cls.body = body
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(ROOT/path), 'exec'), namespace)
    return namespace[name]


class QueueComm:
    def __init__(self, log, producer=False):
        self.log = log
        self._nstreams = 1
        self._event_sync_enabled = True
        self.merged_comm = SimpleNamespace(waitEvent=lambda: None,
                                           waitEventOnCurrentStream=lambda: None,
                                           clearEvents=lambda: None)
        self._handles_by_name = {'RS': 0} if producer else {}
        self.ready = set()
        self.compute = []
        self.queue = []
        self.clears = 0

    def wait_event_from(self, producer, handle):
        assert handle in producer._handles_by_name.values()
        self.log.append(('rs_fence', handle))
        self.queue.append(('rs_fence', handle))
        return True

    def collective_async_(self, name, pad, shard, **kwargs):
        group = kwargs['group_idx']
        handle = len(self.queue)  # zero is also tested by a separate backend
        self._handles_by_name[name] = handle
        self.queue.append(('AG', handle, group, pad, shard))
        self.log.append(('submit', group))
        return handle

    def wait_event_on_current_stream(self, handle):
        if handle not in self._handles_by_name.values():
            return False
        self.compute.append(('wait', handle))
        self.log.append(('wait', handle))
        return True

    def clear_synchronized(self):
        self.clears += 1
        self._handles_by_name.clear()
        self.log.append(('clear',))

    def synchronize(self):
        self.log.append(('host_sync',))

    def clear_pending_work(self):
        # Simulate stream execution: RS must complete before any AG write.
        rs_done = False
        values = {}
        for op in self.queue:
            if op[0] == 'rs_fence':
                rs_done = True
            else:
                _, handle, group, pad, shard = op
                assert rs_done
                pad[:] = shard * 2
                values[handle] = pad[:]
        # Event destruction on the CPU must not erase already-enqueued waits.
        waited = None
        for kind, value in self.compute:
            if kind == 'wait':
                assert value in values
                waited = value
            else:
                handle, pad = value
                assert waited == handle
                assert pad == values[handle]


class AGSchedulingTests(unittest.TestCase):
    def make(self, groups=3, mode='all'):
        import os
        import time
        self.log = []
        self.rs = QueueComm(self.log, producer=True)
        self.ag = QueueComm(self.log)
        ns = dict(os=os, time=time, size=lambda: 2,
                  torch=SimpleNamespace(is_grad_enabled=lambda: True),
                  reduce_scatter_comm=self.rs, all_gather_comm=self.ag)
        cls = extract_class('dear/dopt_rsag.py', '_DistributedOptimizer',
                            {'_bp_barrier', '_allgather_one_group', '_validate_eager_ag',
                             '_forward_pre_hook', 'step'}, ns)
        obj = cls()
        obj._num_groups = groups
        obj._ag_submit_mode = mode
        obj._event_sync_enabled = True
        obj._ag_group_handles = [None] * groups
        obj._ag_wait_enqueued = [False] * groups
        obj._rs_launch_order = [(0, 0)]
        obj._rs_group_handles = [0] * groups
        obj._param_group_flags = [[1] for _ in range(groups)]
        obj._module_group_flags = [0] * groups
        obj._step_update_done = False
        obj._num_steps = 10
        obj._compression = None
        obj._active_compression_factor = None
        obj._pad_buffers = [[-1, -1] for _ in range(groups)]
        obj._shard_buffers = [[i] for i in range(groups)]
        obj._module_names = {i: str(i) for i in range(groups)}
        obj._module_group_idx = {str(i): (i, 0) for i in range(groups)}
        obj._overlap_profiler = SimpleNamespace(enabled=False, note_rs_sync=lambda **kw: None,
            note_ag_wait=lambda **kw: None, note_forward_gate=lambda **kw: None,
            mark_step_pending=lambda: None)

        def update(module, name, group):
            self.log.append(('update', group))
            # Store the wait's handle, since the final hook may clear host handles.
            handle = self.ag.compute[-1][1] if self.ag.compute else None
            self.ag.compute.append(('consume', (handle, obj._pad_buffers[group])))
        obj._update_one_module = update
        return obj

    def test_all_groups_queued_before_any_consumer_and_gpu_order_is_valid(self):
        obj = self.make()
        obj._bp_barrier()
        self.assertEqual([v for v in self.log if v[0]=='submit'], [('submit',0),('submit',1),('submit',2)])
        self.assertEqual(self.log[0][0], 'rs_fence')
        self.assertNotIn(('host_sync',), self.log)
        for group in range(3):
            obj._forward_pre_hook(group, ())
        self.assertEqual(self.ag.clears, 1)
        self.assertEqual(obj._ag_group_handles, [None]*3)
        self.ag.clear_pending_work()

    def test_out_of_order_hooks_do_not_clear_at_last_group_index(self):
        obj = self.make()
        obj._bp_barrier()
        for group in [2,0]:
            obj._forward_pre_hook(group, ())
            self.assertEqual(self.ag.clears, 0)
        obj._forward_pre_hook(1, ())
        self.assertEqual(self.ag.clears, 1)
        self.ag.clear_pending_work()

    def test_missing_or_dead_handle_aborts_before_update(self):
        for missing in [True, False]:
            with self.subTest(missing=missing):
                obj = self.make(); obj._bp_barrier()
                if missing: obj._ag_group_handles[0] = None
                else: self.ag._handles_by_name.clear()
                with self.assertRaises(RuntimeError): obj._forward_pre_hook(0, ())
                self.assertFalse(any(v[0]=='update' for v in self.log))

    def test_next_barrier_rejects_unconsumed_old_handles(self):
        obj = self.make(); obj._bp_barrier()
        before = list(self.log)
        with self.assertRaisesRegex(RuntimeError, 'Previous AG'): obj._bp_barrier()
        self.assertEqual(before, self.log)

    def test_no_duplicate_group_submission(self):
        obj = self.make(); obj._bp_barrier()
        with self.assertRaisesRegex(RuntimeError, 'already submitted'): obj._allgather_one_group(1)

    def test_no_silent_fallback_or_multi_stream_eager_execution(self):
        for field in ['event', 'backend', 'streams']:
            obj = self.make()
            if field=='event': obj._event_sync_enabled=False
            if field=='backend': del self.ag.merged_comm.waitEventOnCurrentStream
            if field=='streams': self.ag._nstreams=2
            with self.assertRaises(RuntimeError): obj._bp_barrier()
            self.assertEqual(self.log, [])

    def test_legacy_hook_mode_still_submits_one_ahead(self):
        obj=self.make(mode='hook');obj._bp_barrier()
        self.assertEqual([v for v in self.log if v[0]=='submit'], [('submit',0)])
        obj._forward_pre_hook(0, ())
        self.assertEqual([v for v in self.log if v[0]=='submit'], [('submit',0),('submit',1)])

    def test_legacy_mode_keeps_host_sync_fallback(self):
        obj=self.make(mode='hook');obj._event_sync_enabled=False
        obj._bp_barrier()
        before_hooks=sum(v[0]=='host_sync' for v in self.log)
        for group in range(3): obj._forward_pre_hook(group, ())
        self.assertEqual(sum(v[0]=='host_sync' for v in self.log)-before_hooks,3)
        self.assertEqual([v for v in self.log if v[0]=='submit'],[('submit',0),('submit',1),('submit',2)])

    def test_single_group_and_new_cycle_reset_wait_flags(self):
        obj=self.make(groups=1);obj._bp_barrier();obj._forward_pre_hook(0, ())
        self.assertEqual(obj._ag_wait_enqueued,[True])
        obj._rs_launch_order=[(0,0)];self.rs._handles_by_name={'RS':0}
        obj._bp_barrier()
        self.assertEqual(obj._ag_wait_enqueued,[False])
        self.assertEqual(obj._module_group_flags,[0])

    def test_refresh_bypasses_normal_ag_schedule(self):
        obj=self.make();obj._is_refresh_step=lambda: True
        obj._refresh_drain=lambda: self.log.append(('refresh',))
        obj.step()
        self.assertEqual(self.log,[('refresh',)])
        self.assertTrue(obj._step_update_done)
        self.assertEqual(obj._num_steps,11)

    def test_compressed_p_and_q_use_correct_group_views(self):
        for factor in ['p','q']:
            obj=self.make();obj._compression=SimpleNamespace(warmup_steps=0)
            obj._compression_factor_kind=lambda step: factor
            obj._prepare_active_compression_layout=lambda step,f: self.log.append(('layout',f))
            obj._log_comm_stats=lambda *args: None
            obj._compression_group_buffer_views_for_factor=lambda f,g: ([f,g],[g])
            obj._bp_barrier()
            self.assertEqual(obj._active_compression_factor,factor)
            self.assertEqual([v[3] for v in self.ag.queue if v[0]=='AG'],[[factor,g] for g in range(3)])


class LiveHandleTests(unittest.TestCase):
    def test_wrapper_rejects_cleared_handles_but_accepts_zero(self):
        calls=[]
        cls=extract_class('dear/tensorfusion.py','CommReduceScatter',
                          {'wait_event_on_current_stream','wait_event_from'}, {})
        obj=cls();producer=cls()
        obj.merged_comm=SimpleNamespace(waitEventOnCurrentStream=lambda h:calls.append(('wait',h)),
                                        waitEvent=lambda p,h:calls.append(('fence',h)))
        producer.merged_comm=object()
        obj._handles_by_name={'AG0':0};producer._handles_by_name={'RS0':0}
        self.assertTrue(obj.wait_event_on_current_stream(0))
        self.assertTrue(obj.wait_event_from(producer,0))
        obj._handles_by_name.clear();producer._handles_by_name.clear()
        self.assertFalse(obj.wait_event_on_current_stream(0))
        self.assertFalse(obj.wait_event_from(producer,0))
        self.assertEqual(calls,[('wait',0),('fence',0)])


if __name__=='__main__':unittest.main()
