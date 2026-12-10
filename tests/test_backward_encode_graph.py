"""Production-equivalent encoding, fixed add outputs and parameter-ready RS."""
import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'dear'), str(ROOT/'tests')]
try:
    import torch
except ImportError:
    torch = None


class ScheduleTests(unittest.TestCase):
    def test_production_rs_gate_waits_for_entire_group_without_waiting_for_other_groups(self):
        from test_ag_submission import extract_class
        calls=[]
        comm=SimpleNamespace(collective_async_=lambda name,*a,**kw:calls.append(kw['group_idx']) or len(calls))
        cls=extract_class('dear/dopt_rsag.py','_DistributedOptimizer',{'_mark_encoded_and_submit_rs'},
                          {'reduce_scatter_comm':comm})
        opt=cls();opt._num_steps=104;opt._param_group_flags=[[0,0],[0]]
        opt._param_group_idx={'weight':(0,0,0,1),'bias':(0,1,1,2),'other':(1,0,0,1)}
        opt._compression_factor_kind=lambda step:'p'
        opt._zero_active_padding_for_factor=lambda *args:None
        opt._compression_group_buffer_views_for_factor=lambda *args:('send','recv')
        opt._overlap_profiler=SimpleNamespace(note_rs_ready=lambda **kw:None)
        opt._rs_group_handles=[None,None];opt._rs_launch_order=[]
        opt._mark_encoded_and_submit_rs('weight');self.assertEqual(calls,[])
        opt._mark_encoded_and_submit_rs('other');self.assertEqual(calls,[1])
        opt._mark_encoded_and_submit_rs('bias');self.assertEqual(calls,[1,0])
        with self.assertRaisesRegex(RuntimeError,'twice'):opt._mark_encoded_and_submit_rs('bias')


@unittest.skipIf(torch is None, 'PyTorch required')
class EncodeTests(unittest.TestCase):
    def setUp(self):
        import backward_encode_graph as graph
        from test_forward_update_graph import production_methods
        self.graph = graph
        self.prod = production_methods('dear/compression.py','HalfRankKReducer',
                                      {'compute_factor','_orthogonalize_factor'})

    def orthogonalize(self, x):
        codec = SimpleNamespace()
        return self.prod['_orthogonalize_factor'](codec, x)

    def make(self, device):
        gen = torch.Generator().manual_seed(742)
        p=torch.randn(16,3,generator=gen).to(device)
        q=torch.randn(12,3,generator=gen).to(device)
        residual=torch.randn(16,12,generator=gen).to(device)*.01
        grad=torch.randn(16,12,generator=gen).to(device)
        work=torch.zeros_like(grad)
        bias=torch.randn(12,generator=gen).to(device)
        result={}
        for f in ('p','q'):
            result[f]=[SimpleNamespace(name='weight',grad=grad,work=work,p=p,q=q,residual=residual,
                            packed=torch.zeros((p if f=='p' else q).numel(),device=device),padding=torch.ones(3,device=device)),
                       SimpleNamespace(name='bias',grad=bias,p=None,q=None,residual=None,
                            packed=torch.zeros_like(bias),padding=torch.empty(0,device=device))]
        return result

    def reference(self, entries, factor):
        for e in entries:
            if e.p is None:
                out=e.grad
            else:
                key=(e.name,tuple(e.grad.shape))
                codec=SimpleNamespace(should_compress_tensor=lambda *args,**kw:True,
                    _prepare_tensor_memory=lambda *args:(e.grad,key,3,e.p,e.q),
                    residuals={key:e.residual},_debug_log_pq_shapes=lambda *args:None,
                    _orthogonalize_factor=self.orthogonalize)
                out=self.prod['compute_factor'](codec,e.grad,name=e.name,step=102,factor_kind=factor)
            e.packed.copy_(out.reshape(-1));e.padding.zero_()

    def compare(self,a,b):
        for factor in ('p','q'):
            for x,y in zip(a[factor],b[factor]):
                for key in ('p','q','residual','packed','padding','grad'):
                    if getattr(x,key) is not None:
                        torch.testing.assert_close(getattr(x,key),getattr(y,key),rtol=3e-5,atol=3e-6)

    def controller_grad(self,grad):
        if grad.is_cuda:
            return grad
        class CudaFlagTensor(torch.Tensor):
            # Only the controller's device guard is simulated. Numerical work
            # remains real CPU PyTorch; this does not claim CUDA coverage.
            @property
            def is_cuda(self):
                return True
        return grad.as_subclass(CudaFlagTensor)

    def cpu_controller_context(self):
        from contextlib import ExitStack
        graph=self.graph
        class EagerPlan:
            def __init__(self,entries,factor,orthogonalize):
                self.entries,self.factor,self.orthogonalize=entries,factor,orthogonalize
            def replay(self):
                graph.execute(self.entries,self.factor,self.orthogonalize)
        stack=ExitStack()
        stack.enter_context(patch.object(graph,'ModuleEncodePlan',EagerPlan))
        stack.enter_context(patch.object(torch.cuda,'current_stream',return_value=SimpleNamespace(cuda_stream=7)))
        stack.enter_context(patch.object(torch.cuda,'synchronize'))
        stack.enter_context(patch.dict(os.environ,HELIX_REPORT_DIR=''))
        return stack

    def test_cpu_controller_readiness_and_layout_guards_with_eager_plan(self):
        with self.cpu_controller_context():
            self.check_controller_readiness('cpu')

    def test_cpu_controller_matches_production_across_bootstrap_and_12_replays(self):
        with self.cpu_controller_context():
            self.check_controller_values('cpu')

    def test_body_matches_production_for_dense_and_low_rank_p_q(self):
        actual=self.make('cpu');expected=copy.deepcopy(actual)
        for i in range(12):
            f='p' if i%2==0 else 'q'
            for a,b in zip(actual[f],expected[f]):a.grad.add_(.01);b.grad.add_(.01)
            self.graph.prepare_input(actual[f][0],actual[f][0].grad)
            self.graph.execute(actual[f][:1],f,self.orthogonalize)
            actual[f][1].packed.copy_(actual[f][1].grad)
            self.reference(expected[f],f)
            self.compare(actual,expected)

    def test_input_add_writes_fixed_storage_without_modifying_grad_or_old_residual(self):
        entry=self.make('cpu')['p'][0]
        grad=torch.randn(12,16).t()  # A noncontiguous incoming gradient.
        before=grad.clone();residual=entry.residual.clone();ptr=entry.work.data_ptr()
        for _ in range(3):
            self.graph.prepare_input(entry,grad)
            self.assertEqual(entry.work.data_ptr(),ptr)
            torch.testing.assert_close(entry.work,grad+residual)
            torch.testing.assert_close(grad,before)
            torch.testing.assert_close(entry.residual,residual)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA required')
    def test_real_capture_preserves_state_and_replays_alternating_factors(self):
        actual=self.make('cuda');expected=copy.deepcopy(actual)
        plans={f:self.graph.ModuleEncodePlan(actual[f][:1],f,self.orthogonalize) for f in ('p','q')}
        torch.cuda.synchronize();self.compare(actual,expected)
        for i in range(16):
            f='p' if i%2==0 else 'q'
            for a,b in zip(actual[f],expected[f]):a.grad.add_(.01);b.grad.add_(.01)
            self.graph.prepare_input(actual[f][0],actual[f][0].grad)
            plans[f].replay()
            actual[f][1].packed.copy_(actual[f][1].grad)
            self.reference(expected[f],f)
        torch.cuda.synchronize();self.compare(actual,expected)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA required')
    def test_controller_bootstrap_readiness_duplicates_missing_and_buffer_change(self):
        self.check_controller_readiness('cuda')

    def check_controller_readiness(self,device):
        actual=self.make(device);entries=actual['p'];weight=entries[0].grad.clone();bias=entries[1].grad.clone()
        dense=torch.randn(12,device=device)
        class Codec:
            rank_schedule=None;update_norm_stable_rank=False
            def should_compress_tensor(self,p,name=None):return p.ndim>1
        codec=Codec();key=('weight',tuple(weight.shape))
        codec.p_memory={key:entries[0].p};codec.q_memory={key:entries[0].q}
        codec.rank_memory={key:3};codec.residuals={key:entries[0].residual}
        codec._orthogonalize_factor=self.orthogonalize
        names={weight:'weight',bias:'bias',dense:'dense'}
        buffers={f:[torch.zeros(actual[f][0].packed.numel()+3+12,device=device)] for f in ('p','q')}
        offsets={f:{'weight':(0,0,actual[f][0].packed.numel()+3),
                    'bias':(0,actual[f][0].packed.numel()+3,buffers[f][0].numel())} for f in ('p','q')}
        marked=[]
        opt=SimpleNamespace(_compression=codec,_refresh_k=0,_event_sync_enabled=True,
            _module_direct_parameters={'M':[weight,bias],'D':[dense]},_param_names=names,_num_steps=102,
            _compression_factor_kind=lambda step:'p' if step%2==0 else 'q',
            _compression_offsets_for_factor=lambda f:offsets[f],
            _compression_buffers_for_factor=lambda f:(buffers[f],None),
            _mark_encoded_and_submit_rs=marked.append)
        with patch.dict(sys.modules,compression=SimpleNamespace(HalfRankKReducer=Codec)):
            manager=self.graph.BackwardEncodeGraphs(opt,1)
        # Bootstrap both phases. An ordinary encode would run after each False.
        for step in (102,103):
            opt._num_steps=step
            self.assertFalse(manager.on_gradient(weight,self.controller_grad(weight)))
            self.assertFalse(manager.on_gradient(bias,self.controller_grad(bias)))
            self.assertFalse(manager.on_gradient(dense,self.controller_grad(dense)))
            manager.finish_step()
        self.assertEqual(len(manager.plans),2)
        self.assertEqual(set(manager.workspaces),{'weight'})
        self.assertTrue(all(name=='weight' for name,factor in manager.plans))
        opt._num_steps=104
        # Weight encoding/ready is submitted before bias or the dense-only module.
        self.assertTrue(manager.on_gradient(weight,self.controller_grad(weight)));self.assertEqual(marked,['weight'])
        with self.assertRaisesRegex(RuntimeError,'Repeated gradient'):manager.on_gradient(weight,self.controller_grad(weight))
        with self.assertRaisesRegex(RuntimeError,'Missing gradients'):manager.finish_step()
        self.assertFalse(manager.on_gradient(bias,self.controller_grad(bias)))
        self.assertFalse(manager.on_gradient(dense,self.controller_grad(dense)))
        manager.finish_step();self.assertEqual(manager.replays,1)
        codec.residuals[key]=codec.residuals[key].clone()
        opt._num_steps=105
        manager.on_gradient(bias,self.controller_grad(bias))
        with self.assertRaisesRegex(RuntimeError,'layout changed'):manager.on_gradient(weight,self.controller_grad(weight))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA required')
    def test_controller_replays_both_phases_with_production_values_and_dense_fallback(self):
        self.check_controller_values('cuda')

    def check_controller_values(self,device):
        actual=self.make(device);expected=copy.deepcopy(actual)
        weight=actual['p'][0].grad;bias=actual['p'][1].grad
        class Codec:
            rank_schedule=None;update_norm_stable_rank=False
            def should_compress_tensor(self,p,name=None):return p.ndim>1
        codec=Codec();key=('weight',tuple(weight.shape))
        codec.p_memory={key:actual['p'][0].p};codec.q_memory={key:actual['p'][0].q}
        codec.rank_memory={key:3};codec.residuals={key:actual['p'][0].residual}
        codec._orthogonalize_factor=self.orthogonalize
        buffers={f:[torch.zeros(actual[f][0].packed.numel()+3+12,device=device)] for f in ('p','q')}
        offsets={f:{'weight':(0,0,actual[f][0].packed.numel()+3),
                    'bias':(0,actual[f][0].packed.numel()+3,buffers[f][0].numel())} for f in ('p','q')}
        marked=[]
        opt=SimpleNamespace(_compression=codec,_refresh_k=0,_event_sync_enabled=True,
            _module_direct_parameters={'M':[weight,bias]},_param_names={weight:'weight',bias:'bias'},_num_steps=102,
            _compression_factor_kind=lambda s:'p' if s%2==0 else 'q',
            _compression_offsets_for_factor=lambda f:offsets[f],
            _compression_buffers_for_factor=lambda f:(buffers[f],None),_mark_encoded_and_submit_rs=marked.append)
        with patch.dict(sys.modules,compression=SimpleNamespace(HalfRankKReducer=Codec)):
            manager=self.graph.BackwardEncodeGraphs(opt,1)
        for step in range(102,116):
            opt._num_steps=step;f=opt._compression_factor_kind(step)
            for a,b in zip(actual[f],expected[f]):a.grad.add_(.01);b.grad.add_(.01)
            self.reference(expected[f],f)
            self.assertEqual(manager.on_gradient(weight,self.controller_grad(weight)),step>=104)
            self.assertFalse(manager.on_gradient(bias,self.controller_grad(bias)))
            if step<104:
                self.reference(actual[f],f)
            for e in actual[f]:
                _,start,end=offsets[f][e.name]
                if step<104 or e.p is None:
                    buffers[f][0][start:start+e.packed.numel()].copy_(e.packed if e.p is not None else e.grad)
                    buffers[f][0][start+e.packed.numel():end].zero_()
                e.packed.copy_(buffers[f][0][start:start+e.packed.numel()])
                e.padding.copy_(buffers[f][0][start+e.packed.numel():end])
            manager.finish_step()
            torch.cuda.synchronize();self.compare(actual,expected)
        self.assertEqual(len(manager.plans),2)
        self.assertEqual(manager.replays,12)


if __name__=='__main__':
    if torch is not None and torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK','0')))
    unittest.main(verbosity=2)
