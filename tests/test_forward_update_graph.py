"""Numerical comparison against the production decoder and AdamW implementation.

CPU tests need PyTorch; CUDA tests exercise real capture/replay when available.
No comm_core import, MPI, model downloads or dataset are needed.
"""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'dear'))
try:
    import torch
except ImportError:
    torch = None


def production_methods(path, class_name, names):
    tree = ast.parse((ROOT/path).read_text(encoding='utf-8'))
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == class_name)
    methods = [copy.deepcopy(x) for x in cls.body if isinstance(x, ast.FunctionDef) and x.name in names]
    for m in methods:
        m.decorator_list = []
    scope = {'torch': torch, 'helix_nvtx': __import__('helix_nvtx')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), str(ROOT/path), 'exec'), scope)
    return scope


@unittest.skipIf(torch is None, 'PyTorch is not installed on this host')
class NumericalTests(unittest.TestCase):
    def setUp(self):
        import forward_update_graph as graph
        self.graph = graph
        self.adam = production_methods('dear/dopt_rsag.py', '_DistributedOptimizer', {'_sgd'})['_sgd']
        self.codec = production_methods('dear/compression.py', 'HalfRankKReducer', {'decompress','load_factor','reconstruct_from_memory'})

    def make(self, device):
        g = torch.Generator().manual_seed(194)
        params = [torch.randn(16, 12, generator=g).to(device), torch.randn(12, generator=g).to(device)]
        means = [torch.randn(p.shape, generator=g).to(device)*.01 for p in params]
        squares = [torch.rand(p.shape, generator=g).to(device)*.01 for p in params]
        pf = torch.randn(16, 3, generator=g).to(device)
        qf = torch.randn(12, 3, generator=g).to(device)
        states = [dict(step=7+i*6, exp_avg=m, exp_avg_sq=v) for i,(m,v) in enumerate(zip(means,squares))]
        groups = [dict(lr=5e-5,betas=(.9,.999),eps=1e-6,weight_decay=.01),dict(lr=3e-5,betas=(.8,.995),eps=2e-6,weight_decay=0.)]
        entries = {}
        for factor in ('p','q'):
            entries[factor] = []
            for i,p in enumerate(params):
                packed = torch.zeros((pf if factor=='p' else qf).numel() if i==0 else p.numel(), device=device)
                entries[factor].append(SimpleNamespace(name='matrix' if i==0 else 'bias',param=p,mean=means[i],square=squares[i],
                     state=states[i],group=groups[i],factor=factor if i==0 else None,packed=packed,
                     p_factor=pf if i==0 else None,q_factor=qf if i==0 else None))
        return entries

    def reference(self, entries):
        for e in entries:
            codec=SimpleNamespace(should_compress_shape=lambda shape,name: len(shape)>1,
                rank_memory={(e.name,tuple(e.param.shape)):3},max_rank_for=lambda name:3,
                p_memory={(e.name,tuple(e.param.shape)):e.p_factor},q_memory={(e.name,tuple(e.param.shape)):e.q_factor})
            for name in ('load_factor','reconstruct_from_memory'):
                setattr(codec,name,self.codec[name].__get__(codec))
            grad=self.codec['decompress'](codec,e.packed,e.param.shape,e.param.numel(),e.name,step=0,factor_kind=e.factor)
            grad.div_(4)
            owner=SimpleNamespace(param_to_group={e.param:e.group},state={e.param:e.state})
            self.adam(owner,e.param,grad)

    def compare(self, actual, expected):
        for factor in ('p','q'):
            for a,b in zip(actual[factor],expected[factor]):
                for field in ('param','mean','square','packed'):
                    torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=2e-5,atol=2e-6)
                for field in ('p_factor','q_factor'):
                    if getattr(a,field) is not None:
                        torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=0,atol=0)
                self.assertEqual(a.state['step'],b.state['step'])

    def test_eager_graph_body_matches_production_for_alternating_factors(self):
        actual=self.make('cpu');expected=self.make('cpu')
        for step in range(12):
            factor='p' if step%2==0 else 'q'
            coefficients=[]
            for a,b in zip(actual[factor],expected[factor]):
                data=torch.arange(a.packed.numel(),dtype=torch.float32)*.003+(step+1)*.02
                a.packed.copy_(data);b.packed.copy_(data)
                coefficients.append(self.graph.adam_step_size(a.group,a.state['step']+1))
            self.graph.execute(actual[factor],torch.tensor(coefficients),4)
            for a in actual[factor]:a.state['step']+=1
            self.reference(expected[factor]);self.compare(actual,expected)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'CUDA GPU required')
    def test_real_capture_preserves_state_and_replay_advances_all_steps(self):
        print('[Graph test] torch=%s helper_sha256=%s' % (torch.__version__,
              hashlib.sha256((ROOT/'dear/forward_update_graph.py').read_bytes()).hexdigest()), flush=True)
        actual=self.make('cuda');expected=self.make('cuda')
        # Do both captures before any numerical update. Warmup must not touch
        # live weights, moments, factors, packed dense data or Python counters.
        plans={factor:self.graph.ModuleUpdatePlan(actual[factor],4) for factor in ('p','q')}
        torch.cuda.synchronize();self.compare(actual,expected)
        for step in range(16):
            factor='p' if step%2==0 else 'q'
            for a,b in zip(actual[factor],expected[factor]):
                data=torch.arange(a.packed.numel(),device='cuda',dtype=torch.float32)*.003+(step+1)*.02
                a.packed.copy_(data);b.packed.copy_(data)
            # No sync between steps: also exercises pinned coefficient reuse.
            plans[factor].replay();self.reference(expected[factor])
        torch.cuda.synchronize();self.compare(actual,expected)
        self.assertEqual([e.state['step'] for e in actual['p']],[23,29])
        self.assertEqual([plans[f].replays for f in ('p','q')],[8,8])

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'CUDA GPU required')
    def test_production_dispatch_and_ag_producer_event_with_module_cache(self):
        actual=self.make('cuda');expected=self.make('cuda')
        first=actual['p'][0]
        class Codec:
            rank_schedule=None
            update_norm_stable_rank=False
            def should_compress_tensor(self,p,name=None):return p.ndim>1
        codec=Codec();key=('matrix',tuple(first.param.shape))
        codec.rank_memory={key:3};codec.p_memory={key:first.p_factor};codec.q_memory={key:first.q_factor}
        buffers={factor:[torch.zeros(sum(e.packed.numel() for e in actual[factor]),device='cuda')] for factor in ('p','q')}
        offsets={factor:{'matrix':(0,0,actual[factor][0].packed.numel()),
                         'bias':(0,actual[factor][0].packed.numel(),buffers[factor][0].numel())} for factor in ('p','q')}
        params=[e.param for e in actual['p']]
        owner=SimpleNamespace(_compression=codec,_refresh_k=0,_ag_submit_mode='all',_event_sync_enabled=True,
            _module_direct_parameters={'M':params},_param_names={p:e.name for p,e in zip(params,actual['p'])},
            state={e.param:e.state for e in actual['p']},param_to_group={e.param:e.group for e in actual['p']},
            _prepare_active_compression_layout=lambda *args:None,_compression_offsets_for_factor=lambda f:offsets[f],
            _compression_buffers_for_factor=lambda f:(buffers[f],None),_num_steps=101,_active_compression_factor='p')
        with patch.dict(sys.modules,{'compression':SimpleNamespace(HalfRankKReducer=Codec)}):
            owner._forward_update_graphs=self.graph.ForwardUpdateGraphs(owner,4,1)
        dispatch=production_methods('dear/dopt_rsag.py','_DistributedOptimizer',{'_update_one_module'})['_update_one_module']
        producer=torch.cuda.Stream();ready=torch.cuda.Event()
        for step in range(10):
            f='p' if step%2==0 else 'q';owner._active_compression_factor=f;owner._num_steps+=1
            data=torch.arange(buffers[f][0].numel(),device='cuda',dtype=torch.float32)*.003+(step+1)*.02
            producer.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(producer):
                buffers[f][0].copy_(data);ready.record()
            data.record_stream(producer)
            # This is the same producer->compute dependency that the existing
            # AG forward gate establishes, before the production dispatch.
            torch.cuda.current_stream().wait_event(ready)
            start=0
            for e in expected[f]:
                e.packed.copy_(data[start:start+e.packed.numel()]);start+=e.packed.numel()
            dispatch(owner,None,'M',0)
            self.reference(expected[f])
        torch.cuda.synchronize()
        # Manager packed views alias the communication buffers, not the helper
        # test's old standalone packed tensors. Compare all numerical state.
        for f in ('p','q'):
            for a,b in zip(actual[f],expected[f]):
                for field in ('param','mean','square'):
                    torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=2e-5,atol=2e-6)
                self.assertEqual(a.state['step'],b.state['step'])
        self.assertEqual(len(owner._forward_update_graphs.plans),2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
