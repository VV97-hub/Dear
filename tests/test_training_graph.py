"""Static schedule contracts plus real CUDA FP/loss/BP/codec/3-stream replay.

GPU test uses production hooks and communication wrapper with a one-rank CUDA
copy transport. It verifies capture dependencies, not multi-rank NCCL support.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'dear'))
sys.path.insert(0, str(ROOT/'tests'))
tree = ast.parse((ROOT/'dear/training_graph.py').read_text(encoding='utf-8'))
scope = dict(hashlib=hashlib, json=json)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[]),
             'training_graph_contract', 'exec'), scope)
try:
    import torch
except ImportError:
    torch = None


class ContractTests(unittest.TestCase):
    def trace(self):
        return [('ag',0),('ag',1),('update','A'),('update','B'),('forward_loss_done',''),
                ('gradient','b'),('encoded','b'),('packed','b'),('rs',1),
                ('gradient','a'),('encoded','a'),('packed','a'),('rs',0),('backward_done','')]

    def test_rs_interleaves_before_later_gradient_without_group_reordering(self):
        trace=self.trace()
        self.assertEqual(scope['validate_schedule'](trace,[['a'],['b']],['A','B']),[1,0])
        self.assertLess(trace.index(('rs',1)),trace.index(('gradient','a')))

    def test_rejects_early_missing_duplicate_rs_and_module_updates(self):
        valid=self.trace()
        invalid=[valid[:5]+[('rs',0)]+valid[5:], valid[:-2]+valid[-1:],
                 valid+[('rs',0)], valid+[('update','A')],
                 [p for p in valid if p!=('packed','b')],valid[1:]]
        for trace in invalid:
            with self.subTest(trace=trace),self.assertRaises(RuntimeError):
                scope['validate_schedule'](trace,[['a'],['b']],['A','B'])

    def test_p_q_phase_and_rank_contract(self):
        self.assertEqual(scope['factor_pair'](102),('q','p'))
        self.assertEqual(scope['factor_pair'](103),('p','q'))
        digest=scope['contract_digest']
        self.assertEqual(digest({'step':102,'trace':self.trace()}),digest({'trace':self.trace(),'step':102}))
        self.assertNotEqual(digest({'step':102}),digest({'step':103}))

    def test_all_and_hook_schedules_require_ag_before_each_update(self):
        suffix=self.trace()[4:]
        prefixes=[
            [('ag',0),('ag',1),('ag_wait',0),('update','A'),('ag_wait',1),('update','B')],
            [('ag',0),('ag_wait',0),('ag',1),('update','A'),('ag_wait',1),('update','B')],
        ]
        check=scope['validate_schedule']
        for prefix in prefixes:
            trace=prefix+suffix
            self.assertEqual(check(trace,[['a'],['b']],['A','B'],{'A':0,'B':1}),[1,0])
            for bad in ([x for x in trace if x!=('ag_wait',1)],
                        [('ag_wait',0)]+trace,
                        [('ag',0),('update','A')]+trace[1:]):
                with self.assertRaises(RuntimeError):check(bad,[['a'],['b']],['A','B'],{'A':0,'B':1})


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'CUDA GPU required')
class ReplayTests(unittest.TestCase):
    def test_production_hooks_full_training_graph_matches_eager_p_q_steps(self):
        from test_forward_update_graph import production_methods
        import helix_nvtx
        from training_graph import TrainingGraphs
        import os
        ag_mode=os.environ.get('DEAR_AG_SUBMIT_MODE','all')
        world_size, rank_id = 1, 1
        native = None
        if os.environ.get('HELIX_GRAPH_TEST_NCCL') == '1':
            torch.cuda.set_device(int(os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK','0')))
            import comm_core as native
            native.init()
            world_size, rank_id = native.size(), native.rank()

        class Transport:
            def __init__(self, n):
                self.stream=torch.cuda.Stream();self.events=[]
            def waitCurrentStream(self):self.stream.wait_stream(torch.cuda.current_stream())
            def transfer(self, send, recv):
                with torch.cuda.stream(self.stream):
                    recv.copy_(send)
                    event=torch.cuda.Event();event.record()
                self.events.append(event);return len(self.events)-1
            allGather=transfer
            reduceScatter=transfer
            def waitEventOnCurrentStream(self, handle):torch.cuda.current_stream().wait_event(self.events[handle])
            def clearEvents(self):self.events.clear()
            def synchronize(self):self.stream.synchronize()

        def methods(path, class_name, names, extra):
            t=ast.parse((ROOT/path).read_text(encoding='utf-8'))
            cls=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name==class_name)
            nodes=[copy.deepcopy(n) for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
            for n in nodes:n.decorator_list=[]
            ns=dict(torch=torch,helix_nvtx=helix_nvtx,os=__import__('os'),time=__import__('time'),**extra)
            exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),ns)
            return {n.name:ns[n.name] for n in nodes}

        def make(mode):
            torch.manual_seed(17)
            model=torch.nn.Sequential(torch.nn.Linear(8,8),torch.nn.Tanh(),torch.nn.Linear(8,8)).cuda()
            codec_methods=production_methods('dear/compression.py','HalfRankKReducer',
                {'_orthogonalize_factor','compute_factor','compress'})
            class Codec:
                rank_schedule=None;update_norm_stable_rank=False;warmup_steps=2
                def factor_kind(self,step):return 'p' if step%2==0 else 'q'
                def should_compress_tensor(self,t,name=None):return t.ndim>1
                def _debug_log_pq_shapes(self,*a):pass
                def _prepare_tensor_memory(self,t,name,step):
                    key=(name,tuple(t.shape));return t.view(8,8),key,2,self.p_memory[key],self.q_memory[key]
            for n,f in codec_methods.items():setattr(Codec,n,f)
            codec=Codec();codec.p_memory={};codec.q_memory={};codec.residuals={};codec.rank_memory={}
            collective=SimpleNamespace(REDUCE_SCATTER='rs',ALL_GATHER='ag')
            wrappers=methods('dear/tensorfusion.py','CommReduceScatter',
                {'__init__','collective_async_','wait_event_on_current_stream','clear_synchronized'},
                dict(Communicator=Transport if native is None else native.Communicator,CollectiveOp=collective))
            Wrapper=type('Wrapper',(),wrappers)
            with patch.dict(__import__('os').environ,DEAR_EVENT_SYNC='1'):
                rs=Wrapper(op='rs');ag=Wrapper(op='ag')
            opt=SimpleNamespace(_num_steps=6,_num_groups=2,_forward_update_graphs=None,
                _refresh_k=0,_ag_submit_mode=ag_mode,_event_sync_enabled=True,_compression=codec,
                exclude_allgather=False,exclude_reducescatter=False,
                _module_direct_parameters={},_module_group_idx={},_module_names={},_group_module_counts=[1,1],
                _param_names={},_param_group_idx={},_register_parameters=[],_compression_param_groups=[],
                _is_refresh_step=lambda:False,state={},param_to_group={})
            profile=SimpleNamespace(enabled=False)
            for name in ('note_rs_ready','note_rs_issue','note_ag_issue','note_ag_wait','note_forward_gate'):
                setattr(profile,name,lambda **kw:None)
            opt._overlap_profiler=profile
            groups={};buffers={f:[] for f in ('p','q')};shards={f:[] for f in ('p','q')}
            for group,module_index in enumerate((0,2)):
                module=model[module_index];module_name='M%d'%group
                opt._module_names[module]=module_name;opt._module_group_idx[module_name]=(group,0)
                params=list(module.parameters(recurse=False));opt._module_direct_parameters[module_name]=params
                names=[];offset=0
                for j,p in enumerate(params):
                    name='%d.%s'%(module_index,'weight' if j==0 else 'bias');names.append(name)
                    opt._param_names[p]=name;opt._param_group_idx[name]=(group,j,0,0)
                    opt._register_parameters.append(p)
                    opt.param_to_group[p]=dict(lr=5e-5,betas=(.9,.999),eps=1e-6,weight_decay=.01)
                    opt.state[p]=dict(step=7+j,exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
                    count=16 if j==0 else 8;groups[name]=(group,offset,offset+count);offset+=count
                    if j==0:
                        key=(name,tuple(p.shape));codec.rank_memory[key]=2
                        codec.p_memory[key]=torch.randn(8,2,device='cuda');codec.q_memory[key]=torch.randn(8,2,device='cuda')
                        codec.residuals[key]=torch.zeros(8,8,device='cuda')
                opt._compression_param_groups.append(names)
                for f in ('p','q'):
                    assert offset % world_size == 0
                    buffers[f].append(torch.zeros(offset,device='cuda'))
                    shards[f].append(torch.randn(offset//world_size,device='cuda')*.01)
            opt._param_group_flags=[[0,0],[0,0]]
            opt._prepare_active_compression_layout=lambda *a:None
            opt._compression_offsets_for_factor=lambda f:groups
            opt._compression_buffers_for_factor=lambda f:(buffers[f],shards[f])
            opt._compression_group_buffer_views_for_factor=lambda f,g:(buffers[f][g],shards[f][g])
            opt._zero_active_padding_for_factor=lambda *a:None
            opt._compression_factor_kind=lambda step:('p' if step%2==0 else 'q')
            hook_methods=methods('dear/dopt_rsag.py','_DistributedOptimizer',
                {'_make_hook','_mark_encoded_and_submit_rs','_forward_pre_hook','_update_one_module','_allgather_one_group'},
                dict(reduce_scatter_comm=rs,all_gather_comm=ag))
            for n,f in hook_methods.items():setattr(opt,n,f.__get__(opt))
            for module in (model[0],model[2]):module.register_forward_pre_hook(opt._forward_pre_hook)
            for p in opt._register_parameters:p.register_hook(opt._make_hook(p))
            loss_fn=lambda b:torch.nn.functional.mse_loss(model(b['x']),b['target'])
            with patch.dict(sys.modules,compression=SimpleNamespace(HalfRankKReducer=Codec)):
                runner=TrainingGraphs(opt,model,loss_fn,rs,ag,world_size,rank_id,mode=mode)
            return runner,model,codec

        full,actual,codec=make('full');eager,expected,reference_codec=make('eager')
        data=[dict(x=torch.full((4,8),.03*(i+1),device='cuda'),target=torch.full((4,8),.2,device='cuda')) for i in range(10)]
        for batch in data:
            loss=full.run(batch);reference=eager.run(batch)
            torch.cuda.synchronize()
            torch.testing.assert_close(loss,reference,rtol=3e-5,atol=3e-6)
            for p,q in zip(actual.parameters(),expected.parameters()):
                torch.testing.assert_close(p,q,rtol=3e-5,atol=3e-6)
                a,b=full.opt.state[p],eager.opt.state[q]
                self.assertEqual(a['step'],b['step'])
                for key in ('exp_avg','exp_avg_sq'):torch.testing.assert_close(a[key],b[key],rtol=3e-5,atol=3e-6)
            for field in ('p_memory','q_memory','residuals'):
                for key,value in getattr(codec,field).items():
                    torch.testing.assert_close(value,getattr(reference_codec,field)[key],rtol=3e-5,atol=3e-6)
        self.assertEqual(set(full.plans),{'p','q'})
        self.assertEqual(full.opt._num_steps,16)
        for plan in full.plans.values():
            trace=plan['trace']
            self.assertEqual([v for k,v in trace if k=='ag'],[0,1])
            self.assertEqual([v for k,v in trace if k=='ag_wait'],[0,1])
            self.assertEqual(trace.index(('ag',1)) < trace.index(('ag_wait',0)),ag_mode=='all')
        print('[Training graph test] backend=%s ag_mode=%s ranks=%d rank=%d steps=10 plans=p,q PASS' %
              ('NCCL' if native is not None else 'CUDA copy',ag_mode,world_size,rank_id),flush=True)


if __name__ == '__main__':
    if __import__('os').environ.get('HELIX_GRAPH_TEST_NCCL') == '1':
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError('NCCL training graph validation requires a real allocated CUDA GPU')
    unittest.main(verbosity=2)
