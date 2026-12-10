"""Compare native dense embedding gradients and capture >3072 indices."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dear'))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None,'PyTorch required')
class EmbeddingTests(unittest.TestCase):
    def test_repeated_indices_padding_and_shared_weight_gradient_match_native(self):
        from graph_embedding import install
        for padding in (None,0):
            a=torch.nn.Embedding(37,8,padding_idx=padding,dtype=torch.float64)
            b=torch.nn.Embedding(37,8,padding_idx=padding,dtype=torch.float64)
            b.weight.data.copy_(a.weight);original=b.weight;install(b)
            ids=(torch.arange(4096)%37).view(64,64)
            grad=torch.arange(4096*8,dtype=torch.float64).view(64,64,8)*1e-4
            ((a(ids)*grad).sum()+a.weight.sum()*.2).backward()
            ((b(ids)*grad).sum()+b.weight.sum()*.2).backward()
            self.assertIs(b.weight,original)
            torch.testing.assert_close(a(ids),b(ids),rtol=0,atol=0)
            torch.testing.assert_close(a.weight.grad,b.weight.grad,rtol=1e-12,atol=1e-10)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA required')
    def test_large_input_backward_capture_and_replay(self):
        from graph_embedding import install
        a=torch.nn.Embedding(37,8,padding_idx=0).cuda()
        b=torch.nn.Embedding(37,8,padding_idx=0).cuda()
        b.weight.data.copy_(a.weight);install(b)
        ids=(torch.arange(4096,device='cuda')%37).view(64,64)
        source=torch.linspace(-.1,.1,4096*8,device='cuda').view(64,64,8)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                b.weight.grad=None;(b(ids)*source).sum().backward()
        stream.synchronize();b.weight.grad=None
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            loss=(b(ids)*source).sum();loss.backward()
        for i in range(3):
            ids.copy_(((torch.arange(4096,device='cuda')+i)%37).view(64,64))
            a.weight.grad=None;(a(ids)*source).sum().backward()
            graph.replay();torch.cuda.synchronize()
            torch.testing.assert_close(a.weight.grad,b.weight.grad,rtol=3e-5,atol=3e-5)


if __name__=='__main__':
    unittest.main(verbosity=2)
