"""Capture-safe dense embedding backward for the PyTorch 2.1 CUDA path.

v2.1.2 Embedding.cu uses a different path above 3072 input indices. The
legacy unique_by_key implementation in that path synchronizes the host.
Split the SAME dense gradient sum into <=2048-index native backward calls.
Padding semantics and parameter objects are preserved; FP reduction order may
differ. No sparse gradients, max_norm or frequency scaling are supported.
"""
from types import MethodType
import torch
from torch.autograd.function import once_differentiable


class ChunkedEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, indices, padding_idx):
        ctx.save_for_backward(indices)
        ctx.num_weights = weight.shape[0]
        ctx.padding_idx = padding_idx
        return torch.embedding(weight, indices, padding_idx, False, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        flat = indices.reshape(-1)
        grad = grad_output.contiguous().view(flat.numel(), grad_output.shape[-1])
        result = None
        for start in range(0, flat.numel(), 2048):
            part = torch.ops.aten.embedding_dense_backward(
                grad[start:start+2048], flat[start:start+2048],
                ctx.num_weights, ctx.padding_idx, False)
            if result is None:
                result = part
            else:
                result.add_(part)
        if result is None:
            result = grad_output.new_zeros((ctx.num_weights, grad_output.shape[-1]))
        return result, None, None


def _forward(module, indices):
    if indices.numel() <= 3072:
        return torch.nn.functional.embedding(indices, module.weight, module.padding_idx)
    return ChunkedEmbedding.apply(module.weight, indices,
                                  -1 if module.padding_idx is None else module.padding_idx)


def install(model):
    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            if module.max_norm is not None or module.scale_grad_by_freq or module.sparse:
                raise ValueError('Graph embedding requires dense, unnormalized, non-frequency-scaled embeddings')
            module.forward = MethodType(_forward, module)
            count += 1
    return count
