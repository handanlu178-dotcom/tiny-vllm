import torch
from torch.nn import functional as F

from .linear import linear


####### Qwen RMSNorm，普通层的权重以 0 为中心
def rms_norm(x, weight, eps):
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return (value * (1 + weight.float())).to(x.dtype)


def gated_norm(x, gate, weight, eps):
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return (value.to(x.dtype) * weight * F.silu(gate.float())).to(x.dtype)


####### 纯文本 RoPE，只旋转 head 的前 rotary_dim 个维度
def rotary(x, cos, sin):
    half = cos.shape[-1]
    first, second = x[..., :half], x[..., half:2 * half]
    return torch.cat((first * cos - second * sin, second * cos + first * sin,
                      x[..., 2 * half:]), dim=-1)


####### 门控 FFN，本卡只计算自己负责的中间通道
def gated_ffn(x, gate, up, down, out_dtype):
    return linear(F.silu(linear(x, gate)) * linear(x, up), down, out_dtype)
