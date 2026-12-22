import pytest
import torch
from torch.nn import functional as F

from tiny_vllm.model_runner import pack_batch
from tiny_vllm.ops.gated_delta_net import causal_conv, gated_delta
from tiny_vllm.ops.linear import linear
from tiny_vllm.ops.paged_attention import paged_attention
from tiny_vllm.request import PlanItem

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


####### 分页 GQA 对照连续布局的因果 attention，包含跨页和两个不同请求
def test_linear_and_paged_attention():
    torch.manual_seed(42)
    x, w = rand(3, 49), rand(67, 49)
    torch.testing.assert_close(linear(x, w), F.linear(x, w))
    plan = [PlanItem("a", [1, 2, 3], 0, (2, 0), (4, 5, 0), 0, True, True, False),
            PlanItem("b", [4], 0, (1,), (2,), 1, True, True, False)]
    meta = pack_batch(plan, 3, "cuda")
    q, k, v = rand(4, 4, 16), rand(4, 2, 16), rand(4, 2, 16)
    out = paged_attention(q, k, v, meta, rand(3, 2, 2, 16), rand(3, 2, 2, 16))
    for row, start in enumerate([0, 0, 0, 3]):
        keys = k[start:row + 1].float().repeat_interleave(2, dim=1)
        values = v[start:row + 1].float().repeat_interleave(2, dim=1)
        scores = (q[row].float() * keys).sum(-1) / 4
        reference = (scores.softmax(dim=0)[..., None] * values).sum(0)
        torch.testing.assert_close(out[row], reference.bfloat16(), atol=0.008, rtol=0.008)


####### 分块卷积与递归状态对照逐 token 公式
def test_delta_net_states():
    torch.manual_seed(7)
    tokens, hk, hv, dim = 5, 2, 4, 16
    channels = (2 * hk + hv) * dim
    x, weight = rand(tokens, channels), rand(channels, 4)
    history = rand(2, channels, 3)
    state = torch.randn(2, hv, dim, dim, device="cuda")
    old_history, expected = history[1].clone(), state[1].clone()
    decay = torch.rand(tokens, hv, device="cuda")
    beta = torch.rand_like(decay).bfloat16()
    outputs = []
    for start, end in [(0, 3), (3, 5)]:
        plan = [PlanItem("a", list(range(start, end)), start, (0,), (), 1, start == 0, False, False)]
        meta = pack_batch(plan, 1, "cuda")
        mixed = causal_conv(x[start:end], weight, history, meta)
        outputs.append(gated_delta(mixed, decay[start:end], beta[start:end], state, meta, hk))
    data = torch.cat([old_history, x.T], dim=1)
    conv = F.silu((data.float().unfold(1, 4, 1) * weight.float()[:, None]).sum(-1)).T.bfloat16()
    torch.testing.assert_close(data[:, -3:], history[1], rtol=0, atol=0)
    result = []
    for i, row in enumerate(conv.float()):
        q, k, v = row.split([hk * dim, hk * dim, hv * dim])
        q, k = [t.view(hk, dim).repeat_interleave(hv // hk, dim=0) for t in (q, k)]
        q, k = [t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k)]
        expected *= decay[i, :, None, None]
        error = v.view(hv, dim) - (expected * k[:, :, None]).sum(1)
        expected += k[:, :, None] * (beta[i, :, None] * error)[:, None, :]
        result.append((expected * q[:, :, None]).sum(1) * dim ** -0.5)
    torch.testing.assert_close(torch.cat(outputs), torch.stack(result).bfloat16(), atol=0.004, rtol=0.01)
    torch.testing.assert_close(state[1], expected, atol=0.002, rtol=0.002)
