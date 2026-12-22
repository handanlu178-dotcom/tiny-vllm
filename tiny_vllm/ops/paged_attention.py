import torch
import triton
import triton.language as tl


####### 每个 query head 沿本请求的页表读取可见 K/V，分块累计 softmax
@triton.jit
def _attention(Q, K, V, Out, Pos, Owner, Table, TABLE_WIDTH: tl.constexpr,
               PAGE: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
               DIM: tl.constexpr, TILE_D: tl.constexpr, TILE_T: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    end = tl.load(Pos + row) + 1
    table_start = tl.load(Owner + row) * TABLE_WIDTH
    d = tl.arange(0, TILE_D)
    base = (row * HQ + head) * DIM
    q = tl.load(Q + base + d, d < DIM, 0).to(tl.float32)
    maximum = -float("inf")
    denominator = 0.
    numerator = tl.full((TILE_D,), 0, tl.float32)
    for start in range(0, end, TILE_T):
        t = start + tl.arange(0, TILE_T)
        page = tl.load(Table + table_start + t // PAGE, t < end, 0)
        slot = page * PAGE + t % PAGE
        offset = (slot * HK + head // (HQ // HK)) * DIM
        mask = (t[:, None] < end) & (d[None, :] < DIM)
        k = tl.load(K + offset[:, None] + d[None, :], mask, 0).to(tl.float32)
        v = tl.load(V + offset[:, None] + d[None, :], mask, 0).to(tl.float32)
        score = tl.sum(k * q[None, :], 1) * (DIM ** -0.5)
        score = tl.where(t < end, score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, 0))
        old_weight = tl.exp(maximum - new_max)
        prob = tl.exp(score - new_max)
        denominator = denominator * old_weight + tl.sum(prob, 0)
        numerator = numerator * old_weight + tl.sum(prob[:, None] * v, 0)
        maximum = new_max
    tl.store(Out + base + d, numerator / denominator, d < DIM)


def paged_attention(q, k, v, meta, keys, values):
    _, page_size, kv_heads, dim = keys.shape
    keys.flatten(0, 1).index_copy_(0, meta.kv_indices, k)
    values.flatten(0, 1).index_copy_(0, meta.kv_indices, v)
    rows, heads, _ = q.shape
    out = torch.empty_like(q)
    _attention[(rows, heads)](q, keys, values, out, meta.positions, meta.owners, meta.pages,
                              meta.pages.shape[1], page_size, heads, kv_heads, dim,
                              triton.next_power_of_2(dim), 16)
    return out
