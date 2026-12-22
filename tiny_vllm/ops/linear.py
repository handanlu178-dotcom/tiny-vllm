import torch
import triton
import triton.language as tl


####### 无偏置线性层：输入 [token, in] 乘权重 [out, in] 的转置
@triton.jit
def _linear(X, W, Y, rows, cols: tl.constexpr, inner: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    total = tl.full((BM, BN), 0, tl.float32)
    for tile in range(triton.cdiv(inner, BK)):
        col = tile * BK + k
        x = tl.load(X + m[:, None] * inner + col[None, :],
                    (m[:, None] < rows) & (col[None, :] < inner), 0)
        w = tl.load(W + n[:, None] * inner + col[None, :],
                    (n[:, None] < cols) & (col[None, :] < inner), 0)
        total += tl.dot(x, tl.trans(w))
    tl.store(Y + m[:, None] * cols + n[None, :], total,
             (m[:, None] < rows) & (n[None, :] < cols))


def linear(x, weight, out_dtype=None):
    rows, inner = x.shape
    cols = weight.shape[0]
    out = x.new_empty((rows, cols), dtype=out_dtype)
    _linear[(triton.cdiv(rows, 16), triton.cdiv(cols, 64))](
        x.contiguous(), weight, out, rows, cols, inner, 16, 64, 64)
    return out
