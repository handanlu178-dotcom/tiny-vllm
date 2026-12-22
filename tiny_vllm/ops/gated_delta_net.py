import torch
import triton
import triton.language as tl


####### 四点因果卷积，每个请求保留最近三个输入
@triton.jit
def _conv(X, W, History, Out, Starts, Slots, CHANNELS: tl.constexpr,
          SLOT_STRIDE: tl.constexpr, TILE: tl.constexpr):
    req = tl.program_id(0)
    c = tl.program_id(1) * TILE + tl.arange(0, TILE)
    start, end = tl.load(Starts + req), tl.load(Starts + req + 1)
    history = History + tl.load(Slots + req) * SLOT_STRIDE + c * 3
    x0 = tl.load(history, c < CHANNELS, 0).to(tl.float32)
    x1 = tl.load(history + 1, c < CHANNELS, 0).to(tl.float32)
    x2 = tl.load(history + 2, c < CHANNELS, 0).to(tl.float32)
    w0 = tl.load(W + c * 4, c < CHANNELS, 0).to(tl.float32)
    w1 = tl.load(W + c * 4 + 1, c < CHANNELS, 0).to(tl.float32)
    w2 = tl.load(W + c * 4 + 2, c < CHANNELS, 0).to(tl.float32)
    w3 = tl.load(W + c * 4 + 3, c < CHANNELS, 0).to(tl.float32)
    for row in range(start, end):
        x3 = tl.load(X + row * CHANNELS + c, c < CHANNELS, 0).to(tl.float32)
        value = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        tl.store(Out + row * CHANNELS + c, value * tl.sigmoid(value), c < CHANNELS)
        x0, x1, x2 = x1, x2, x3
    tl.store(history, x0, c < CHANNELS)
    tl.store(history + 1, x1, c < CHANNELS)
    tl.store(history + 2, x2, c < CHANNELS)


def causal_conv(x, weight, history, meta):
    rows, channels = x.shape
    out = torch.empty_like(x)
    _conv[(meta.slots.numel(), triton.cdiv(channels, 128))](
        x, weight, history, out, meta.starts, meta.slots, channels, history.stride(0), 128)
    return out


####### Gated DeltaNet：先衰减旧状态，再用当前 K/V 修正，最后由 Q 读出
@triton.jit
def _delta(QKV, Decay, Beta, State, Out, Starts, Slots, HK: tl.constexpr, HV: tl.constexpr,
           DK: tl.constexpr, DV: tl.constexpr, SLOT_STRIDE: tl.constexpr,
           TILE_K: tl.constexpr, TILE_V: tl.constexpr):
    req, h = tl.program_id(0), tl.program_id(1)
    k = tl.arange(0, TILE_K)
    v = tl.program_id(2) * TILE_V + tl.arange(0, TILE_V)
    start, end = tl.load(Starts + req), tl.load(Starts + req + 1)
    ptr = State + tl.load(Slots + req) * SLOT_STRIDE + h * DK * DV
    offset = k[:, None] * DV + v[None, :]
    mask = (k[:, None] < DK) & (v[None, :] < DV)
    state = tl.load(ptr + offset, mask, 0).to(tl.float32)
    for row in range(start, end):
        base = QKV + row * (2 * HK * DK + HV * DV)
        head = h // (HV // HK)
        query = tl.load(base + head * DK + k, k < DK, 0).to(tl.float32)
        key = tl.load(base + (HK + head) * DK + k, k < DK, 0).to(tl.float32)
        value = tl.load(base + 2 * HK * DK + h * DV + v, v < DV, 0).to(tl.float32)
        query *= tl.rsqrt(tl.sum(query * query, 0) + 1e-6) * (DK ** -0.5)
        key *= tl.rsqrt(tl.sum(key * key, 0) + 1e-6)
        state *= tl.load(Decay + row * HV + h)
        error = value - tl.sum(state * key[:, None], 0)
        state += key[:, None] * (tl.load(Beta + row * HV + h) * error)[None, :]
        tl.store(Out + (row * HV + h) * DV + v, tl.sum(state * query[:, None], 0), v < DV)
    tl.store(ptr + offset, state, mask)


def gated_delta(qkv, decay, beta, state, meta, key_heads):
    _, value_heads, key_dim, value_dim = state.shape
    out = qkv.new_empty((qkv.shape[0], value_heads, value_dim))
    _delta[(meta.slots.numel(), value_heads, triton.cdiv(value_dim, 16))](
        qkv, decay, beta, state, out, meta.starts, meta.slots, key_heads, value_heads,
        key_dim, value_dim, state.stride(0), triton.next_power_of_2(key_dim), 16)
    return out
