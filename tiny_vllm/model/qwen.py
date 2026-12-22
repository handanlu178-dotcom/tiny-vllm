"""Qwen3.8-27B Dense 的文本模型。每个 ModelRunner 持有本 TP rank 的模型分片。

__init__(config, rank, tp_size)
    按配置装配词嵌入、64 个 decoder 层、最终 RMSNorm 和独立的 LM head。
    按 layer_types 的顺序为 16 层绑定分页 GQA，为 48 层绑定 Gated DeltaNet；
    按 rank 和 tp_size 确定本卡的注意力头、FFN 通道及词表分片。

forward(input_ids, positions, attention_metadata, cache)
    接收 Runner 打包的 token IDs、绝对位置、请求边界、页表与状态槽，以及本卡缓存。
    先做词嵌入，逐层执行归一化、注意力、残差相加，再执行归一化、MLP、残差相加。
    GQA 层按页读写 KV，Gated DeltaNet 层按槽更新卷积历史与递归状态。
    最终 RMSNorm 后返回 hidden states，行顺序与输入 token 一致。

compute_logits(selected_hidden_states)
    Runner 传入需要生成 token 的行。LM head 计算这些行在本卡词表分片上的分数；
    TP=2 时两个 rank 都调用 all_gather，沿词表维拼接，各自得到完整 logits。
    logits 返回给调用方；rank 0 的 ModelRunner 在 execute_model(plan) 中执行 greedy 采样。
"""

import torch
from torch.nn import functional as F

from ..ops.gated_delta_net import causal_conv, gated_delta
from ..ops.layers import gated_ffn, gated_norm, rms_norm, rotary
from ..ops.linear import linear
from ..ops.paged_attention import paged_attention
from .weights import Weights


####### 全注意力：分头投影、Q/K 归一化、RoPE、分页 GQA、输出门
class FullAttention:
    def __init__(self, c, w, name):
        self.dim = c.head_dim
        self.eps = c.rms_norm_eps
        self.q = w.load(name + "q_proj.weight", 0)
        self.k = w.load(name + "k_proj.weight", 0)
        self.v = w.load(name + "v_proj.weight", 0)
        self.o = w.load(name + "o_proj.weight", 1)
        self.q_norm = w.load(name + "q_norm.weight")
        self.k_norm = w.load(name + "k_norm.weight")

    def __call__(self, x, angles, meta, cache, out_dtype):
        q, gate = linear(x, self.q).view(len(x), -1, 2 * self.dim).chunk(2, dim=-1)
        k = linear(x, self.k).view(len(x), -1, self.dim)
        v = linear(x, self.v).view(len(x), -1, self.dim)
        q = rotary(rms_norm(q, self.q_norm, self.eps), *angles)
        k = rotary(rms_norm(k, self.k_norm, self.eps), *angles)
        out = paged_attention(q, k, v, meta, *cache)
        return linear((out * gate.sigmoid()).flatten(1), self.o, out_dtype)


####### 线性注意力：卷积历史和递归矩阵都按请求的状态槽读写
class LinearAttention:
    def __init__(self, c, w, name):
        self.key_heads = c.linear_num_key_heads // w.tp_size
        self.value_dim = c.linear_value_head_dim
        self.eps = c.rms_norm_eps
        k = c.linear_num_key_heads * c.linear_key_head_dim
        v = c.linear_num_value_heads * c.linear_value_head_dim
        self.qkv = w.load(name + "in_proj_qkv.weight", 0, [k, k, v])
        self.conv = w.load(name + "conv1d.weight", 0, [k, k, v])
        self.z = w.load(name + "in_proj_z.weight", 0)
        self.a = w.load(name + "in_proj_a.weight", 0)
        self.b = w.load(name + "in_proj_b.weight", 0)
        self.decay_rate = w.load(name + "A_log", 0).float().exp()
        self.bias = w.load(name + "dt_bias", 0).float()
        self.norm = w.load(name + "norm.weight")
        self.out = w.load(name + "out_proj.weight", 1)

    def __call__(self, x, angles, meta, cache, out_dtype):
        history, state = cache
        qkv = causal_conv(linear(x, self.qkv), self.conv, history, meta)
        decay = torch.exp(-self.decay_rate * F.softplus(linear(x, self.a).float() + self.bias))
        beta = linear(x, self.b).sigmoid()
        y = gated_delta(qkv, decay, beta, state, meta, self.key_heads)
        gate = linear(x, self.z).view_as(y)
        y = gated_norm(y, gate, self.norm, self.eps)
        return linear(y.flatten(1), self.out, out_dtype)


####### 一个 decoder 层的两个残差分支
class DecoderLayer:
    def __init__(self, c, weights, index):
        name = f"model.language_model.layers.{index}."
        self.eps = c.rms_norm_eps
        self.out_dtype = torch.float32 if weights.tp_size == 2 else torch.bfloat16
        self.input_norm = weights.load(name + "input_layernorm.weight")
        self.post_norm = weights.load(name + "post_attention_layernorm.weight")
        if c.layer_types[index] == "full_attention":
            self.attention = FullAttention(c, weights, name + "self_attn.")
        else:
            self.attention = LinearAttention(c, weights, name + "linear_attn.")
        self.gate = weights.load(name + "mlp.gate_proj.weight", 0)
        self.up = weights.load(name + "mlp.up_proj.weight", 0)
        self.down = weights.load(name + "mlp.down_proj.weight", 1)

    def attention_part(self, x, angles, meta, cache):
        return self.attention(rms_norm(x, self.input_norm, self.eps), angles, meta, cache,
                              self.out_dtype)

    def ffn_part(self, x):
        x = rms_norm(x, self.post_norm, self.eps)
        return gated_ffn(x, self.gate, self.up, self.down, self.out_dtype)


####### 文本模型：词嵌入 → decoder 层 → 最终归一化 → 所选行的词表分数
class QwenModel:
    def __init__(self, config, c, tp, device):
        w = Weights(config.model, tp.rank, tp.size, device)
        self.tp = tp
        self.eps = c.rms_norm_eps
        self.embedding = w.load("model.language_model.embed_tokens.weight", 0)
        self.vocab_start = tp.rank * len(self.embedding)
        self.layers = [DecoderLayer(c, w, i) for i in range(len(c.layer_types))]
        self.norm = w.load("model.language_model.norm.weight")
        self.head = w.load("lm_head.weight", 0)
        rope = c.rope_parameters
        dim = int(c.head_dim * rope["partial_rotary_factor"])
        exponents = torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim
        self.inv_freq = 1 / rope["rope_theta"] ** exponents

    def embed(self, ids):
        local_ids = ids - self.vocab_start
        inside = (local_ids >= 0) & (local_ids < len(self.embedding))
        return self.embedding[local_ids.clamp(0, len(self.embedding) - 1)] * inside[:, None]

    def angles(self, positions):
        phase = positions[:, None, None].float() * self.inv_freq
        return phase.cos().bfloat16(), phase.sin().bfloat16()

    def forward(self, input_ids, positions, meta, cache):
        x = self.tp.all_reduce(self.embed(input_ids))
        angles = self.angles(positions)
        for layer, layer_cache in zip(self.layers, cache.layers):
            part = layer.attention_part(x, angles, meta, layer_cache)
            x = x + self.tp.all_reduce(part).to(x.dtype)
            x = x + self.tp.all_reduce(layer.ffn_part(x)).to(x.dtype)
        return rms_norm(x, self.norm, self.eps)

    def compute_logits(self, hidden):
        return self.tp.all_gather(linear(hidden, self.head))
