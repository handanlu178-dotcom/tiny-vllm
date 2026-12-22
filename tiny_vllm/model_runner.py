"""每个 Worker 持有一个 ModelRunner，负责在本卡执行一轮模型前向。

load_model()
    由 Worker 在启动时调用。按本卡的 TP rank 加载权重分片，保存本卡模型。

execute_model(plan)
    1. 打包输入。按计划收集各请求本轮要算的 token ID 和请求内的绝对位置。
       例如 A decode 1 个 token，B prefill 3 个 token，打包后的请求边界为
       [0, 1, 4]：第 0 行属于 A，第 1 至 3 行属于 B。
    2. 准备缓存索引。使用 CacheManager 已分配的页表，确定新 KV 的写入槽，
       并为线性注意力层准备各请求的状态槽。例如页长为 4，A 的页表是 [7, 2]，
       前 4 个 token 的 KV 在块 7，第 5 个 token 的 KV 应写入块 2 的第 0 格。
    3. 调用本卡模型。各层在 forward 时计算本轮的新状态：GQA 算子计算 Q/K/V，
       按索引写入新 K/V 并读取可见前缀；Gated DeltaNet 更新卷积历史和递归状态。
       已捕获的纯 decode 批次可重放 CUDA Graph，混合批次走 eager 路径。
    4. 选取需要生成的输出行。如果 B 还有后续 prompt，本轮只取 A 的输出行
       调用 model.compute_logits()。如果本轮没有需要生成的行，各 rank 均跳过此步。
    5. 采样并返回。各 rank 得到完整 logits 后，由 rank 0 的 ModelRunner
       在 execute_model(plan) 中对每行沿词表维取 argmax，得到该请求的新 token ID。
       Worker 将请求 ID 与 token ID 交给 GPUExecutor，再由 GPUExecutor 返回给 Engine。
"""

from typing import NamedTuple

import torch

from .model.qwen import QwenModel
from .ops.layers import rms_norm
from .request import PlanItem


####### 把不同长度的请求按行拼在一起，starts 标出各请求的起止行
class Batch(NamedTuple):
    ids: torch.Tensor
    positions: torch.Tensor
    starts: torch.Tensor
    owners: torch.Tensor
    slots: torch.Tensor
    pages: torch.Tensor
    kv_indices: torch.Tensor


def pack_batch(plan, num_pages, device):
    ids, positions, owners, slots, tables, indices = [], [], [], [], [], []
    starts = [0]
    for i, item in enumerate(plan):
        ids.extend(item.token_ids)
        positions.extend(range(item.start, item.end))
        owners.extend([i] * len(item.token_ids))
        slots.append(item.state_slot)
        tables.append(item.block_table + (0,) * (num_pages - len(item.block_table)))
        indices.extend(item.kv_indices)
        starts.append(len(ids))
    arrays = (ids, positions, starts, owners, slots, tables, indices)
    return Batch(*(torch.tensor(a, dtype=torch.long, device=device) for a in arrays))


####### 纯 decode 的 CUDA Graph：固定输入地址，重放前更新内容
class DecodeGraph:
    def __init__(self, model, batch, cache):
        self.batch = batch
        self.model = model
        pool = torch.cuda.graph_pool_handle()

        def capture(fn, *args):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                result = fn(*args)
            return graph, result

        # 先在侧流预热实际算子，再捕获。启动时的虚拟请求使用空闲槽。
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            model.forward(batch.ids, batch.positions, batch, cache)
        stream.synchronize()
        if model.tp.size == 1:
            self.full, self.hidden = capture(model.forward, batch.ids, batch.positions, batch, cache)
            return

        # TP=2 的通信需要 CPU 握手，每个图只捕获两个通信点之间的本地计算。
        self.embed, self.embedding = capture(model.embed, batch.ids)
        self.rope, self.angles = capture(model.angles, batch.positions)
        self.x = torch.empty_like(self.embedding)
        self.parts = []
        for layer, layer_cache in zip(model.layers, cache.layers):
            self.parts.append(capture(layer.attention_part, self.x, self.angles, batch, layer_cache))
            self.parts.append(capture(layer.ffn_part, self.x))
        self.norm, self.hidden = capture(rms_norm, self.x, model.norm, model.eps)

    def replay(self, batch):
        for target, source in zip(self.batch, batch):
            target.copy_(source)
        if self.model.tp.size == 1:
            self.full.replay()
        else:
            self.embed.replay()
            self.x.copy_(self.model.tp.all_reduce(self.embedding))
            self.rope.replay()
            for graph, part in self.parts:
                graph.replay()
                self.x.add_(self.model.tp.all_reduce(part).to(self.x.dtype))
            self.norm.replay()
        return self.hidden


class ModelRunner:
    def __init__(self, config, text, tp, device):
        self.config = config
        self.text = text
        self.tp = tp
        self.device = device
        self.graphs = {}

    ####### 加载本卡模型分片，按常用的 decode 批大小预热
    def load_model(self):
        self.model = QwenModel(self.config, self.text, self.tp, self.device)

    def initialize_cache(self, cache):
        self.cache = cache
        if self.config.cuda_graph:
            for size in (1, 2, 4, 8):
                if size > min(self.config.max_requests, self.config.num_pages, self.config.max_batch_tokens):
                    break
                plan = [PlanItem(str(i), [0], 0, (i,), (i * self.config.page_size,),
                                 state_slot=i, new_slot=True, sample=True, decode=True)
                        for i in range(size)]
                for i in range(size):
                    cache.start_request(i, None)
                batch = pack_batch(plan, self.config.num_pages, self.device)
                self.graphs[size] = DecodeGraph(self.model, batch, cache)

    ####### 打包输入、执行模型、保存快照、只在需要生成的行上取 argmax
    def execute_model(self, plan):
        batch = pack_batch(plan, self.config.num_pages, self.device)
        for item in plan:
            if item.new_slot:
                self.cache.start_request(item.state_slot, item.restore_slot)
        graph = self.graphs.get(len(plan))
        if graph is not None and all(item.decode for item in plan):
            hidden = graph.replay(batch)
        else:
            hidden = self.model.forward(batch.ids, batch.positions, batch, self.cache)
        for item in plan:
            if item.save_slot is not None:
                self.cache.copy_state(item.state_slot, item.save_slot)

        rows, request_ids = [], []
        end = 0
        for item in plan:
            end += len(item.token_ids)
            if item.sample:
                rows.append(end - 1)
                request_ids.append(item.request_id)
        if not rows:
            return {}
        logits = self.model.compute_logits(hidden[rows])
        if self.tp.rank == 0:
            return dict(zip(request_ids, logits.argmax(dim=-1).tolist()))
        return {}
