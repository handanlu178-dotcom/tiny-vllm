"""GPUExecutor 调用的单卡执行接口。每个 Worker 持有本卡的模型分片和缓存张量。

__init__(config, rank, device)
    rank 是 Worker 在 TP 组内的编号，device 指定它使用的 GPU。
    绑定设备，加入 TP 通信组，按 rank 加载本卡负责的权重分片。

initialize_cache(cache_config)
    权重加载后，Engine 确定缓存容量，由 GPUExecutor 把配置传给各 Worker。
    在本卡为全注意力层分配 KV 页池，为线性注意力层分配卷积和递归状态槽。

execute_model(plan)
    接收 GPUExecutor 派发的本轮计划，将输入 token、位置、页表和状态槽
    交给本卡的 ModelRunner。运行模型分片，读写本卡缓存，参与 TP 通信。
    需要采样时，由 rank 0 将请求 ID 和新 token ID 返回给 GPUExecutor；
    仍在处理 prompt 中间块的请求只推进计算进度。

shutdown()
    等本卡在途计算结束，释放模型、缓存和本 rank 持有的通信资源，
    向 GPUExecutor 报告已关闭。
"""

import traceback

import torch

from .distributed.collectives import TensorParallel
from .model.weights import text_config
from .model_runner import ModelRunner


####### 每张卡的缓存池，状态槽的后半段留给只读前缀快照
class DeviceCache:
    def __init__(self, config, text, device):
        c = text
        full = c.layer_types.count("full_attention")
        recurrent = c.layer_types.count("linear_attention")
        keys = c.linear_num_key_heads // config.tp_size
        values = c.linear_num_value_heads // config.tp_size
        dk, dv = c.linear_key_head_dim, c.linear_value_head_dim
        slots = config.max_requests + config.snapshot_slots
        self.kv = torch.empty((full, 2, config.num_pages, config.page_size,
                               c.num_key_value_heads // config.tp_size, c.head_dim),
                              dtype=torch.bfloat16, device=device)
        self.history = torch.empty((slots, recurrent, 2 * keys * dk + values * dv,
                                    c.linear_conv_kernel_dim - 1), dtype=torch.bfloat16, device=device)
        self.state = torch.empty((slots, recurrent, values, dk, dv), dtype=torch.float32, device=device)
        self.layers = []
        i = j = 0
        for kind in c.layer_types:
            if kind == "full_attention":
                self.layers.append((self.kv[i, 0], self.kv[i, 1]))
                i += 1
            else:
                self.layers.append((self.history[:, j], self.state[:, j]))
                j += 1

    def copy_state(self, src, dst):
        self.history[dst].copy_(self.history[src])
        self.state[dst].copy_(self.state[src])

    def start_request(self, slot, snapshot):
        if snapshot is None:
            self.history[slot].zero_()
            self.state[slot].zero_()
        else:
            self.copy_state(snapshot, slot)


####### Worker 绑定一张卡，加载权重后再分配缓存
class Worker:
    def __init__(self, config, rank, device, peer):
        torch.cuda.set_device(device)
        self.device = device
        self.text = text_config(config.model)
        c = self.text
        if c.linear_conv_kernel_dim != 4:
            raise ValueError("该文本模型要求四点因果卷积")
        size = max(4 * config.max_batch_tokens * c.hidden_size,
                   2 * config.max_requests * (c.vocab_size // config.tp_size))
        self.tp = TensorParallel(rank, config.tp_size, peer, size)
        self.runner = ModelRunner(config, c, self.tp, device)
        self.runner.load_model()

    def initialize_cache(self, config):
        self.runner.initialize_cache(DeviceCache(config, self.text, self.device))
        return self.peak_bytes()

    def peak_bytes(self):
        mailbox = self.tp.buffer_bytes if self.tp.size == 2 else 0
        return torch.cuda.max_memory_reserved(self.device) + mailbox

    def execute_model(self, plan):
        result = self.runner.execute_model(plan)
        torch.cuda.synchronize(self.device)  # 此后 Scheduler 才可以复用页和槽
        return result, self.peak_bytes()

    def shutdown(self):
        torch.cuda.synchronize(self.device)
        self.tp.close()
        del self.runner


####### 每个 Worker 进程按相同顺序接收 Engine 的命令
@torch.inference_mode()
def worker_main(config, rank, channel, peer):
    try:
        worker = Worker(config, rank, torch.device("cuda", rank), peer)
        channel.send((True, None))
        while True:
            command, payload = channel.recv()
            if command == "shutdown":
                worker.shutdown()
                channel.send((True, None))
                break
            if command == "initialize_cache":
                result = worker.initialize_cache(payload)
            else:
                result = worker.execute_model(payload)
            channel.send((True, result))
    except Exception:
        channel.send((False, traceback.format_exc()))
    finally:
        channel.close()
