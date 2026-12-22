"""Engine 调用的 GPU 执行接口。一个 GPUExecutor 管理一个 TP 组。

__init__(config)
    Engine 启动时传入模型路径、GPU 设备和 TP 大小。每张 GPU 启动一个
    Worker，为其指定 rank 和设备，等待各 Worker 建立通信并加载本卡的权重分片。

execute_model(plan)
    每轮由 Engine 传入 Scheduler 排好的计划，包含请求 ID、本轮输入
    token 及位置、KV 页表、线性状态槽和需要采样的行。TP=2 时，将同一份
    计划发给两个 Worker，由它们协作完成一次前向，各自读写本卡缓存。
    向 Engine 返回一份本轮结果：用请求 ID 对应新生成的 token ID；
    仍在处理 prompt 中间块的请求本轮没有新 token。

shutdown()
    Engine 关闭时调用。停止派发新计划，等待在途 GPU 工作结束，通知
    各 Worker 释放本卡资源并退出，回收通信资源和 Worker 进程。
"""

import multiprocessing as mp
from multiprocessing.connection import wait

from .worker import worker_main


####### 每张卡启动一个 Worker，所有 rank 收到同一份计划
class GPUExecutor:
    def __init__(self, config):
        ctx = mp.get_context("spawn")
        self.workers = []
        self.channels = []
        peers = ctx.Pipe() if config.tp_size == 2 else (None,)
        try:
            for rank in range(config.tp_size):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=worker_main, args=(config, rank, child, peers[rank]))
                proc.start()
                child.close()
                self.workers.append(proc)
                self.channels.append(parent)
            for peer in peers:
                if peer is not None:
                    peer.close()
            self._receive()
        except BaseException:
            self._stop_workers()
            raise

    def _receive(self):
        pending = {channel: rank for rank, channel in enumerate(self.channels)}
        replies = [None] * len(pending)
        while pending:
            for channel in wait(pending):
                ok, value = channel.recv()
                if not ok:
                    raise RuntimeError(value)
                replies[pending.pop(channel)] = value
        return replies

    def _call(self, command, payload, while_running=None):
        try:
            for channel in self.channels:
                channel.send((command, payload))
            if while_running:
                while_running()
            return self._receive()
        except BaseException:
            self._stop_workers()
            raise

    def initialize_cache(self, config):
        self.peak_bytes = self._call("initialize_cache", config)

    def execute_model(self, plan, while_running=None):
        replies = self._call("execute_model", plan, while_running)
        self.peak_bytes = [peak for _, peak in replies]
        return replies[0][0]  # 仅 rank 0 负责采样

    ####### 关闭正常 Worker，异常退出时一并回收另一端
    def _stop_workers(self):
        for proc in self.workers:
            if proc.is_alive():
                proc.terminate()
        for proc in self.workers:
            proc.join()
        for channel in self.channels:
            channel.close()
        self.channels.clear()

    def shutdown(self):
        if self.channels:
            self._call("shutdown", None)
            for proc in self.workers:
                proc.join()
            for channel in self.channels:
                channel.close()
            self.channels.clear()
