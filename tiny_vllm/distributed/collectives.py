import torch
from cuda.bindings import runtime


def _cuda(call):
    status, *values = call
    if status != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA Runtime: {status.name}")
    return values[0] if values else None


####### 两个 rank 用 CUDA IPC 交换显存地址，Pipe 只传句柄和就绪信号
class TensorParallel:
    def __init__(self, rank, size, peer, buffer_bytes):
        self.rank = rank
        self.size = size
        self.peer = peer
        self.buffer_bytes = buffer_bytes
        if size == 2:
            if not torch.cuda.can_device_access_peer(rank, 1 - rank):
                raise ValueError("TP=2 需要两张支持双向 P2P 的 GPU")
            self.local = _cuda(runtime.cudaMalloc(buffer_bytes))
            handle = _cuda(runtime.cudaIpcGetMemHandle(self.local))
            peer.send_bytes(handle.reserved)
            handle.reserved = peer.recv_bytes()
            self.remote = _cuda(runtime.cudaIpcOpenMemHandle(handle, runtime.cudaIpcMemLazyEnablePeerAccess))

    def _barrier(self):
        self.peer.send_bytes(b"1")
        self.peer.recv_bytes()

    def _read_peer(self, local):
        local = local.contiguous()
        nbytes = local.numel() * local.element_size()
        if nbytes > self.buffer_bytes:
            raise ValueError("TP 交换缓冲区小于本轮张量")
        stream = torch.cuda.current_stream()
        kind = runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        _cuda(runtime.cudaMemcpyAsync(self.local, local.data_ptr(), nbytes, kind, stream.cuda_stream))
        stream.synchronize()
        self._barrier()  # 两端都已写好，才可读对方
        other = torch.empty_like(local)
        _cuda(runtime.cudaMemcpyAsync(other.data_ptr(), self.remote, nbytes, kind, stream.cuda_stream))
        stream.synchronize()
        self._barrier()  # 两端都已读完，下一次通信才可覆盖
        return other

    ####### AllReduce 求和，AllGather 按 rank 顺序拼完整词表
    def all_reduce(self, tensor):
        if self.size == 1:
            return tensor
        return tensor + self._read_peer(tensor)

    def all_gather(self, tensor):
        if self.size == 1:
            return tensor
        other = self._read_peer(tensor)
        parts = (tensor, other) if self.rank == 0 else (other, tensor)
        return torch.cat(parts, dim=-1)

    def close(self):
        if self.size == 2:
            _cuda(runtime.cudaIpcCloseMemHandle(self.remote))
            self._barrier()
            _cuda(runtime.cudaFree(self.local))
            self.peer.close()
