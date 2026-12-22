"""Scheduler 调用的本地缓存管理接口。block_table 按逻辑页顺序记录物理块号。

lookup_prefix(token_ids)
    请求入队后、首次调度或抢占恢复时，查找可复用的最长前缀。
    返回命中的 token 数和对应的物理块号。对混合注意力模型，命中边界
    还需有可恢复的线性注意力状态快照。

allocate_slots(request_id, target_num_tokens)
    调度一轮前，传入请求 ID 和本轮结束时需要容纳的 token 总数。
    首次分配时接入已命中的前缀块，后续分配沿用原页表；先使用末页
    剩余空间，再按需补页。成功后返回更新的 block_table，容量不足时
    告知 Scheduler，并保留请求原有的映射和引用计数。

free(request_id)
    请求完成、取消或被抢占时，等在途计算用完这些块，再移除请求页表，
    递减各块的引用计数。引用数归零的完整前缀块可保留供后续命中；
    需要腾出空间时再淘汰其索引并复用物理块。
"""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import blake2b
from struct import pack


####### 完整前缀的 KV 页和同一位置的线性状态快照
@dataclass
class Prefix:
    key: bytes
    length: int
    pages: tuple[int, ...]
    slot: int
    users: int = 0


class KVCacheManager:
    def __init__(self, config):
        self.page_size = config.page_size
        self.interval = config.snapshot_interval
        self.version = str(config.model).encode()
        self.refs = [0] * config.num_pages  # 请求页表和前缀索引各持有一份引用
        self.free_pages = list(reversed(range(config.num_pages)))
        self.free_slots = list(reversed(range(config.max_requests)))
        self.free_snapshots = list(range(config.max_requests, config.max_requests + config.snapshot_slots))
        self.enabled = bool(self.free_snapshots)
        self.tables = {}
        self.slots = {}
        self.hits = {}
        self.prefixes = OrderedDict()
        self.pending = {}  # 所有 rank 写完后才发布

    ####### 查找最长前缀，至少留一个输入 token 计算 logits
    def _boundaries(self, tokens, limit):
        key = self.version
        boundaries = {}
        for end in range(self.page_size, limit + 1, self.page_size):
            page = tokens[end - self.page_size:end]
            key = blake2b(key + pack(f"<{len(page)}I", *page), digest_size=16).digest()
            if end % self.interval == 0:
                boundaries[end] = key
        return boundaries

    def lookup_prefix(self, token_ids):
        if self.enabled:
            keys = self._boundaries(token_ids, len(token_ids) - 1)
            for key in reversed(keys.values()):
                if key in self.prefixes:
                    return self.prefixes[key]
        return None

    def _release_pages(self, pages):
        for page in pages:
            self.refs[page] -= 1
            if self.refs[page] == 0:
                self.free_pages.append(page)

    def _evict_oldest(self):
        for key, prefix in self.prefixes.items():
            if prefix.users == 0:
                del self.prefixes[key]
                self._release_pages(prefix.pages)
                self.free_snapshots.append(prefix.slot)
                return True
        return False

    ####### 分配或扩展页表，失败时保留原有映射
    def allocate_slots(self, request_id, target_num_tokens, prefix=None):
        new = request_id not in self.tables
        if new and not self.free_slots:
            return None
        pages = self.tables.get(request_id, prefix.pages if prefix else ())
        needed = (target_num_tokens + self.page_size - 1) // self.page_size - len(pages)
        if needed > len(self.free_pages):
            protected = set(pages)
            for table in self.tables.values():
                protected.update(table)
            if needed > len(self.refs) - len(protected):
                return None
        if new:
            self.slots[request_id] = self.free_slots.pop()
            if prefix:
                self.hits[request_id] = prefix
                prefix.users += 1
                self.prefixes.move_to_end(prefix.key)
                for page in pages:
                    self.refs[page] += 1
        while needed > len(self.free_pages):
            self._evict_oldest()
        if needed > 0:
            extra = tuple(self.free_pages.pop() for _ in range(needed))
            for page in extra:
                self.refs[page] += 1
            pages += extra
        self.tables[request_id] = pages
        return pages

    ####### 先预留快照，等本轮完成再让后续请求命中
    def reserve_snapshot(self, request, end):
        if not self.enabled or end % self.interval or end > len(request.prompt_ids):
            return None
        key = self._boundaries(request.prompt_ids, end)[end]
        if key in self.prefixes or any(p.key == key for p in self.pending.values()):
            return None
        if not self.free_snapshots and not self._evict_oldest():
            return None
        slot = self.free_snapshots.pop()
        pages = self.tables[request.request_id][:end // self.page_size]
        self.pending[slot] = Prefix(key, end, pages, slot)
        return slot

    def publish(self, slot):
        prefix = self.pending.pop(slot)
        for page in prefix.pages:
            self.refs[page] += 1
        self.prefixes[prefix.key] = prefix

    ####### 请求完成、取消或被抢占后归还页和私有状态槽
    def free(self, request_id):
        if request_id in self.tables:
            self._release_pages(self.tables.pop(request_id))
            self.free_slots.append(self.slots.pop(request_id))
        if request_id in self.hits:
            self.hits.pop(request_id).users -= 1
