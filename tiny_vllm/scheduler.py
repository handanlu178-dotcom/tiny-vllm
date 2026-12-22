from dataclasses import dataclass
from itertools import islice

from .request import Output, PlanItem


####### CPU 在上一轮执行期间可以提前算出的输入范围和 KV 写入位置
@dataclass
class Candidate:
    start: int
    end: int
    pages: tuple[int, ...]
    indices: tuple[int, ...]


class Scheduler:
    def __init__(self, config, cache, eos_ids):
        self.config = config
        self.cache = cache
        self.eos_ids = eos_ids
        self.waiting = {}   # dict 保留入队顺序
        self.running = {}
        self.static_batch = set()
        self.prepared = {}
        self.events = []
        self.stats = dict(prompt_tokens=0, reused_tokens=0, preemptions=0, recomputed_tokens=0)

    ####### add_request：把新请求放进等待队列
    def add_request(self, req):
        self.waiting[req.request_id] = req
        self.stats["prompt_tokens"] += len(req.prompt_ids)

    def _finish(self, req, reason, token=None, error=None):
        rid = req.request_id
        self.cache.free(rid)
        self.waiting.pop(rid, None)
        self.running.pop(rid, None)
        self.static_batch.discard(rid)
        req.finish_reason = reason
        self.events.append(Output(rid, token, reason, error))

    def cancel(self, rid):
        req = self.running.get(rid) or self.waiting.get(rid)
        if req is not None:
            self._finish(req, "cancelled")

    def _kv_indices(self, pages, start, end):
        size = self.cache.page_size
        return tuple(pages[p // size] * size + p % size for p in range(start, end))

    def _candidate(self, req, start, length):
        end = min(length, start + self.config.chunk_size)
        if self.cache.enabled and start < len(req.prompt_ids):
            boundary = (start // self.cache.interval + 1) * self.cache.interval
            end = min(end, boundary)
        pages = self.cache.tables.get(req.request_id, ())
        allocated_end = len(pages) * self.cache.page_size
        indices = self._kv_indices(pages, start, min(end, allocated_end))
        return Candidate(start, end, pages, indices)

    def prepare_next(self, plan):
        in_flight = {item.request_id: item for item in plan}
        self.prepared = {}
        waiting = islice(self.waiting.values(), self.config.max_requests)
        for req in (*self.running.values(), *waiting):
            item = in_flight.get(req.request_id)
            start = item.end if item else req.computed
            length = req.num_tokens
            if item and item.sample:
                length += 1  # 新 token 的 ID 等上一轮返回后再填
            self.prepared[req.request_id] = self._candidate(req, start, length)

    ####### 抢占较晚接纳的请求，保留已经发给用户的 token
    def _preempt(self, req):
        rid = req.request_id
        req.replay_until = max(req.replay_until, req.computed)
        req.computed = 0
        self.cache.free(rid)
        del self.running[rid]
        self.waiting[rid] = req
        self.stats["preemptions"] += 1

    ####### 为一个请求确定输入范围，分配 KV 页和线性状态槽
    def _plan_request(self, req, budget, younger):
        c = self.config
        rid = req.request_id
        if req.max_new_tokens == 0:
            self._finish(req, "length")
            return None
        if req.num_tokens > min(c.max_position, c.num_pages * c.page_size):
            self._finish(req, "error", error="单个请求超出上下文或 KV 页容量")
            return None

        new = rid in self.waiting
        if new and not self.cache.free_slots:
            return None
        prefix = None
        if new and self.cache.enabled:
            known = req.tokens(0, req.replay_until + 1) if req.replay_until else req.prompt_ids
            prefix = self.cache.lookup_prefix(known)
        start = prefix.length if prefix else req.computed
        candidate = self.prepared.get(rid)
        if candidate is None or candidate.start != start:
            candidate = self._candidate(req, start, req.num_tokens)
        end = min(candidate.end, start + budget)

        pages = self.cache.allocate_slots(rid, end, prefix)
        if pages is None:
            for victim in reversed(younger):
                if victim in self.running:
                    self._preempt(self.running[victim])
                    pages = self.cache.allocate_slots(rid, end)
                    if pages is not None:
                        break
        if pages is None:
            return None
        if new:
            self.running[rid] = self.waiting.pop(rid)
            req.computed = start
            if prefix and req.replay_until == 0:
                self.stats["reused_tokens"] += start
        indices = candidate.indices[:end - start]
        if pages != candidate.pages:
            indices = self._kv_indices(pages, start, end)
        sample = end == req.num_tokens
        decode = sample and start >= len(req.prompt_ids) and end == start + 1
        return PlanItem(request_id=rid, token_ids=req.tokens(start, end), start=start,
                        block_table=pages, kv_indices=indices, state_slot=self.cache.slots[rid],
                        new_slot=new, sample=sample, decode=decode,
                        restore_slot=prefix.slot if prefix else None)

    ####### schedule：先选运行中的请求，再从等待队列接纳新请求
    def _candidates(self):
        running, waiting = list(self.running), list(self.waiting)
        for i, rid in enumerate(running):
            if rid in self.running:  # 前面的请求可能已经抢占它
                yield self.running[rid], running[i + 1:]
        for rid in waiting:
            if self.config.batching == "continuous" or rid in self.static_batch:
                yield self.waiting[rid], ()

    def schedule(self):
        c = self.config
        if c.batching == "static" and not self.static_batch:
            self.static_batch.update(islice(self.waiting, c.max_requests))
        plan = []
        budget = c.max_batch_tokens
        for req, younger in self._candidates():
            if not budget:
                break
            item = self._plan_request(req, budget, younger)
            if item is not None:
                plan.append(item)
                budget -= len(item.token_ids)
        for item in plan:
            item.save_slot = self.cache.reserve_snapshot(self.running[item.request_id], item.end)
        self.prepared.clear()
        return plan

    ####### update_from_output：所有 rank 完成后推进位置、发布快照、处理 EOS
    def update_from_output(self, plan, result, cancelled=()):
        for item in plan:
            if item.save_slot is not None:
                self.cache.publish(item.save_slot)
        for rid in cancelled:
            self.cancel(rid)
        for item in plan:
            req = self.running.get(item.request_id)
            if req is None:
                continue
            req.computed = item.end
            self.stats["recomputed_tokens"] += max(0, min(item.end, req.replay_until) - item.start)
            if item.sample:
                token = result[item.request_id]
                req.output_ids.append(token)
                if token in self.eos_ids and not req.ignore_eos:
                    self._finish(req, "stop", token)
                elif len(req.output_ids) == req.max_new_tokens:
                    self._finish(req, "length", token)
                else:
                    self.events.append(Output(req.request_id, token))
        events, self.events = self.events, []
        return events
