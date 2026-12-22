from dataclasses import dataclass, field


####### 一个请求和一次输出
@dataclass
class Request:
    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    ignore_eos: bool = False
    output_ids: list[int] = field(default_factory=list)
    computed: int = 0       # 已写入本次 KV 和线性状态的 token 数
    replay_until: int = 0   # 抢占前已算到的位置
    finish_reason: str | None = None

    @property
    def num_tokens(self):
        return len(self.prompt_ids) + len(self.output_ids)

    def tokens(self, start, end):
        split = len(self.prompt_ids)
        return self.prompt_ids[start:end] + self.output_ids[max(0, start - split):max(0, end - split)]


@dataclass
class Output:
    request_id: str
    token_id: int | None = None
    finish_reason: str | None = None
    error: str | None = None


####### Scheduler 发给每个 Worker 的一条计划
@dataclass
class PlanItem:
    request_id: str
    token_ids: list[int]
    start: int
    block_table: tuple[int, ...]
    kv_indices: tuple[int, ...]
    state_slot: int
    new_slot: bool
    sample: bool
    decode: bool
    restore_slot: int | None = None
    save_slot: int | None = None

    @property
    def end(self):
        return self.start + len(self.token_ids)
