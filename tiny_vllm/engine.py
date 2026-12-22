import json
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from threading import Lock

from transformers import AutoTokenizer

from .cache_manager import KVCacheManager
from .gpu_executor import GPUExecutor
from .model.weights import text_config
from .request import Request
from .scheduler import Scheduler


####### 推理和缓存配置
@dataclass
class EngineConfig:
    model: str
    tp_size: int = 1
    batching: str = "continuous"
    page_size: int = 16
    num_pages: int = 256
    max_requests: int = 8
    max_batch_tokens: int = 256
    chunk_size: int = 128
    snapshot_slots: int = 4
    snapshot_interval: int | None = None
    cuda_graph: bool = False
    async_scheduling: bool = False
    max_position: int = 0  # 由模型配置填写

    def __post_init__(self):
        if self.tp_size not in (1, 2) or self.batching not in ("static", "continuous"):
            raise ValueError("tp_size 应为 1 或 2，batching 应为 static 或 continuous")
        if min(self.page_size, self.num_pages, self.max_requests, self.max_batch_tokens, self.chunk_size) < 1:
            raise ValueError("页长、页数、批大小和每轮 token 预算必须为正数")
        if self.snapshot_interval is None:
            self.snapshot_interval = 4 * self.page_size
        if self.snapshot_slots < 0 or self.snapshot_interval < 1 or self.snapshot_interval % self.page_size:
            raise ValueError("快照槽数不能为负，快照间隔必须是页长的正整数倍")


class Engine:
    ####### 保存配置、准备 tokenizer、加载各卡权重、分配缓存，再创建 Scheduler
    def __init__(self, config):
        self.config = config
        text = text_config(config.model)
        config.max_position = text.max_position_embeddings
        self.vocab_size = text.vocab_size
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, local_files_only=True)
        generation = Path(config.model) / "generation_config.json"
        eos = json.loads(generation.read_text()).get("eos_token_id") if generation.exists() else None
        if eos is None:
            eos = text.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.ids = count()
        self.lock = Lock()
        self.step_lock = Lock()
        self.cancelled = set()
        self.executor = GPUExecutor(config)
        self.executor.initialize_cache(config)
        self.scheduler = Scheduler(config, KVCacheManager(config), eos_ids)

    ####### add_request：接收文本或 token IDs，登记并入队
    def add_request(self, prompt, max_new_tokens=32, ignore_eos=False):
        if isinstance(prompt, str):
            tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        elif isinstance(prompt, list):
            tokens = prompt.copy()
        else:
            raise ValueError("prompt 应为文本或 token ID 列表")
        if not tokens or any(type(t) is not int or not 0 <= t < self.vocab_size for t in tokens):
            raise ValueError("prompt 需要至少一个有效的 token ID")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens 必须是非负整数")
        with self.lock:
            req = Request(str(next(self.ids)), tokens, max_new_tokens, ignore_eos)
            self.scheduler.add_request(req)
        return req

    def cancel(self, request_id):
        with self.lock:
            if request_id in self.scheduler.waiting or request_id in self.scheduler.running:
                self.cancelled.add(request_id)

    ####### step：调度 → 执行 → 处理在途取消 → 按真实结果更新
    def step(self):
        with self.step_lock:
            with self.lock:
                for rid in self.cancelled:
                    self.scheduler.cancel(rid)
                self.cancelled.clear()
                plan = self.scheduler.schedule()

            def prepare_next():
                with self.lock:
                    self.scheduler.prepare_next(plan)

            prepare = prepare_next if self.config.async_scheduling else None
            result = self.executor.execute_model(plan, prepare) if plan else {}
            with self.lock:
                events = self.scheduler.update_from_output(plan, result, self.cancelled)
                self.cancelled.clear()
                return events

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def shutdown(self):
        with self.step_lock:
            self.executor.shutdown()
