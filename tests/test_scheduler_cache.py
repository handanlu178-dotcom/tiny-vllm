from tiny_vllm.cache_manager import KVCacheManager
from tiny_vllm.engine import EngineConfig
from tiny_vllm.request import Request
from tiny_vllm.scheduler import Scheduler


def scheduler(**options):
    config = EngineConfig("test", page_size=2, snapshot_interval=2, max_position=64, **options)
    return Scheduler(config, KVCacheManager(config), {99})


def finish_round(s, plan, token=7):
    return s.update_from_output(plan, {row.request_id: token for row in plan if row.sample})


####### 整页命中必须等到快照发布，并保留最后一个 prompt token
def test_shared_prefix_and_atomic_allocation():
    s = scheduler(num_pages=3, snapshot_slots=1)
    s.add_request(Request("first", [1, 2, 3, 4], 1))
    plan = s.schedule()
    assert s.cache.lookup_prefix([1, 2, 9]) is None
    finish_round(s, plan)
    cached = s.cache.lookup_prefix([1, 2, 9])
    assert cached.length == 2 and s.cache.lookup_prefix([1, 2]) is None
    s.add_request(Request("second", [1, 2, 8], 3))
    plan = s.schedule()
    second = next(row for row in plan if row.request_id == "second")
    assert second.restore_slot == cached.slot and second.block_table[:1] == cached.pages
    assert second.state_slot != cached.slot and cached.users == 1
    before = (dict(s.cache.tables), list(s.cache.refs), list(s.cache.free_pages))
    assert s.cache.allocate_slots("second", 10) is None
    assert before == (s.cache.tables, s.cache.refs, s.cache.free_pages)
    finish_round(s, plan)
    s.cancel("second")
    assert cached.users == 0


####### 抢占保留已输出的 token，恢复只重算已经完成的位置
def test_preemption_and_no_duplicate_tokens():
    s = scheduler(num_pages=3, snapshot_slots=0)
    for rid in ("older", "younger"):
        s.add_request(Request(rid, [1, 2], 4))
    events = []
    for _ in range(16):
        plan = s.schedule()
        s.prepare_next(plan)
        events.extend(finish_round(s, plan))
        if not s.running and not s.waiting:
            break
    assert s.stats["preemptions"] >= 1 and s.stats["recomputed_tokens"] >= 2
    for rid in ("older", "younger"):
        assert [e.token_id for e in events if e.request_id == rid] == [7] * 4
    assert sorted(s.cache.free_pages) == [0, 1, 2] and not s.cache.tables


####### 静态批次、在途取消、EOS 和单请求容量错误
def test_static_cancel_eos_and_capacity():
    s = scheduler(batching="static", num_pages=2, snapshot_slots=0, chunk_size=1)
    s.add_request(Request("a", [1, 2], 3))
    first = s.schedule()
    s.add_request(Request("b", [1], 3))
    s.prepare_next(first)
    finish_round(s, first)
    plan = s.schedule()
    assert [p.request_id for p in plan] == ["a"]
    event, = s.update_from_output(plan, {"a": 42}, cancelled=["a"])
    assert event.finish_reason == "cancelled" and event.token_id is None
    event, = finish_round(s, s.schedule(), token=99)
    assert event.finish_reason == "stop" and event.token_id == 99
    s.add_request(Request("too-long", [1] * 5, 1))
    event, = finish_round(s, s.schedule())
    assert event.finish_reason == "error" and not s.running
