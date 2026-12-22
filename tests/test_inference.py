import json
from dataclasses import replace

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from tiny_vllm.engine import Engine, EngineConfig
from tiny_vllm.server import create_app


####### 缩小同一文本架构，用独立的 Transformers 前向计算参考 token
@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("qwen")
    torch.manual_seed(18)
    config = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
        layer_types=["linear_attention", "full_attention"], linear_key_head_dim=16,
        linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        rope_parameters=dict(rope_type="default", rope_theta=10000, partial_rotary_factor=0.5,
                             mrope_section=[1, 1, 2]), bos_token_id=1, eos_token_id=2)
    model = Qwen3_5ForCausalLM(config).eval().bfloat16()
    weights = {name.replace("model.", "model.language_model."): value
               for name, value in model.state_dict().items()}
    save_file(weights, directory / "model.safetensors")
    index = {"weight_map": dict.fromkeys(weights, "model.safetensors")}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    (directory / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": config.to_dict()}))
    words = {str(i): i for i in range(config.vocab_size)}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(words, unk_token="0")))
    tokenizer.save_pretrained(directory)
    return directory, model


@torch.inference_mode()
def reference(model, prompt, count):
    ids = list(prompt)
    for _ in range(count):
        logits = model(torch.tensor([ids]), use_cache=False).logits
        ids.append(logits[0, -1].argmax().item())
    return ids[len(prompt):]


def drain(engine, requests):
    tokens = {r.request_id: [] for r in requests}
    while any(r.finish_reason is None for r in requests):
        for event in engine.step():
            assert event.error is None
            if event.token_id is not None:
                tokens[event.request_id].append(event.token_id)
    return [tokens[r.request_id] for r in requests]


####### 混合注意力、共享前缀、抢占恢复、图重放和流式输出走同一个 Engine
@pytest.mark.parametrize("tp_size", [1, 2])
def test_generation_and_stream(checkpoint, tp_size):
    if torch.cuda.device_count() < tp_size:
        pytest.skip("可见 GPU 不足")
    if tp_size == 2 and not torch.cuda.can_device_access_peer(0, 1):
        pytest.skip("需要两张可 P2P 的 GPU")
    directory, model = checkpoint
    config = EngineConfig(str(directory), tp_size=tp_size, page_size=2, num_pages=5,
                          snapshot_slots=3, snapshot_interval=2, max_requests=2,
                          chunk_size=3, cuda_graph=True, async_scheduling=True)
    a, b = [4, 5, 6, 7, 8], [4, 5, 9, 10, 11]
    expected = [reference(model, p, 4) for p in (a, b)]
    baseline = Engine(replace(config, num_pages=12, snapshot_slots=0, cuda_graph=False, async_scheduling=False))
    try:
        requests = [baseline.add_request(p, 4, ignore_eos=True) for p in (a, b)]
        assert drain(baseline, requests) == expected
    finally:
        baseline.shutdown()
    engine = Engine(config)
    try:
        drain(engine, [engine.add_request(a, 1)])
        requests = [engine.add_request(p, 4, ignore_eos=True) for p in (a, b)]
        assert drain(engine, requests) == expected
        assert engine.scheduler.stats["reused_tokens"] >= 2
        assert engine.scheduler.stats["preemptions"] >= 1
        assert engine.scheduler.stats["recomputed_tokens"] >= 1
        with TestClient(create_app(engine)) as client:
            models = client.get("/models").json()
            assert models["data"][0]["id"] == config.model
            body = dict(prompt=b, max_tokens=4, ignore_eos=True, stream=True,
                        stream_options={"include_usage": True})
            response = client.post("/completions", json=body)
            lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
            assert lines[-1] == "[DONE]"
            chunks = [json.loads(line) for line in lines[:-1]]
            assert chunks[-1]["usage"]["completion_tokens"] == 4
            choices = [chunk["choices"][0] for chunk in chunks[:-1]]
            assert len(choices) == 4 and choices[-1]["finish_reason"] == "length"
            assert "".join(c["text"] for c in choices) == engine.decode(expected[1])
            stats = client.get("/stats").json()
            assert len(stats["peak_memory_gib"]) == tp_size and min(stats["peak_memory_gib"]) > 0
    finally:
        engine.shutdown()
