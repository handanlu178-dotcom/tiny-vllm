import argparse
import json

from .engine import Engine, EngineConfig


####### 解析 generate 和 serve 共用的引擎参数
def parse_args():
    parser = argparse.ArgumentParser(prog="python -m tiny_vllm")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="本地权重目录")
    common.add_argument("--tp-size", type=int, choices=[1, 2], default=1)
    common.add_argument("--batching", choices=["static", "continuous"], default="continuous")
    common.add_argument("--page-size", type=int, default=16)
    common.add_argument("--num-pages", type=int, default=256)
    common.add_argument("--max-requests", type=int, default=8)
    common.add_argument("--max-batch-tokens", type=int, default=256)
    common.add_argument("--chunk-size", type=int, default=128)
    common.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=True)
    common.add_argument("--snapshot-slots", type=int, default=4)
    common.add_argument("--snapshot-interval", type=int, help="以 token 为单位，默认四页")
    common.add_argument("--cuda-graph", action="store_true")
    common.add_argument("--async-scheduling", action="store_true")
    generate = commands.add_parser("generate", parents=[common])
    generate.add_argument("--prompt", action="append", default=[])
    generate.add_argument("--input", help='JSONL 文件，每行是 {"prompt": 文本或 token ID 列表}')
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--ignore-eos", action="store_true")
    serve = commands.add_parser("serve", parents=[common])
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "generate" and not (args.prompt or args.input):
        parser.error("generate 需要 --prompt 或 --input")
    return args


####### 离线推理：手动送入 Engine，收集最终文本、token IDs 和结束原因
def generate(engine, args):
    prompts = list(args.prompt)
    if args.input:
        with open(args.input, encoding="utf-8") as file:
            prompts.extend(json.loads(line)["prompt"] for line in file if line.strip())
    pending = {}
    for prompt in prompts:
        req = engine.add_request(prompt, args.max_new_tokens, args.ignore_eos)
        pending[req.request_id] = req
    failed = False
    while pending:
        for event in engine.step():
            if event.finish_reason:
                req = pending.pop(event.request_id)
                result = dict(request_id=req.request_id, text=engine.decode(req.output_ids),
                              token_ids=req.output_ids, finish_reason=event.finish_reason)
                if event.error:
                    result["error"] = event.error
                    failed = True
                print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(failed)


####### 启动 Engine；在线推理交给 HTTP 服务监听请求
def main():
    args = parse_args()
    config = EngineConfig(
        model=args.model, tp_size=args.tp_size, batching=args.batching,
        page_size=args.page_size, num_pages=args.num_pages, max_requests=args.max_requests,
        max_batch_tokens=args.max_batch_tokens, chunk_size=args.chunk_size,
        snapshot_slots=args.snapshot_slots if args.prefix_cache else 0,
        snapshot_interval=args.snapshot_interval, cuda_graph=args.cuda_graph,
        async_scheduling=args.async_scheduling)
    engine = Engine(config)
    try:
        if args.command == "generate":
            return generate(engine, args)
        import uvicorn
        from .server import create_app

        uvicorn.run(create_app(engine), host=args.host, port=args.port)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
