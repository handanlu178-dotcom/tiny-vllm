import asyncio
import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from .request import Output


def create_app(engine):
    queues = {}
    wake = asyncio.Event()
    failure = None

    ####### 一个调度循环服务所有 HTTP 请求，每个请求有自己的输出队列
    async def drive_engine():
        nonlocal failure
        while True:
            await wake.wait()
            while queues:
                try:
                    events = await asyncio.to_thread(engine.step)
                except Exception as exc:
                    failure = str(exc)
                    events = [Output(rid, finish_reason="error", error=failure) for rid in queues]
                for event in events:
                    queue = queues[event.request_id]
                    queue.put_nowait(event)
                    if event.finish_reason:
                        del queues[event.request_id]
            wake.clear()

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(drive_engine())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    app = FastAPI(lifespan=lifespan)

    @app.get("/models")
    async def models():
        return {"object": "list", "data": [{"id": engine.config.model, "object": "model"}]}

    @app.get("/health")
    async def health():
        if failure:
            raise HTTPException(503, failure)
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        with engine.lock:
            return dict(engine.scheduler.stats, peak_memory_gib=[n / 2**30 for n in engine.executor.peak_bytes])

    ####### 文本生成，返回整段文本或按 token 发送 SSE
    @app.post("/completions")
    async def completions(body: dict, http: Request):
        if failure:
            raise HTTPException(503, failure)
        try:
            req = engine.add_request(body.get("prompt"), body.get("max_tokens", 32),
                                     body.get("ignore_eos", False))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        queue = queues[req.request_id] = asyncio.Queue()
        wake.set()
        base = dict(id=req.request_id, object="text_completion", model=engine.config.model,
                    created=int(time.time()))

        def usage(count):
            prompt = len(req.prompt_ids)
            return dict(prompt_tokens=prompt, completion_tokens=count, total_tokens=prompt + count)

        def choice(text, reason):
            return dict(index=0, text=text, finish_reason=reason)

        def sse(data):
            return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

        async def stream():
            tokens = []
            sent = 0
            try:
                while True:
                    event = await queue.get()
                    if event.error:
                        yield sse({"error": {"message": event.error}})
                        break
                    if event.token_id is not None:
                        tokens.append(event.token_id)
                    text = engine.decode(tokens)
                    if not event.finish_reason:
                        text = text.rstrip("\ufffd")  # 一个中文字可能跨几个 token
                    yield sse(dict(base, choices=[choice(text[sent:], event.finish_reason)]))
                    sent = len(text)
                    if event.finish_reason:
                        if (body.get("stream_options") or {}).get("include_usage"):
                            yield sse(dict(base, choices=[], usage=usage(len(tokens))))
                        break
                yield "data: [DONE]\n\n"
            finally:
                engine.cancel(req.request_id)

        if body.get("stream"):
            return StreamingResponse(stream(), media_type="text/event-stream")
        try:
            while True:
                if await http.is_disconnected():
                    raise HTTPException(499, "客户端已断开")
                event = await queue.get()
                if event.error:
                    raise HTTPException(400, event.error)
                if event.finish_reason:
                    text = engine.decode(req.output_ids)
                    return dict(base, choices=[choice(text, event.finish_reason)],
                                usage=usage(len(req.output_ids)))
        finally:
            engine.cancel(req.request_id)

    return app
