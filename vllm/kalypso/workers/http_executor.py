"""Executor that talks to one vLLM worker over HTTP.

Drop-in replacement for VLLMExecutor: same execute / complete / chatcomplete /
unpin / abort signatures, so operators call it exactly as before. One instance
is created per worker and stored in Worker.executor; admit() copies it into
ctx.state.executor.

Worker-side requirements (see the api_server.py patch):
  GET  /v1/semantic/kv_budget      used by the coordinator at startup
plus the standard /v1/completions and /v1/chat/completions.
Pinning and abort are not supported.
"""

import asyncio
import json
import os
import time

from vllm.kalypso.execution.determinism import Determinism, apply_determinism
from vllm.kalypso.execution.executor import LLMExecutor, CompletionResult
from vllm.kalypso.instrumentation import RequestRecorder, current_request_meta


class WorkerRequestError(RuntimeError):
    """A worker returned an error, timed out, or could not be reached."""


class HttpVLLMExecutor(LLMExecutor):
    MAX_TOKENS_CAP = 16384

    def __init__(
        self,
        base_url: str,
        model: str,
        name: str = "w0",
        recorder: RequestRecorder | None = None,
        session=None,
        timeout_s: float = 600,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = name
        self.recorder = recorder
        self.timeout_s = timeout_s
        self._session = session  # injectable for tests
        self._owns_session = session is None

    # -- plumbing ----------------------------------------------------------
    async def _get_session(self):
        if self._session is None:
            import aiohttp

            # Bound call duration; KV admission already bounds concurrency.
            # Drop idle connections before vLLM's 5s keep-alive closes them.
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout_s),
                connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=4),
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and self._owns_session:
            await self._session.close()
            self._session = None

    async def _post(self, path: str, payload: dict, on_first_token=None) -> dict:
        import aiohttp

        submit_t = time.monotonic()
        url = self.base_url + path
        try:
            session = await self._get_session()
            for attempt in range(2):
                try:
                    async with session.post(url, json=payload) as resp:
                        if resp.status >= 300:
                            body = await resp.text()
                            raise WorkerRequestError(
                                f"{self.name} {path} -> HTTP {resp.status}: {body[:300]}"
                            )
                        if on_first_token is not None:
                            return await self._read_stream(resp, on_first_token)
                        return json.loads(await resp.text())
                except aiohttp.ServerDisconnectedError:
                    if attempt == 1:
                        raise
        except WorkerRequestError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # connection refused, reset, bad JSON, ...
            elapsed = time.monotonic() - submit_t
            prompt = payload.get("prompt", payload.get("messages"))
            excerpt = (prompt if isinstance(prompt, str) else json.dumps(prompt))[:200]
            raise WorkerRequestError(
                f"{self.name} {url} failed after {elapsed:.3f}s: {exc!r}; "
                f"prompt={excerpt!r}"
            ) from exc

    async def _read_stream(self, resp, on_first_token):
        parts, request_id, finish_reason, usage = [], None, None, None
        async for line in resp.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                if request_id is None or finish_reason is None:
                    raise WorkerRequestError(f"{self.name}: incomplete streamed reply")
                text = "".join(parts)
                return {"id": request_id, "usage": usage, "choices": [{
                    "text": text, "message": {"content": text},
                    "finish_reason": finish_reason}]}
            chunk = json.loads(data)
            if "error" in chunk:
                raise WorkerRequestError(f"{self.name}: {str(chunk['error'])[:300]}")
            on_first_token()
            request_id = chunk.get("id", request_id)
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            if chunk.get("choices"):
                choice = chunk["choices"][0]
                parts.append(choice.get("text") or choice.get("delta", {}).get("content") or "")
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
        raise WorkerRequestError(f"{self.name}: stream ended before [DONE]")

    # -- payloads (default sampling settings match VLLMExecutor) ------------
    def _payload(self, key: str, prompt, max_tokens: int, priority: int):
        payload = {
            "model": self.model,
            key: prompt,
            "max_tokens": min(max_tokens, self.MAX_TOKENS_CAP),
            "temperature": 0.0,
            "seed": 42,
            "top_p": 1.0,
            "frequency_penalty": float(
                os.environ.get("KALYPSO_FREQUENCY_PENALTY", "0.5")
            ),
            "repetition_penalty": float(
                os.environ.get("KALYPSO_REPETITION_PENALTY", "1.3")
            ),
            "priority": priority,
            "stream": False,
        }
        if key == "messages":
            # Qwen3 answers without a <think> block; templates without the flag ignore it.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    # -- the one call path, with instrumentation -----------------------------
    async def _call(
        self, kind: str, raw_request, prompt, max_tokens: int, pin: bool, priority: int
    ) -> CompletionResult:
        if pin:
            raise NotImplementedError("HTTP worker pinning is not supported")
        path, key = (
            ("/v1/chat/completions", "messages")
            if kind == "chat"
            else ("/v1/completions", "prompt")
        )
        payload = self._payload(key, prompt, max_tokens, priority)
        rec = self.recorder
        clock = rec.now if rec is not None else time.monotonic
        submit_t = clock()
        first_token_t = None
        hook = current_request_meta().get("on_first_token")

        def on_first_token():
            nonlocal first_token_t
            if first_token_t is None:
                first_token_t = clock()
                hook()

        if hook is not None:
            payload.update(stream=True, stream_options={"include_usage": True})
        status, error, data, finish_reason = "ok", None, None, None
        try:
            data = await self._post(path, payload, on_first_token if hook is not None else None)
            choice = data["choices"][0]
            request_id = data["id"]
            text = choice["message"]["content"] if kind == "chat" else choice["text"]
            finish_reason = choice.get("finish_reason", "")
            return CompletionResult(
                text=text, request_id=request_id, finish_reason=finish_reason
            )
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception as exc:
            status, error = "error", repr(exc)
            raise
        finally:
            if rec is not None:
                usage = (data or {}).get("usage") or {}
                meta = current_request_meta()
                rec.record_request(
                    request_id=(data or {}).get("id"),
                    worker=self.name,
                    operator=meta.get("operator"),
                    stage=meta.get("stage"),
                    position=meta.get("position"),
                    row_idx=meta.get("row_idx"),
                    est_cost=meta.get("est_cost"),  # reserved KV bytes; None unless routed by CallRouter
                    predicted_cached_tokens=meta.get("predicted_cached_tokens"),  # lmetric only
                    lmetric_scores=meta.get("lmetric_scores"),
                    kind=kind,
                    pin=pin,
                    priority=priority,
                    submit_t=submit_t,
                    start_t=None,  # see instrumentation.py docstring
                    first_token_t=first_token_t,
                    finish_t=clock(),
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    finish_reason=finish_reason,
                    status=status,
                    error=error,
                )

    # -- LLMExecutor interface ------------------------------------------------
    async def execute(
        self,
        raw_request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
        determinism: Determinism | None = None,
    ) -> CompletionResult:
        kind = "completion" if type(prompt) is str else "chat"
        result = await self._call(kind, raw_request, prompt, max_tokens, pin, priority)
        return apply_determinism(prompt, result, determinism)

    async def complete(
        self, *, raw_request, prompt, max_tokens: int, pin: bool = False, priority: int = 0
    ) -> CompletionResult:
        return await self._call("completion", raw_request, prompt, max_tokens, pin, priority)

    async def chatcomplete(
        self, raw_request, prompt, max_tokens: int, pin: bool = False, priority: int = 0
    ) -> CompletionResult:
        return await self._call("chat", raw_request, prompt, max_tokens, pin, priority)

    async def unpin(self, raw_request, request_id: str) -> None:
        raise NotImplementedError("HTTP worker pinning is not supported")

    async def abort(self, raw_request, request_id: str) -> None:
        raise NotImplementedError("HTTP worker abort is not supported")
