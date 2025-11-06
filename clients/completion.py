import os
import ujson as json
import asyncio
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
import logger

from .base import BaseClient, _RETRYABLE_STATUSES


class CompletionClient(BaseClient):
    """
    OpenAI-compatible Chat Completions API client.
    Provides non-streaming and streaming methods for completions and chat completions.
    """

    # --- Public APIs -------------------------------------------------------------------------
    async def completion(self, *, model: str, prompt: str, **params: Any) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": model, "prompt": prompt}
        body.update(params)
        resp = await self._request("POST", "/completions", json_body=body)
        return resp.json()

    async def completion_stream(
        self, *, model: str, prompt: str, **params: Any
    ) -> AsyncIterator[Dict[str, Any]]:
        body: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": True}
        body.update(params)
        async with self._client.stream(
            "POST",
            "/completions",
            json=body,
            headers={"Accept": "text/event-stream"},
        ) as resp:
            if resp.status_code in _RETRYABLE_STATUSES:
                # Simple single retry for stream (avoid long recursive loops during streams)
                await resp.aclose()
                # Fall back to non-stream retry logic by reopening stream once after short delay
                await asyncio.sleep(self._retry_delay_ms(resp, 0) / 1000.0)
                async with self._client.stream(
                    "POST",
                    "/completions",
                    json=body,
                    headers={"Accept": "text/event-stream"},
                ) as resp2:
                    resp2.raise_for_status()
                    async for chunk in _iter_sse(resp2):
                        yield chunk
                return
            resp.raise_for_status()
            async for chunk in _iter_sse(resp):
                yield chunk

    async def chat_completion(self, *, model: str, messages: List[Dict[str, Any]], **params: Any) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": model, "messages": messages}
        body.update(params)
        resp = await self._request("POST", "/chat/completions", json_body=body)
        return resp.json()

    async def chat_completion_stream(
        self, *, model: str, messages: List[Dict[str, Any]], **params: Any
    ) -> AsyncIterator[Dict[str, Any]]:
        body: Dict[str, Any] = {"model": model, "messages": messages, "stream": True}
        body.update(params)
        async with self._client.stream(
            "POST",
            "/chat/completions",
            json=body,
            headers={"Accept": "text/event-stream"},
        ) as resp:
            if resp.status_code in _RETRYABLE_STATUSES:
                await resp.aclose()
                await asyncio.sleep(self._retry_delay_ms(resp, 0) / 1000.0)
                async with self._client.stream(
                    "POST",
                    "/chat/completions",
                    json=body,
                    headers={"Accept": "text/event-stream"},
                ) as resp2:
                    resp2.raise_for_status()
                    async for chunk in _iter_sse(resp2):
                        yield chunk
                return
            resp.raise_for_status()
            async for chunk in _iter_sse(resp):
                yield chunk

    # Convenience endpoints -------------------------------------------------
    async def get_models(self) -> Dict[str, Any]:
        resp = await self._client.get("/models")
        resp.raise_for_status()
        return resp.json()

    async def get_models_user(self) -> Dict[str, Any]:
        resp = await self._client.get("/models/user")
        resp.raise_for_status()
        return resp.json()

    async def get_providers(self) -> Dict[str, Any]:
        resp = await self._client.get("/providers")
        resp.raise_for_status()
        return resp.json()

    async def get_generation(self, *, id: str) -> Dict[str, Any]:
        resp = await self._client.get("/generation", params={"id": id})
        resp.raise_for_status()
        return resp.json()


async def _iter_sse(resp: httpx.Response) -> AsyncIterator[Dict[str, Any]]:
    async for line in resp.aiter_lines():
        if not line or line.startswith(":") or not line.startswith("data:"): continue
        data = line[5:].strip()
        if not data: continue
        if data == "[DONE]": break
        try: yield json.loads(data)
        except Exception: continue


# Module-level lifecycle helpers --------------------------------------------------------------
_client_singleton: Optional[CompletionClient] = None


async def init_completion() -> None:
    global _client_singleton
    if _client_singleton is not None:
        return
    api_key = os.getenv("OPENROUTER_API_KEY", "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") or os.getenv("OPENROUTER_KEY", "")
    if not api_key:
        logger.error("OPENROUTER_API_KEY missing; set env var to enable OpenRouter client")
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    _client_singleton = CompletionClient(api_key=api_key)
    # logger.info("OpenRouter client initialized")


async def close_completion() -> None:
    global _client_singleton
    if _client_singleton is None:
        return
    try:
        await _client_singleton.close()
    finally:
        _client_singleton = None
        # logger.info("OpenRouter client closed")


def get_completion() -> CompletionClient:
    if _client_singleton is None:
        raise RuntimeError("Completion client not initialized. Call init_completion() at startup.")
    return _client_singleton

async def main():
    await init_completion()
    client = get_completion()
    async for chunk in client.chat_completion_stream(
        model="nvidia/nemotron-nano-9b-v2",
        messages=[{"role": "user", "content": "Hi, how are you?"}],
        reasoning={
            "effort": "high",
            # "max_tokens": 2000,
            "exclude": False,
            "enabled": True,
        },
    ):
        # logger.info("chunk", chunk=chunk)
        continue
if __name__ == "__main__":
    logger.info("Starting Completion client")
    asyncio.run(main())

# {"id":"gen-1758730921-sNmAFRs746A4LaUpL9Bm","provider":"OpenAI","model":"openai/gpt-5","object":"chat.completion.chunk","created":1758730921,"choices":[{"index":0,"delta":{"role":"assistant","content":"","reasoning":" my","reasoning_details":[{"type":"reasoning.summary","summary":" my","format":"openai-responses-v1","index":0}]},"finish_reason":null,"native_finish_reason":null,"logprobs":null}]}'
# {"id":"gen-1758731066-rSG1aevJ5JIMx5NjALto","provider":"DeepInfra","model":"nvidia/nemotron-nano-9b-v2","object":"chat.completion.chunk","created":1758731066,"choices":[{"index":0,"delta":{"role":"assistant","content":"","reasoning":" user","reasoning_details":[{"type":"reasoning.text","text":" user","format":"unknown","index":0}]},"finish_reason":null,"native_finish_reason":null,"logprobs":null}]}'