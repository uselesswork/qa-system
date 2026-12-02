import time
import asyncio
from openai import APIError, APITimeoutError
from openai import AsyncOpenAI
from .base import BaseLLM
from .answer import LLMAnswer
from src.observability.tracing import wrap_openai
from src.observability.business_usage import observe, enabled, new_call, safe_model, tokens, submit


class OpenAIChatLLM(BaseLLM):

    def __init__(
            self,
            model: str = "gpt-6-luna",
            temperature: float | None = None,
            client: AsyncOpenAI | None = None,
    ):
        self.client = client if client is not None else wrap_openai(AsyncOpenAI())
        self.model = model
        self.temperature = temperature

    def _request_options(self, prompt: str) -> dict:
        options = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        # 有些模型仅接受服务端默认温度；None 表示不发送该参数。
        if self.temperature is not None:
            options["temperature"] = self.temperature
        return options

    async def generate(self, prompt: str) -> LLMAnswer:
        start_time = time.time()

        response = await observe(lambda: self.client.chat.completions.create(
            **self._request_options(prompt)
        ))

        elapsed = time.time() - start_time

        message = response.choices[0].message.content

        metadata = {
                "model": getattr(response, "model", None) or self.model,
                "elapsed_time": round(elapsed, 3),
        }
        usage = getattr(response, "usage", None)
        if usage is not None:
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = getattr(usage, key, None)
                if value is not None:
                    metadata[key] = value
        if self.temperature is not None:
            metadata["temperature"] = self.temperature

        return LLMAnswer(content=message, metadata=metadata)

    # --------------------- 新增 ---------------------
    async def stream_generate(self, prompt: str):
        """
        async generator: 边生成边 yield chunk
        """
        event = new_call('stream_answer') if enabled() else None
        started = time.perf_counter()
        stream = None
        completed = False
        try:
            stream = await self.client.chat.completions.create(
                **self._request_options(prompt), stream=True
            )
            async for chunk in stream:
                if event:
                    event['modelId'] = safe_model(getattr(chunk, 'model', None)) or event['modelId']
                    usage = getattr(chunk, 'usage', None)
                    if usage is not None:
                        event['inputTokens'] = tokens(getattr(usage, 'prompt_tokens', None))
                        event['outputTokens'] = tokens(getattr(usage, 'completion_tokens', None))
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            completed = True
        except BaseException as exc:
            if event and not isinstance(exc, (asyncio.CancelledError, GeneratorExit)):
                event['errorType'] = 'timeout' if isinstance(exc, (APITimeoutError, TimeoutError)) else ('provider_error' if isinstance(exc, APIError) else 'unexpected_error')
            else:
                event = None
            raise
        finally:
            if event:
                if completed:
                    event['status'], event['errorType'] = 'success', None
                event['latencyMs'] = min(1000000000, max(0, round((time.perf_counter() - started) * 1000)))
                submit(event)
