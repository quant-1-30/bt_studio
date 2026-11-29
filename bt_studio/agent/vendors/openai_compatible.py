#!/usr/bin/env python3

from __future__ import annotations

import os
import time

from typing import Optional
from openai import OpenAI
from .base import BaseLLMProvider


class OpenAICompatibleProvider(BaseLLMProvider):
    """OpenAI  Provider (zhipu glm-5.3 / kimi / deepseek)
    """

    MAX_RETRIES = 3
    DEFAULT_TIMEOUT_S = 300.0  
    DEFAULT_MAX_TOKENS = 8192  # reasoning 

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "default",
        timeout_s: Optional[float] = None,
    ):
        self.client = OpenAI(
            api_key=api_key or os.environ.get("LLM_API_KEY"),
            base_url=base_url or os.environ.get("LLM_BASE_URL"),
            timeout=timeout_s if timeout_s is not None else float(
                os.environ.get("LLM_TIMEOUT_S", self.DEFAULT_TIMEOUT_S)),
            max_retries=0, 
        )
        self.model = model

    @staticmethod
    def _status_code(err: Exception) -> Optional[int]:
        code = getattr(err, "status_code", None)
        if code is None:
            resp = getattr(err, "response", None)
            code = getattr(resp, "status_code", None)
        return code

    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        kwargs: dict = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        
        kwargs["max_tokens"] = int(os.environ.get("LLM_MAX_TOKENS", str(self.DEFAULT_MAX_TOKENS)))

        self.last_usage = None  
        last_err: Exception | None = None
        retriable_http = {408, 409, 425, 429, 500, 502, 503, 504}
        param_http = {400, 404, 415, 422}

        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    **kwargs,
                )
                u = getattr(response, "usage", None)
                self.last_usage = (
                    {"prompt_tokens": u.prompt_tokens,
                     "completion_tokens": u.completion_tokens,
                     "total_tokens": u.total_tokens}
                    if u else None
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                last_err = e
                status = self._status_code(e)

                if status in (401, 403):
                    raise

                if status in param_http:
                    if "response_format" in kwargs:
                        kwargs.pop("response_format", None)
                        continue
                    if temperature is not None:
                        temperature = None  # type: ignore[assignment]
                        continue
                    raise

                # 4xx 
                if status is not None and 400 <= status < 500 and status not in retriable_http:
                    raise

                # (status=None) 408/409/425/429/5xx
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
        raise last_err  # type: ignore[misc]
