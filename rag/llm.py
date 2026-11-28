"""OpenRouter (OpenAI-compatible chat completions) with structured output, retries and a cost meter.

Plain httpx instead of an SDK: one endpoint, and every failure mode is visible and testable
(httpx.MockTransport in tests):
- 429 / 5xx / timeouts  -> exponential backoff (tenacity);
- context window overflow -> ContextOverflow, the caller shrinks the context and retries;
- invalid JSON / schema violation -> the validation error goes back to the model once (self-correction);
- every call adds its real cost (OpenRouter usage accounting) to a CostMeter with a hard budget.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from .config import LLM_BUDGET_USD, OPENROUTER_API_KEY, OPENROUTER_BASE_URL

T = TypeVar("T", bound=BaseModel)


class BudgetExceeded(RuntimeError):
    pass


class ContextOverflow(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


@dataclass
class CostMeter:
    budget_usd: float = LLM_BUDGET_USD
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    by_model: dict[str, float] = field(default_factory=dict)

    def check(self) -> None:
        if self.cost_usd >= self.budget_usd:
            raise BudgetExceeded(f"LLM budget {self.budget_usd:.2f} USD spent ({self.cost_usd:.4f}); "
                                 f"raise LLM_BUDGET_USD in .env to continue")

    def add(self, model: str, usage: dict) -> None:
        self.calls += 1
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.cached_tokens += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        cost = float(usage.get("cost") or 0.0)
        self.cost_usd += cost
        self.by_model[model] = self.by_model.get(model, 0.0) + cost

    def summary(self) -> str:
        per_call = self.cost_usd / self.calls if self.calls else 0.0
        return (f"{self.calls} calls, {self.prompt_tokens} prompt tok ({self.cached_tokens} cached), "
                f"{self.completion_tokens} completion tok, {self.cost_usd:.4f} USD "
                f"(~{per_call * 1000:.2f} USD per 1000 calls)")


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (408, 409, 429, 500, 502, 503, 504)
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


UNSUPPORTED = {"title", "default", "minLength", "maxLength", "minItems", "maxItems", "pattern", "format"}


def strict_schema(model: type[BaseModel]) -> dict:
    """Pydantic JSON schema -> OpenAI strict mode: every property required, no extra properties, $defs inlined."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return fix(defs[node["$ref"].split("/")[-1]])
            # strict mode rejects some validation keywords; Pydantic still enforces them after parsing
            node = {k: fix(v) for k, v in node.items() if k not in UNSUPPORTED}
            if node.get("type") == "object":
                node["required"] = list(node.get("properties", {}))
                node["additionalProperties"] = False
            return node
        if isinstance(node, list):
            return [fix(x) for x in node]
        return node

    return fix(schema)


class OpenRouterClient:
    def __init__(self, meter: CostMeter | None = None, api_key: str = OPENROUTER_API_KEY,
                 base_url: str = OPENROUTER_BASE_URL, timeout: float = 120,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        if not api_key and transport is None:
            raise LLMError("OPENROUTER_API_KEY is not set: add it to .env")
        self.meter = meter or CostMeter()
        self._headers = {"Authorization": f"Bearer {api_key}", "X-Title": "receipt-rag (course project)"}
        self._base, self._timeout, self._transport = base_url, timeout, transport

    @retry(retry=retry_if_exception(_transient), wait=wait_random_exponential(min=1, max=30),
           stop=stop_after_attempt(5), reraise=True)
    async def _post(self, payload: dict) -> dict:
        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            resp = await client.post(f"{self._base}/chat/completions", json=payload, headers=self._headers)
        if resp.status_code == 400 and any(m in resp.text.lower() for m in ("context length", "maximum context",
                                                                            "too many tokens", "context_length")):
            raise ContextOverflow(resp.text[:300])
        if resp.status_code == 402:
            raise BudgetExceeded("OpenRouter: insufficient credits (HTTP 402)")
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:                      # OpenRouter can return 200 with an upstream error object
            code = data["error"].get("code")
            if code in (429, 502, 503):
                raise httpx.HTTPStatusError(str(data["error"]), request=resp.request,
                                            response=httpx.Response(code, request=resp.request))
            raise LLMError(f"OpenRouter error: {data['error']}")
        return data

    async def structured(self, model: str, messages: list[dict], schema: type[T], *,
                         validation_context: dict | None = None, temperature: float = 0.0,
                         max_tokens: int = 1200, attempts: int = 2) -> T:
        """Chat completion constrained to `schema`. A schema / validator failure is sent back to the model
        with the error text; after `attempts` failures LLMError is raised."""
        msgs = list(messages)
        last_error = ""
        for _ in range(attempts):
            self.meter.check()
            payload = {
                "model": model, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": schema.__name__, "strict": True,
                                                    "schema": strict_schema(schema)}},
                "provider": {"require_parameters": True},    # route only to providers that honour json_schema
                "usage": {"include": True},                   # real cost of the call in the response
            }
            data = await self._post(payload)
            self.meter.add(model, data.get("usage") or {})
            content = data["choices"][0]["message"].get("content") or ""
            try:
                return schema.model_validate(json.loads(content), context=validation_context or {})
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = str(e)[:800]
                msgs = msgs + [{"role": "assistant", "content": content},
                               {"role": "user", "content": f"Відповідь не пройшла перевірку: {last_error}\n"
                                                           f"Виправ і поверни лише коректний JSON за схемою."}]
        raise LLMError(f"{model}: no valid structured answer after {attempts} attempts: {last_error}")
