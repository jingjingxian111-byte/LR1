"""OpenAI-compatible streaming measurement and exact-length prompt generation."""

from dataclasses import asdict, dataclass
from time import perf_counter

import httpx
from openai import APIError, AsyncOpenAI


def timings(start, first, last, tokens):
    return {
        "ttft_s": first - start,
        "tpot_s": (last - first) / (tokens - 1) if tokens > 1 else None,
        "e2e_s": last - start,
    }


@dataclass(frozen=True)
class Request:
    id: str
    series: str
    level: int
    prompt_tokens: int
    output_tokens: int
    cache: bool = False
    warmup: bool = False
    offset: int = 0


class PromptBuilder:
    def __init__(self, base_url, book):
        self.http = httpx.Client(base_url=base_url.removesuffix("/v1"), timeout=35, trust_env=False)
        self.book = book

    def post(self, route, body):
        response = self.http.post(route, json=body)
        response.raise_for_status()
        return response.json()

    def tokenize(self, text, special=False):
        return self.post("/tokenize", {"content": text, "parse_special": special})["tokens"]

    def build(self, request, label=None):
        passage = self.book[request.offset:request.offset + 30000]
        ids = self.tokenize(passage)
        prefix = (f"{label or request.id}\nSummarize the following text in one sentence.\n\n")
        length = request.prompt_tokens
        count = length - 32
        visited = set()
        closest = count
        for _ in range(16):
            if count in visited:
                count = next(
                    (candidate for delta in range(1, 16)
                     for candidate in (closest - delta, closest + delta)
                     if candidate not in visited),
                    count,
                )
            visited.add(count)
            excerpt = self.post("/detokenize", {"tokens": ids[:count]})["content"]
            messages = [{"role": "user", "content": prefix + excerpt}]
            rendered = self.post("/apply-template", {"messages": messages})["prompt"]
            measured = len(self.tokenize(rendered, special=True))
            if measured == length:
                return messages
            closest = count
            count += length - measured
        raise ValueError(f"cannot reach {length} prompt tokens for {request.id}")


async def timed_chat(client, model, request, messages):
    row = {**asdict(request), "target_prompt_tokens": request.prompt_tokens,
           "target_output_tokens": request.output_tokens, "chunks": [], "status": "failed",
           "messages": messages, "finish_reason": None, "cached_tokens": None}
    row["prompt_tokens"] = row["output_tokens"] = None
    text_parts = []
    usage = None
    start = perf_counter()
    row["t0_s"] = start
    try:
        stream = await client.chat.completions.create(
            model=model, messages=messages, max_tokens=request.output_tokens,
            temperature=0, top_p=1.0, seed=42, stream=True,
            stream_options={"include_usage": True},
            extra_body={"ignore_eos": True, "cache_prompt": request.cache},
        )
        async with stream:
            async for chunk in stream:
                now = perf_counter()
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.finish_reason:
                        row["finish_reason"] = choice.finish_reason
                    if choice.delta.content:
                        row["chunks"].append(now)
                        text_parts.append(choice.delta.content)
                if chunk.model_extra and chunk.model_extra.get("timings"):
                    row["server_timings"] = chunk.model_extra["timings"]
        if usage is None or not row["chunks"]:
            raise ValueError("stream ended without usage or visible text")
        row["prompt_tokens"] = usage.prompt_tokens
        row["output_tokens"] = usage.completion_tokens
        if usage.prompt_tokens_details:
            row["cached_tokens"] = usage.prompt_tokens_details.cached_tokens
        row["t1_s"], row["t_last_s"] = row["chunks"][0], row["chunks"][-1]
        row.update(timings(start, row["t1_s"], row["t_last_s"], usage.completion_tokens))
        if (usage.prompt_tokens, usage.completion_tokens) != (request.prompt_tokens, request.output_tokens):
            raise ValueError(f"usage mismatch: {usage.prompt_tokens}, {usage.completion_tokens}")
        row["status"] = "ok"
    except (APIError, httpx.HTTPError, ValueError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["text"] = "".join(text_parts)
    row["t_done_s"] = perf_counter()
    return row


def make_client(base_url, api_key="local"):
    return AsyncOpenAI(
        base_url=base_url, api_key=api_key, timeout=180, max_retries=0,
        http_client=httpx.AsyncClient(timeout=180, trust_env=False),
    )
