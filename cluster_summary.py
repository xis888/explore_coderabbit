"""Ask the on-prem LLM to label each cluster.

We feed a handful of representative chunks per cluster to the chat model
and ask for a short topic label + one-sentence summary, in strict JSON.
"""

from __future__ import annotations

import json
import re
from typing import Sequence

from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret


CLUSTER_PROMPT = """You are inspecting a cluster of related chunks from a knowledge base used by a RAG chatbot.

Below are {n} representative chunks drawn from a single cluster. Read them and produce:
- "label": a 3-6 word noun phrase that names the cluster's topic
- "summary": one short sentence (max ~30 words) describing what these chunks have in common

Chunks:
{chunks}

Respond with ONLY a JSON object on a single line: {{"label": "...", "summary": "..."}}"""


def _build_generator(
    model: str,
    api_key: str,
    base_url: str,
    verify_ssl: bool,
) -> OpenAIChatGenerator:
    return OpenAIChatGenerator(
        api_key=Secret.from_token(api_key),
        api_base_url=base_url,
        model=model,
        http_client_kwargs={"verify": verify_ssl},
        generation_kwargs={"temperature": 0.0, "max_tokens": 300},
    )


def _pick_text(row: dict, text_field: str | None) -> str:
    if text_field and text_field in row:
        v = row.get(text_field)
        if v:
            return str(v)
    # Fallback: longest string-valued field on this row.
    best = ""
    for v in row.values():
        if isinstance(v, str) and len(v) > len(best):
            best = v
    return best


def _format_chunks(
    samples: Sequence[dict], text_field: str | None, max_chars: int
) -> str:
    parts: list[str] = []
    for i, row in enumerate(samples, start=1):
        text = _pick_text(row, text_field).strip().replace("\n", " ")
        if len(text) > max_chars:
            text = text[: max_chars - 1] + "…"
        parts.append(f"[{i}] {text}")
    return "\n".join(parts)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)


def _reply_text(reply) -> str:
    for attr in ("text", "content"):
        v = getattr(reply, attr, None)
        if isinstance(v, str) and v:
            return v
    return str(reply)


def summarize_clusters(
    representatives: dict[int, list[dict]],
    *,
    text_field: str | None,
    model: str,
    api_key: str,
    base_url: str,
    verify_ssl: bool = False,
    max_chars_per_chunk: int = 500,
) -> dict[int, dict[str, str]]:
    """Return ``{cluster_id: {"label": ..., "summary": ...}}``.

    Network failures are caught per cluster so a partial outage doesn't kill
    the whole run; the affected cluster gets a placeholder label.
    """
    gen = _build_generator(model, api_key, base_url, verify_ssl)
    out: dict[int, dict[str, str]] = {}
    for cluster_id, samples in sorted(representatives.items()):
        chunks = _format_chunks(samples, text_field, max_chars_per_chunk)
        prompt = CLUSTER_PROMPT.format(n=len(samples), chunks=chunks)
        try:
            reply = gen.run(messages=[ChatMessage.from_user(prompt)])
            data = _parse_json(_reply_text(reply["replies"][0]))
            out[cluster_id] = {
                "label": str(data.get("label", f"cluster {cluster_id}"))[:80],
                "summary": str(data.get("summary", ""))[:400],
            }
        except Exception as e:
            out[cluster_id] = {
                "label": f"cluster {cluster_id}",
                "summary": f"summarization failed: {type(e).__name__}: {e}"[:400],
            }
        print(
            f"  cluster {cluster_id:>3}: {out[cluster_id]['label']}"
            f"  ({len(samples)} samples)"
        )
    return out
