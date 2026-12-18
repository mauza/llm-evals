"""Code-generation and long-context speed for an OpenAI-compatible endpoint.

  uv run python scripts/bench_code_long.py --base-url http://host:8000/v1 --model NAME \
      [--extra '{"reasoning_effort":"off"}'] [--runs 5] [--long-words 75000] --out results.jsonl

code: greedy, natural stop, 1024-token cap (speculative decoding gains most here).
long: a filler prompt of --long-words words with a random 6-digit code at mid
depth; asks for the code. Checks the answer, so a fast wrong reply is counted
as an error. Prompts start with a random nonce so the prefix cache never serves them.
"""

import argparse
import json
import random
import statistics
import time

from openai import OpenAI

CODE_PROMPT = (
    "[{nonce:x}] Write a thread-safe LRU cache in Python with TTL expiry, type hints and "
    "docstrings, then a complete unittest suite covering eviction order, TTL, capacity 0 "
    "and concurrent access. Output only code."
)
FILLER = (
    "The committee reviewed the quarterly logistics report, noting that freight "
    "volumes rose in the northern region while warehouse turnover slowed. "
)


def stream_once(client, model, prompt, max_tokens, temperature, extra):
    t0 = time.perf_counter()
    first = last = None
    usage = None
    text = []
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra,
    )
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices:
            d = chunk.choices[0].delta
            piece = d.content or getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
            if piece:
                first = first or time.perf_counter()
                last = time.perf_counter()
                if d.content:
                    text.append(d.content)
    end = time.perf_counter()
    return {
        "ttft": (first or end) - t0,
        "decode_s": (last - first) if first and last else 0.0,
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "completion_tokens": usage.completion_tokens if usage else 0,
        "text": "".join(text),
    }


def long_prompt(words):
    code = f"{random.randint(0, 999999):06d}"
    reps = words // len(FILLER.split()) + 1
    half = FILLER * (reps // 2)
    body = f"{half}\nNote for the archive: the vault code is {code}.\n{half}"
    return code, f"[{random.getrandbits(64):x}] {body}\nWhat is the vault code? Reply with the six digits only."


def med(vals):
    return f"median {statistics.median(vals):.1f}, range {min(vals):.1f}-{max(vals):.1f} (n={len(vals)})" if vals else "no runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--long-words", type=int, default=75000)
    ap.add_argument("--long-max-tokens", type=int, default=32,
                    help="room for models that always reason before answering")
    ap.add_argument("--out")
    a = ap.parse_args()
    extra = json.loads(a.extra)
    client = OpenAI(base_url=a.base_url, api_key="none", timeout=900)
    errors, rows = [], []
    out = {"code_decode": [], "code_tokens": [], "long_prefill": [], "long_ttft": []}

    stream_once(client, a.model, "Say hi.", 8, 0, extra)  # warmup, not reported
    for _ in range(a.runs):
        try:
            r = stream_once(client, a.model, CODE_PROMPT.format(nonce=random.getrandbits(64)), 1024, 0, extra)
            if r["completion_tokens"] < 512:
                errors.append(f"code: short output {r['completion_tokens']}")
            else:
                out["code_decode"].append((r["completion_tokens"] - 1) / r["decode_s"])
                out["code_tokens"].append(r["completion_tokens"])
            rows.append({"kind": "code", **{k: v for k, v in r.items() if k != "text"}})
        except Exception as e:  # count, don't hide
            errors.append(f"code: {e!r}"[:200])
        try:
            code, p = long_prompt(a.long_words)
            r = stream_once(client, a.model, p, a.long_max_tokens, 0, extra)
            if code not in r["text"]:
                errors.append(f"long: wrong answer {r['text'][:40]!r} (want {code})")
            else:
                out["long_prefill"].append(r["prompt_tokens"] / r["ttft"])
                out["long_ttft"].append(r["ttft"])
            rows.append({"kind": "long", "want": code, **r})
        except Exception as e:
            errors.append(f"long: {e!r}"[:200])

    long_pt = [r["prompt_tokens"] for r in rows if r["kind"] == "long"]
    print(f"model={a.model} base_url={a.base_url}")
    print(f"code decode, 1 stream  tok/s: {med(out['code_decode'])}  tokens {out['code_tokens']}")
    print(f"long prefill           tok/s: {med(out['long_prefill'])}  prompt tokens {long_pt[:1]}")
    print(f"long time to answer        s: {med(out['long_ttft'])}")
    print(f"errors: {len(errors)} {errors[:3]}")
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps({"model": a.model, "summary": out, "errors": errors, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
