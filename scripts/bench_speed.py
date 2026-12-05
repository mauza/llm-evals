"""Throughput/latency benchmark for an OpenAI-compatible chat endpoint.

  uv run python scripts/bench_speed.py --base-url http://host:8000/v1 --model NAME \
      [--extra '{"chat_template_kwargs":{"enable_thinking":false}}'] --out results.jsonl

Fixed-length outputs (ignore_eos) so both sides generate the same token count.
Prompts start with a random nonce so the prefix cache never serves them.
Reports median and range; any error or short output is counted and printed.
"""

import argparse
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

FILLER = (
    "The committee reviewed the quarterly logistics report, noting that freight "
    "volumes rose in the northern region while warehouse turnover slowed. "
)


def one(client, model, prompt, max_tokens, extra):
    t0 = time.perf_counter()
    first = last = None
    usage = None
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.7,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"ignore_eos": True, **extra},
    )
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices:
            d = chunk.choices[0].delta
            if (d.content or getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)):
                first = first or time.perf_counter()
                last = time.perf_counter()
    end = time.perf_counter()
    return {
        "ttft": (first or end) - t0,
        "decode_s": (last - first) if first and last else 0.0,
        "wall": end - t0,
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "completion_tokens": usage.completion_tokens if usage else 0,
    }


def prompt(n_words):
    nonce = random.getrandbits(64)
    body = (FILLER * (n_words // len(FILLER.split()) + 1)) if n_words else ""
    return f"[{nonce:x}] {body}\nWrite a long, detailed story about a lighthouse keeper."


def summarize(name, vals, unit):
    if not vals:
        return f"{name}: no successful runs"
    return f"{name}: median {statistics.median(vals):.1f} {unit}, range {min(vals):.1f}-{max(vals):.1f} (n={len(vals)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()
    extra = json.loads(a.extra)
    client = OpenAI(base_url=a.base_url, api_key="none", timeout=600)
    errors = []
    rows = []

    def call(p, mt):
        try:
            r = one(client, a.model, p, mt, extra)
            if r["completion_tokens"] != mt:
                errors.append(f"short output {r['completion_tokens']}/{mt}")
            return r
        except Exception as e:  # count, don't hide
            errors.append(repr(e)[:200])
            return None

    call(prompt(0), 32)  # warmup, not reported
    out = {"decode_c1": [], "agg_c8": [], "prefill_16k": [], "decode_at_16k": []}
    for _ in range(a.runs):
        r = call(prompt(0), 512)
        if r:
            out["decode_c1"].append((r["completion_tokens"] - 1) / r["decode_s"])
            rows.append({"kind": "decode_c1", **r})
        t0 = time.perf_counter()
        with ThreadPoolExecutor(8) as ex:
            rs = [x for x in ex.map(lambda _: call(prompt(0), 512), range(8)) if x]
        if len(rs) == 8:
            out["agg_c8"].append(sum(x["completion_tokens"] for x in rs) / (time.perf_counter() - t0))
        rows += [{"kind": "c8", **x} for x in rs]
        r = call(prompt(12000), 256)
        if r:
            out["prefill_16k"].append(r["prompt_tokens"] / r["ttft"])
            out["decode_at_16k"].append((r["completion_tokens"] - 1) / r["decode_s"])
            rows.append({"kind": "long", **r})

    print(f"model={a.model} base_url={a.base_url}")
    print(summarize("decode, 1 stream      ", out["decode_c1"], "tok/s"))
    print(summarize("aggregate, 8 streams  ", out["agg_c8"], "tok/s"))
    print(summarize("prefill (~16k prompt) ", out["prefill_16k"], "tok/s"))
    print(summarize("decode after 16k ctx  ", out["decode_at_16k"], "tok/s"))
    long_pt = [r["prompt_tokens"] for r in rows if r["kind"] == "long"]
    print(f"long prompt tokens: {long_pt[:1]}  errors: {len(errors)} {errors[:3]}")
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps({"model": a.model, "summary": out, "errors": errors, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
