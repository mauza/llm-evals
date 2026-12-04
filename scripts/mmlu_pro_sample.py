"""Seeded MMLU-Pro sample against an OpenAI-compatible endpoint.

  uv run --with pyarrow python scripts/mmlu_pro_sample.py --parquet test.parquet \
      --base-url http://host:8000/v1 --model NAME --extra '{...}' --out results.jsonl

Same seed => same questions for every model, so results can be paired.
"""

import argparse
import json
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from openai import OpenAI

ANS = re.compile(r"answer is[\s*:]*\(?([A-J])\)?", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--per-category", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = pq.read_table(a.parquet).to_pylist()
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    rng = random.Random(a.seed)
    items = [q for c in sorted(by_cat) for q in rng.sample(by_cat[c], a.per_category)]

    client = OpenAI(base_url=a.base_url, api_key="none", timeout=1800)
    extra = json.loads(a.extra)

    def ask(q):
        letters = "ABCDEFGHIJ"
        opts = "\n".join(f"({letters[i]}) {o}" for i, o in enumerate(q["options"]))
        prompt = (
            "Answer the following multiple choice question. Think step by step, "
            'then finish with "The answer is (X)" where X is the letter.\n\n'
            f"Question: {q['question']}\n\nOptions:\n{opts}"
        )
        t0 = time.perf_counter()
        try:
            r = client.chat.completions.create(
                model=a.model, messages=[{"role": "user", "content": prompt}],
                max_tokens=a.max_tokens, temperature=a.temperature, extra_body=extra)
            content = r.choices[0].message.content or ""
            m = ANS.findall(content)
            pred = m[-1].upper() if m else None
            return {"id": q["question_id"], "category": q["category"], "gold": q["answer"],
                    "pred": pred, "correct": pred == q["answer"],
                    "finish": r.choices[0].finish_reason,
                    "completion_tokens": r.usage.completion_tokens,
                    "seconds": time.perf_counter() - t0, "tail": content[-300:]}
        except Exception as e:
            return {"id": q["question_id"], "category": q["category"], "gold": q["answer"],
                    "pred": None, "correct": False, "error": repr(e)[:300]}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(ask, items))
    wall = time.perf_counter() - t0

    n = len(res)
    correct = sum(r["correct"] for r in res)
    errors = sum("error" in r for r in res)
    no_ans = sum(r["pred"] is None and "error" not in r for r in res)
    truncated = sum(r.get("finish") == "length" for r in res)
    toks = sum(r.get("completion_tokens", 0) for r in res)
    print(f"model={a.model} extra={a.extra}")
    print(f"accuracy {correct}/{n} = {correct / n:.1%}  errors={errors} no_answer={no_ans} "
          f"truncated={truncated}  completion_tokens={toks} wall={wall:.0f}s")
    cats = defaultdict(lambda: [0, 0])
    for r in res:
        cats[r["category"]][0] += r["correct"]
        cats[r["category"]][1] += 1
    print("  " + "  ".join(f"{c}:{k}/{t}" for c, (k, t) in sorted(cats.items())))
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
