"""Replay Hindsight retain_extract_facts traces against a model.

  uv run --with jsonschema python scripts/hindsight_replay.py --traces t.jsonl \
      --schema fact_schema.json --base-url URL --model NAME --out out.jsonl

Traces come from hindsight's llm_requests table (input messages + the production
output). Requests match production: strict json_schema response_format,
temperature 0.1, thinking off. Scoring is schema validity, fact counts and
entity overlap with the production output; read pairs by hand for quality.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import jsonschema
from openai import OpenAI


def entities(obj):
    out = set()
    for f in obj.get("facts", []):
        for e in f.get("entities") or []:
            name = e.get("text") if isinstance(e, dict) else e
            if name:
                out.add(str(name).strip().lower())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    schema = json.load(open(a.schema))
    traces = [json.loads(l) for l in open(a.traces)]
    client = OpenAI(base_url=a.base_url, api_key="none", timeout=900)

    def run(t):
        t0 = time.perf_counter()
        row = {"id": t["id"]}
        try:
            r = client.chat.completions.create(
                model=a.model, messages=t["input"], temperature=0.1, max_tokens=16000,
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "response", "strict": True, "schema": schema}},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            content = r.choices[0].message.content or ""
            row.update(seconds=time.perf_counter() - t0, finish=r.choices[0].finish_reason,
                       completion_tokens=r.usage.completion_tokens, output=content)
            obj = json.loads(content)
            jsonschema.validate(obj, schema)
            prod = json.loads(t["output"])
            pe, ce = entities(prod), entities(obj)
            row.update(valid=True, facts=len(obj["facts"]), prod_facts=len(prod["facts"]),
                       entity_recall=len(pe & ce) / len(pe) if pe else None)
        except Exception as e:
            row.update(valid=False, error=repr(e)[:300])
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(run, traces))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in rows if r["valid"]]
    rec = [r["entity_recall"] for r in ok if r.get("entity_recall") is not None]
    print(f"model={a.model} valid={len(ok)}/{len(rows)} "
          f"facts={sum(r['facts'] for r in ok)} (prod {sum(r['prod_facts'] for r in ok)}) "
          f"entity_recall_vs_prod={sum(rec) / len(rec):.2f} "
          f"median_s={sorted(r['seconds'] for r in ok)[len(ok) // 2]:.1f} "
          f"truncated={sum(r.get('finish') == 'length' for r in rows)}")
    for r in rows:
        if not r["valid"]:
            print("  FAIL", r["id"], r.get("error"))


if __name__ == "__main__":
    main()
