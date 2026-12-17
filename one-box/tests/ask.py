#!/usr/bin/env python3
"""ask.py [--max N] [--effort none|low|high] [--out FILE] : fixed questions, greedy, one at a time; prints text, speed."""
import argparse, json, os, time, urllib.request
Q = [("arith", "19+23=? Reply with digits only.", "42"), ("capital", "What is the capital of Australia? One word.", "Canberra"),
     ("bigmul", "What is 347 * 29? Reply with digits only.", "10063"),
     ("count", "Count from 1 to 40. Output only the numbers, separated by spaces.", " ".join(map(str, range(1, 41)))),
     ("prose", "Explain in about 120 words why the sky is blue and why sunsets are red.", None),
     ("code", "Write a Python function merge_intervals(intervals) that merges overlapping intervals. Only the code, no explanation.", None),
     ("german", "Übersetze ins Deutsche: 'The library closes at six, so please return the books before then.' Only the translation.", None)]
ap = argparse.ArgumentParser(); ap.add_argument("--max", type=int, default=300); ap.add_argument("--effort", default="none")
ap.add_argument("--out"); ap.add_argument("--url", default="http://127.0.0.1:" + os.environ.get("PORT", "8888")); ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214"); a = ap.parse_args()
res = []
for name, q, want in Q:
    body = {"model": a.model, "messages": [{"role": "user", "content": q}], "temperature": 0, **({} if a.effort == "unset" else {"reasoning_effort": a.effort}),
            "max_tokens": a.max, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time(); first = last = None; text = ""; n = 0; fin = None
    r = urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)
    for raw in r:
        if not raw.startswith(b"data:") or b"[DONE]" in raw: continue
        d = json.loads(raw[5:]); c = (d.get("choices") or [{}])[0]; dl = c.get("delta") or {}
        s = (dl.get("reasoning_content") or "") + (dl.get("content") or "")
        if s: last = time.time(); first = first or last; text += s
        fin = c.get("finish_reason") or fin
        if d.get("usage"): n = d["usage"]["completion_tokens"]
    tps = (n - 1) / (last - first) if n > 1 and last > first else 0
    ok = "" if want is None else ("PASS" if text.strip() == want else "FAIL")
    res.append({"name": name, "text": text, "tokens": n, "ttft": first - t0, "tps": tps, "ok": ok, "finish": fin})
    print(f"=== {name} {ok} | {n} tokens, first after {first - t0:.2f}s, {tps:.1f} tok/s, {fin}\n{text}\n", flush=True)
if a.out: json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
