#!/usr/bin/env python3
"""mix_bench.py [TAG] : 12 varied prompts, greedy, up to 200 tokens each, one at a time. Appends one JSON line to
logs/mix_bench.jsonl: decode tok/s per group and overall (tokens after the first over decode time), mean TTFT, a hash of all texts (arms that only change
caching or I/O must give the same hash), and the cache counters of the run from logs/engine.log."""
import hashlib, json, os, re, sys, time, urllib.request
P = [("code", "Write a Rust function that parses an INI file into a HashMap<String, HashMap<String, String>>. Include error handling."),
     ("code", "Write a SQL query that returns the top 3 customers by revenue per month from orders(id, customer_id, amount, created_at). Explain the window function briefly."),
     ("code", "Implement a thread-safe bounded queue in C++17 with push, pop and close. Code only."),
     ("code", "Write a Python script that watches a directory and prints the SHA-256 of each new file."),
     ("struct", "Return a JSON array of 12 objects for the months of the year with keys name, number, days. JSON only."),
     ("struct", "Make a markdown table comparing TCP, UDP and QUIC on ordering, reliability, handshake, and typical use."),
     ("prose", "Describe how a suspension bridge carries load, for a curious teenager."),
     ("prose", "Write the opening of a detective story set in a fishing town in winter."),
     ("prose", "What were the main causes of the fall of the Western Roman Empire? Weigh them."),
     ("reason", "A train leaves at 14:10 at 80 km/h. Another leaves the same station at 14:40 at 110 km/h on the same route. When does it catch up? Show the steps."),
     ("reason", "Three boxes are labelled apples, oranges, mixed. All labels are wrong. You may draw one fruit from one box. How do you label them correctly? Explain."),
     ("lang", "Erkläre auf Deutsch in einem Absatz, warum Brot beim Backen aufgeht.")]
CKPT = os.environ["CKPT"]; LOGS = os.environ["LOGS"]; ENGINE = os.environ["ENGINE"]; URL = "http://127.0.0.1:" + os.environ.get("PORT", "8888")   # set by test.sh
tag, H = sys.argv[1] if len(sys.argv) > 1 else "run", hashlib.sha256(); g = {}; tt = []
for k, q in P:
    b = {"model": "x", "messages": [{"role": "user", "content": q}], "temperature": 0, **({} if os.environ.get("NOEFFORT") else {"reasoning_effort": "none"}), "max_tokens": 200, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time(); first = last = None; n = 0; s = ""
    for raw in urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600):
        if not raw.startswith(b"data:") or b"[DONE]" in raw: continue
        d = json.loads(raw[5:]); c = ((d.get("choices") or [{}])[0].get("delta") or {}).get("content")
        if c: last = time.time(); first = first or last; s += c
        if d.get("usage"): n = d["usage"]["completion_tokens"]
    H.update(s.encode()); tt.append(first - t0); a = g.setdefault(k, [0, 0.0]); a[0] += n - 1; a[1] += last - first
L = "" if os.environ.get("NOEFFORT") else open(LOGS + "/engine.log", errors="replace").read()   # NOEFFORT: another engine
c = [dict(re.findall(r"(calls|lookups|miss|iss|land|prom|canc|abnd|wait)=([0-9.]+)", l)) for l in L.splitlines() if "[ds41-excache] calls=" in l]
r = {"tag": tag, "all": round(sum(v[0] for v in g.values()) / sum(v[1] for v in g.values()), 2), **{k: round(v[0] / v[1], 1) for k, v in g.items()}, "ttft": round(sum(tt) / len(tt), 2), "hash": H.hexdigest()[:10]}
if len(c) > 1:
    d = {k: float(c[-1][k]) - float(c[0][k]) for k in c[0]}; n = d["calls"] / 40
    r.update(miss_step=round(d["miss"] / n, 1), hit=round(100 - 100 * d["miss"] / d["lookups"], 2), wait_ms=round(d["wait"] / n, 1), pf_iss=round(d["iss"] / n, 1), pf_used=round((d["land"] + d["prom"]) / n, 1))
m = re.search(r"allocating (\d+)/", L); r["slots"] = int(m.group(1)) if m else 0
m = re.findall(r"\[ds41-draft\] \d+ drafts: ([0-9.]+)% of expert picks in memory, ([0-9.]+) loads", L)
if m: r["draft_hit"], r["draft_loads"] = float(m[-1][0]), float(m[-1][1])
print(json.dumps(r), flush=True); open(LOGS + "/mix_bench.jsonl", "a").write(json.dumps(r) + "\n")
