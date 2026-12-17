#!/usr/bin/env python3
"""users.py N... : N users at once, one 400-token reply each, two rounds with other prompts. Total tok/s only over the time in which every
user is writing (from the last first word to the first last word), so prompt reading and the tail don't count. EFFORT / TEMP from the shell."""
import json, os, re, sys, threading, time, urllib.request
CKPT = os.environ["CKPT"]; LOGS = os.environ["LOGS"]; ENGINE = os.environ["ENGINE"]; URL = "http://127.0.0.1:" + os.environ.get("PORT", "8888")   # set by test.sh
src = open(os.path.dirname(os.path.abspath(__file__)) + "/mix_bench.py").read(); P = [json.loads('"' + q + '"') for _, q in re.findall(r'\("(\w+)", "((?:[^"\\]|\\.)*)"\)', src)]
P = [q + " Be thorough, use at least 500 words." if "JSON" not in q and "only" not in q else q for q in P if "JSON" not in q]   # long enough to overlap
def one(q, ev):
    b = {"model": "x", "messages": [{"role": "user", "content": q}], "temperature": float(os.environ.get("TEMP", "0")), "reasoning_effort": os.environ.get("EFFORT", "none"), "max_tokens": 400, "stream": True, "stream_options": {"include_usage": True}}; n = 0
    for raw in urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900):
        if not raw.startswith(b"data:") or b"[DONE]" in raw: continue
        d = json.loads(raw[5:]); dl = ((d.get("choices") or [{}])[0].get("delta") or {}); c = dl.get("content") or dl.get("reasoning_content")
        if c: ev.append((time.time(), len(c)))
        if d.get("usage"): n = d["usage"]["completion_tokens"]
    tot = sum(x[1] for x in ev); ev[:] = [(t, k * n / tot) for t, k in ev]   # characters -> tokens, per reply
for N in map(int, sys.argv[1:]):
    tk = sec = 0.0
    for rd in range(2):
        E = [[] for _ in range(N)]; th = [threading.Thread(target=one, args=(P[(i * 3 + rd * 4) % len(P)], E[i])) for i in range(N)]; [t.start() for t in th]; [t.join() for t in th]
        a, b = max(e[0][0] for e in E), min(e[-1][0] for e in E); tk += sum(k for e in E for t, k in e if a < t <= b); sec += b - a
    print(json.dumps({"users": N, "all_writing_tok_s": round(tk / sec, 1), "each": round(tk / sec / N, 1), "seconds": round(sec, 1)}), flush=True)
