#!/usr/bin/env python3
"""think.py [EFFORT] : thinking mode against the engine. 8 problems with a fixed answer (temperature 1.0, as the official API does),
then a two-turn chat and a tool call with thinking on. Checks that the thoughts and the answer arrive separately and prints tok/s."""
import json, os, re, sys, time, urllib.request
URL = "http://127.0.0.1:" + os.environ.get("PORT", "8888")
E = sys.argv[1] if len(sys.argv) > 1 else "high"
def ask(msgs, mt=12000, **kw):
    b = {"model": "x", "messages": msgs, "reasoning_effort": E, "max_tokens": mt, "stream": True, "stream_options": {"include_usage": True}, **kw}; t0 = time.time(); first = last = None; th = a = ""; tc = []; u = {}; fr = None
    for raw in urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600):
        if not raw.startswith(b"data:") or b"[DONE]" in raw: continue
        d = json.loads(raw[5:]); ch = (d.get("choices") or [{}])[0]; dl = ch.get("delta") or {}; u = d.get("usage") or u; fr = ch.get("finish_reason") or fr
        r, c = dl.get("reasoning_content") or dl.get("reasoning") or "", dl.get("content") or ""; tc += dl.get("tool_calls") or []
        if r or c or dl.get("tool_calls"): last = time.time(); first = first or last
        th += r; a += c
    n = u["completion_tokens"]; return {"think": th, "answer": a, "tools": tc, "n": n, "tps": (n - 1) / max(last - first, 1e-6), "ttft": first - t0, "finish": fr}
Q = [("What is 17 * 23 * 41? End with the number only.", "16031"), ("How many positive divisors does 5040 have? End with the number only.", "60"),
     ("What is the sum of all primes below 60? End with the number only.", "440"), ("How many ways can 8 rooks stand on a chessboard so that none attacks another? End with the number only.", "40320"),
     ("Find the smallest positive integer n with n = 2 mod 3, n = 3 mod 5, n = 2 mod 7. End with the number only.", "23"), ("What is the coefficient of x^5 in (1 + 2x)^8? End with the number only.", "1792"),
     ("What does this print? `print(sum(i for i in range(100) if i % 3 == 0 and i % 5 != 0))` End with the number only.", "1368"), ("How many trailing zeros does 250! have? End with the number only.", "62")]
ok = tot = 0; sec = 0.0
for q, v in Q:
    r = ask([{"role": "user", "content": q}]); f = re.findall(r"\d[\d,]*", r["answer"]); g = bool(f) and f[-1].replace(",", "") == v; ok += g; tot += r["n"]; sec += r["n"] / r["tps"]
    print(f"{'ok ' if g else 'BAD'} {v:>6} {r['n']:5} tokens {r['tps']:5.1f} tok/s, thoughts {len(r['think'])} chars, answer {r['answer'][-60:]!r}, {r['finish']}" + ("  LEAK" if "<think>" in r["answer"] or "</think>" in r["answer"] else ""), flush=True)
print(f"{ok}/{len(Q)} right, {tot} tokens, {tot / sec:.1f} tok/s overall", flush=True)
m = [{"role": "user", "content": "I have 3 red and 5 blue marbles. I take two without looking. What is the chance both are blue? Give a fraction."}]; r = ask(m); m += [{"role": "assistant", "content": r["answer"]}, {"role": "user", "content": "And the chance that they have different colours?"}]; r2 = ask(m)
print("turn 1", "ok" if re.search(r"5\s*/\s*14|frac\{5\}\{14\}", r["answer"]) else "BAD", "| turn 2", "ok" if re.search(r"15\s*/\s*28|frac\{15\}\{28\}", r2["answer"]) else "BAD")
T = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]
m = [{"role": "user", "content": "Do I need an umbrella in Bergen today? Use the tool."}]; r = ask(m, tools=T); f = "".join((t.get("function") or {}).get("arguments") or "" for t in r["tools"]); nm = next((t["function"]["name"] for t in r["tools"] if (t.get("function") or {}).get("name")), None); cid = next((t["id"] for t in r["tools"] if t.get("id")), "c1")
print("tool call", "ok" if nm == "get_weather" and "Bergen" in f else "BAD", nm, f)
m += [{"role": "assistant", "content": r["answer"] or None, "reasoning_content": r["think"], "tool_calls": [{"id": cid, "type": "function", "function": {"name": nm or "get_weather", "arguments": f or "{}"}}]}, {"role": "tool", "tool_call_id": cid, "content": '{"condition": "heavy rain", "temp_c": 6}'}]; r = ask(m, tools=T)
print("after the tool result", "ok" if re.search("umbrella|rain", r["answer"], re.I) else "BAD", repr(r["answer"][:160]))
