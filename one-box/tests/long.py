#!/usr/bin/env python3
"""long.py TOKENS... : long prompts made of the engine's own source files, with three facts hidden at 10, 50 and 90%. Asks for
all three, then a second question in the same conversation. Prints correctness, prompt reading speed and writing speed."""
import glob, json, os, sys, time, urllib.request
from tokenizers import Tokenizer
CKPT = os.environ["CKPT"]; LOGS = os.environ["LOGS"]; ENGINE = os.environ["ENGINE"]; URL = "http://127.0.0.1:" + os.environ.get("PORT", "8888")   # set by test.sh
tok = Tokenizer.from_file(CKPT + "/tokenizer.json"); E = ENGINE + "/"
files = sorted(glob.glob(E + "engine-rs/src/ds41/*.rs") + glob.glob(E + "docs/*.md") + glob.glob(E + "engine-rs/shim/*.cu")); txt = "".join(f"\n\n### {os.path.basename(f)}\n" + open(f, errors="replace").read() for f in files)
ids = tok.encode(txt, add_special_tokens=False).ids; print(f"source text: {len(ids)} tokens"); FACTS = (("the code of the north gate", "HERON-4471", .1), ("the name of the night guard's dog", "Biscuit", .5), ("the number of the spare locker", "7183", .9))
def ask(msgs, mt):
    b = {"model": "x", "messages": msgs, "temperature": 0, "reasoning_effort": "none", "max_tokens": mt, "stream": True, "stream_options": {"include_usage": True}}; t0 = time.time(); first = last = None; s = ""; u = {}
    for raw in urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600):
        if not raw.startswith(b"data:") or b"[DONE]" in raw: continue
        d = json.loads(raw[5:]); c = ((d.get("choices") or [{}])[0].get("delta") or {}).get("content"); u = d.get("usage") or u
        if c: last = time.time(); first = first or last; s += c
    return s, u, first - t0, (u["completion_tokens"] - 1) / max(last - first, 1e-6)
for n in map(int, sys.argv[1:]):
    b = ids[:n]; parts = []; prev = 0
    for what, val, at in FACTS: k = int(len(b) * at); parts += [tok.decode(b[prev:k]), f"\n\nNote for the staff: {what} is {val}.\n\n"]; prev = k
    parts.append(tok.decode(b[prev:])); m = [{"role": "user", "content": "".join(parts) + "\n\nFrom the notes for the staff above: what are the code of the north gate, the name of the night guard's dog and the number of the spare locker? One per line."}]
    a, u, ttft, sp = ask(m, 80); ok = sum(v.lower() in a.lower() for _, v, _ in FACTS); p = u["prompt_tokens"]
    m += [{"role": "assistant", "content": a}, {"role": "user", "content": "Explain in about 150 words what the expert cache in these source files does."}]; a2, u2, t2, sp2 = ask(m, 300)
    print(f"{p:7} tokens: {ok}/3 facts, read in {ttft:.1f}s = {p / ttft:.0f} tok/s; follow-up: first word after {t2:.1f}s, {sp2:.1f} tok/s, {len(a2.split())} words, starts {a2[:70]!r}", flush=True)
