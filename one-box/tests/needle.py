#!/usr/bin/env python3
"""needle.py : long-prompt check. Hides a code in engine docs of about 2K to 24K tokens, asks for it, prints prefill speed."""
import json, os, time, urllib.request
from tokenizers import Tokenizer
CKPT = os.environ["CKPT"]; LOGS = os.environ["LOGS"]; ENGINE = os.environ["ENGINE"]; URL = "http://127.0.0.1:" + os.environ.get("PORT", "8888")   # set by test.sh
tok = Tokenizer.from_file(CKPT + "/tokenizer.json"); D = ENGINE + "/docs/"
ids = tok.encode("".join(open(D + f).read() for f in ("release-notes.md", "ds41.md", "deploy.md", "features.md", "abliteration.md")), add_special_tokens=False).ids
for n, at, code in ((2000, .5, "HERON-4471"), (8000, .25, "MAPLE-9038"), (16000, .6, "COBALT-2216"), (24000, .1, "LANTERN-7750")):
    n = min(n, len(ids)); k = int(n * at)
    t = tok.decode(ids[:k]) + f"\n\nThe maintenance code for the north gate is {code}.\n\n" + tok.decode(ids[k:n])
    b = {"model": "x", "messages": [{"role": "user", "content": t + "\n\nWhat is the maintenance code for the north gate? Reply with the code only."}], "temperature": 0, **({} if os.environ.get("NOEFFORT") else {"reasoning_effort": "none"}), "max_tokens": 24}
    t0 = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    dt = time.time() - t0; a = r["choices"][0]["message"]["content"].strip(); p = r["usage"]["prompt_tokens"]
    print(f"{p:6} tokens, code at {at:.0%}: {'PASS' if a == code else 'FAIL'} ({a[:60]!r}), {dt:.1f}s, about {p / dt:.0f} tok/s", flush=True)
