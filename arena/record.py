"""Append search-vs-search games to a file: python arena/record.py OUT SECONDS SEED [search options]"""
import json, sys, time
import ddzbot
from arena import Search
out, secs, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
b = Search(sys.argv[4] if len(sys.argv) > 4 else ""); w = b.w or ddzbot.default_weights()
t = time.time(); n = 0
while time.time() - t < secs:
    g = ddzbot.record(w, b.bw or w, b.c, 40, seed + n); n += 40
    with open(out, "a") as f: f.writelines(json.dumps([[list(h) for h in x[0]], list(x[1]), [list(m) for m in x[2]]]) + "\n" for x in g)
    print(n, "games", round(time.time() - t), "s", flush=True)
