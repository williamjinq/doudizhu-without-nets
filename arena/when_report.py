"""Read when_straight.py's fork file: leading the straight minus not leading it, by situation. Intervals are clustered by game."""
import collections, json, math, sys
R = [x for x in map(json.loads, open(sys.argv[1])) if x["yes"] != x["no"]]  # equal = a certain win, where search ignores the restriction
def loose(h):
    n = collections.Counter(h); return sum(1 for r in n if n[r] == 1)
def minus(h, m):
    h = h[:]
    for c in m: h.remove(c)
    return h
def run_in(cards, lo, k): s = set(cards); return any(all(x in s for x in range(a, a + k)) for a in range(lo + 1, 15 - k + 1))
def diff(r, k):
    d = [x["yes_" + k] - x["no_" + k] for x in r]; m = sum(d) / len(d); g = collections.defaultdict(float)
    for x, y in zip(r, d): g[x["game"]] += y - m
    return m, 1.96 * math.sqrt(sum(v * v for v in g.values())) / len(d)
def show(title, key):
    b = collections.defaultdict(list)
    for x in R: b[key(x)].append(x)
    print("--", title)
    for k in sorted(b, key=str):
        r = b[k]
        if len(r) < 25: continue
        (w, wc), (p, pc) = diff(r, "win"), diff(r, "pts")
        print(f"{str(k):26s} n={len(r):4d} win {100*w:+5.1f}±{100*wc:3.1f}{'*' if abs(w) > wc else ' '} pts {p:+.2f}±{pc:.2f} we {100*sum(x['led'] for x in r)/len(r):.0f}% DZ {100*sum(x['net'] for x in r)/len(r):.0f}%")
for x in R:
    h, y = x["hand"], x["yes"]; x["foe"] = min(x["left"][1:]) if x["seat"] == 0 else x["left"][0]
    x["after"] = loose(minus(h, y)); x["saved"] = loose(h) - x["after"]; x["beat"] = run_in(x["unseen"], y[0], len(y)); x["size"] = len(h)
    x["rest"] = len(h) - len(y); x["broke"] = sum(1 for c in set(y) if h.count(c) > 1)
B = lambda v, *e: next((f"<={a:02d}" for a in e if v <= a), f">{e[-1]:02d}")
V = dict(all=lambda x: "all", agree=lambda x: f"we {'lead' if x['led'] else 'hold'}, DZ {'lead' if x['net'] else 'hold'}", size=lambda x: B(x["size"], 9, 14, 17), seat=lambda x: ("landlord", "after", "before")[x["seat"]],
    length=lambda x: B(len(x["yes"]), 5, 6, 7), low=lambda x: B(x["yes"][0], 3, 5, 7), top=lambda x: B(x["yes"][-1], 8, 10, 12, 13), beatable=lambda x: x["beat"], foe=lambda x: B(x["foe"], 5, 10, 15),
    singles_gone=lambda x: B(x["saved"], 0, 2, 4), singles_left=lambda x: B(x["after"], 1, 2, 3, 4), pairs_broken=lambda x: B(x["broke"], 0, 1, 2), alt=lambda x: f"other lead: {B(len(x['no']), 1, 2, 4)} cards")
V["size+beatable"] = lambda x: (V["size"](x), x["beat"]); V["seat+size"] = lambda x: (V["seat"](x), V["size"](x))
for k in sys.argv[2].split(",") if len(sys.argv) > 2 else V: show(k, V[k])
