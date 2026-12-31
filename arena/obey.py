"""Force the search bot to follow table advice and see what that costs against DouZero-ADP, on the same deals.

  python arena/obey.py DEALS SEED OUT.jsonl     one line per deal and variant; summary with paired differences at the end
"""
import json, os, sys
from multiprocessing import get_context
import arena
from arena import SEATS, Search, ci, make
from proverbs import questions

ADVICE = {
    "free": [],
    "all four": ["lead your lowest", "do not split a pair to win", "you can win the pair", "answer with your smallest"],
    "lead lowest single": ["lead your lowest"],
    "never split a pair for a single": ["do not split a pair to win"],
    "always win the pair if you can": ["you can win the pair"],
    "answer with smallest single": ["answer with your smallest"],
    "lead lowest single: farmer before landlord": ["lead your lowest loose single, not a higher one [farmer before]"],
    "lead lowest single: farmer after landlord": ["lead your lowest loose single, not a higher one [farmer after]"],
    "lead lowest single: landlord": ["lead your lowest loose single, not a higher one [landlord]"],
}
OPTS = "worlds=256,sims=1500"

class Obedient(Search):
    def __init__(self, advice): super().__init__(OPTS); self.advice, self.bans = advice, 0
    def ban(self, s):
        tests = [f for name, f in questions(s) if any(name.startswith(a) for a in self.advice)]
        b = [m for m in s.legal_actions if any(f(sorted(m)) for f in tests)]
        self.bans += bool(b)
        return b

def init(advice):
    import torch
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    arena.PA, arena.PB = Obedient(advice), make("douzero-adp")

def job(seed):
    b = arena.PA.bans; w1, w2, p1, p2, ta, _ = arena.one(seed)
    return dict(seed=seed, landlord=w1, farmer=w2, pts=(p1 + p2) / 2, bans=arena.PA.bans - b, slow=ta[3])

if __name__ == "__main__":
    deals, seed, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    res = {}
    for name, advice in ADVICE.items():
        with get_context("spawn").Pool(int(os.environ.get("WORKERS", 4)), init, (advice,)) as p: r = p.map(job, [f"{seed}-{i}" for i in range(deals)], chunksize=4)
        res[name] = r
        with open(out, "a") as f: f.writelines(json.dumps(dict(variant=name, **x)) + "\n" for x in r)
        win = lambda x: (x["landlord"] + x["farmer"]) / 2
        w, wc = ci([win(x) for x in r]); d, dc = ci([win(x) - win(y) for x, y in zip(r, res["free"])]); q, qc = ci([x["pts"] - y["pts"] for x, y in zip(r, res["free"])])
        L, F = (ci([x[k] - y[k] for x, y in zip(r, res["free"])]) for k in ("landlord", "farmer"))
        print(f"{name:44s} wp {100*w:.1f}±{100*wc:.1f} | vs free: {100*d:+.1f}±{100*dc:.1f}  landlord {100*L[0]:+.1f}±{100*L[1]:.1f}  farmer {100*F[0]:+.1f}±{100*F[1]:.1f}  points {q:+.2f}±{qc:.2f} | restricted {sum(x['bans'] for x in r)/len(r)/2:.2f}/game", flush=True)
