"""Tune the rule weights by playing a real opponent (cross-entropy method). The opponent is only a sparring
partner: its scores and moves are never read, just who won. Check the result on opponents not used here.

  python arena/tune_vs.py douzero-adp MINUTES out.json [start.json]
"""
import json, sys, time
from multiprocessing import get_context
import numpy as np
import arena
from arena import ROOT, make, random, DECK, game

def init(b):
    global FOE, BOT
    import torch; torch.set_num_threads(1); torch.set_grad_enabled(False)
    FOE, BOT = make(b), make("code")

def job(a):
    ws, seed = a
    rng = random.Random(seed); d = DECK[:]; rng.shuffle(d)
    deal = dict(landlord=d[:20], landlord_down=d[20:37], landlord_up=d[37:], three_landlord_cards=d[17:20])
    out, t = [], [0] * 4
    for w in ws:
        BOT.w = w
        l, p = game(deal, BOT, FOE, t, t); f, q = game(deal, FOE, BOT, t, t)
        v = lambda win, pts: (1 if win else 0) + 0.05 * min(pts, 8) * (1 if win else -1)
        out.append((v(l, p), v(not f, q)))
    return out

if __name__ == "__main__":
    foe, mins, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    import ddzbot
    base = np.array(json.load(open(sys.argv[4])) if len(sys.argv) > 4 else ddzbot.default_weights())
    N = len(base) // 3; mu = base.copy(); sd = 0.2 * base + 0.04; rng = np.random.default_rng(1); t = time.time(); g = 0
    trail = []
    with get_context("spawn").Pool(8, init, (foe,)) as pool:
        while time.time() - t < mins * 60:
            g += 1
            half = np.abs(rng.normal(0, sd, (10, len(mu)))) * rng.choice([-1, 1], (10, len(mu)))
            xs = np.abs(np.concatenate([mu + half, mu - half]))  # mirrored pairs cancel deal luck
            r = np.array(pool.map(job, [([x.tolist() for x in xs], f"tune-{foe}-{g}-{i}") for i in range(160)], chunksize=2)).mean(0)
            for block, col in ((slice(0, N), 0), (slice(N, 3 * N), 1)):  # landlord and farmer games are separate evidence
                el = xs[np.argsort(-r[:, col])[:6], block]
                mu[block] = 0.75 * mu[block] + 0.25 * el.mean(0)
                sd[block] = 0.85 * sd[block] + 0.15 * el.std(0) + 0.001
            trail.append(mu.copy())
            avg = np.mean(trail[-max(1, len(trail) // 3):], 0)  # late average is steadier than the last point
            json.dump(np.round(avg, 4).tolist(), open(ROOT / out, "w"))
            print(g, round(time.time() - t), "s mean", r.mean(0).round(3).tolist(), flush=True)
