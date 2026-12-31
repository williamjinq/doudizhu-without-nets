"""Tune the weights by self-play only (cross-entropy method). No neural net is consulted.

Candidates play a growing pool of past champions, so they cannot win by exploiting one opponent.
"""
import json, sys, time
import numpy as np, ddzbot
from arena import ROOT

secs, out = float(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(0)
base = np.array(ddzbot.default_weights())
mu, sd, pool, t, g = base.copy(), 0.25 * base + 0.04, [base], time.time(), 0

def value(w, foes, deals, seed):
    v = []
    for f in foes:
        r = np.array(ddzbot.duel(list(w), list(f), deals, seed))
        v.append(r[:, 0].mean() / 2 + 0.05 * np.clip(r[:, 1] / 2, -8, 8).mean())  # win rate plus capped points
    return np.mean(v)

while time.time() - t < secs:
    g += 1
    xs = np.abs(rng.normal(mu, sd, (48, len(mu)))); xs[0] = mu
    foes = [pool[-1], pool[rng.integers(len(pool))]]
    s = np.array([value(x, foes, 700, 1000 + g) for x in xs])
    el = xs[np.argsort(-s)[:12]]
    mu, sd = 0.5 * mu + 0.5 * el.mean(0), 0.5 * sd + 0.5 * el.std(0) + 0.004 * base + 0.001
    if g % 6 == 0: pool.append(mu.copy())
r = np.array(ddzbot.duel(list(mu), list(base), 20000, 999_999))
print("generations", g, "| tuned vs default on fresh deals: wp %.2f%% net %.3f" % (50 * r[:, 0].mean(), r[:, 1].mean() / 2))
print(np.round(mu, 3).tolist())
json.dump(mu.tolist(), open(ROOT / out, "w"))
