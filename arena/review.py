"""Post-mortem: where does our bot lose value according to DouZero's own estimates? Diagnosis only."""
import collections, random, sys
from multiprocessing import get_context
import numpy as np
import arena
from arena import *
R = {1: "3", 10: "10"}
card = lambda c: {11: "J", 12: "Q", 13: "K", 14: "A", 17: "2", 20: "x", 30: "D"}.get(c, str(c))
show = lambda m: " ".join(map(card, m)) or "pass"
def init(a):
    global BOT, DZ
    import torch; torch.set_num_threads(1); torch.set_grad_enabled(False)
    BOT, DZ = make(a), make("douzero-adp")
def kind(m):
    if not m: return "pass"
    from douzero.env.move_detector import get_move_type
    return ["pass", "single", "pair", "triple", "BOMB", "BOMB", "3+1", "3+2", "straight", "pairs", "plane", "plane", "plane", "4+2", "4+2"][get_move_type(sorted(m))["type"]]
def one(seed):
    import torch
    from douzero.env.env import get_obs
    from douzero.env.game import GameEnv
    out = []
    class Spy:
        def __init__(s, us): s.us = us
        def act(s, i):
            m = (BOT if s.us else DZ).act(i)
            if s.us and len(i.legal_actions) > 1:
                o = get_obs(i); q = DZ.a[i.player_position].model.forward(torch.from_numpy(o["z_batch"]).float(), torch.from_numpy(o["x_batch"]).float(), return_value=True)["values"].numpy()[:, 0]
                b = int(q.argmax()); d = i.legal_actions[b]
                gap = float(q[b] - max(q[k] for k, l in enumerate(i.legal_actions) if l == m))
                who = "lead" if not i.last_move else "vs " + ("partner" if i.player_position != "landlord" and i.last_pid != "landlord" else "enemy")
                out.append((gap, i.player_position, who, kind(m), kind(d), show(i.player_hand_cards), show(i.last_move), show(m), show(d), [i.num_cards_left_dict[p] for p in SEATS]))
            return m
    rng = random.Random(seed); random.seed(seed); d = DECK[:]; rng.shuffle(d)
    deal = dict(landlord=d[:20], landlord_down=d[20:37], landlord_up=d[37:], three_landlord_cards=d[17:20])
    for us in ("landlord", "farmer"):
        BOT.new_game(deal)
        e = GameEnv({s: Spy((s == "landlord") == (us == "landlord")) for s in SEATS})
        e.card_play_init({k: sorted(v) for k, v in deal.items()})
        while not e.game_over: e.step()
    return out
if __name__ == "__main__":
    n = int(sys.argv[2])
    with get_context("spawn").Pool(8, init, (sys.argv[1],)) as p: rows = sum(p.map(one, [f"review-{i}" for i in range(n)]), [])
    t = collections.defaultdict(list)
    for r in rows: t[r[1:5]].append(r[0])
    seat = collections.Counter()
    for k, v in t.items(): seat[k[0]] += sum(v) / n
    print("points lost per game by seat", {k: round(v, 2) for k, v in seat.items()})
    for k, v in sorted(t.items(), key=lambda x: -sum(x[1]))[:26]: print(f"{k[0]:14s}{k[1]:11s} we:{k[2]:9s} dz:{k[3]:9s} n={len(v):4d} lost/game {sum(v)/n:.3f} avg {np.mean(v):.2f}")
    rng = random.Random(1); bad = [r for r in rows if r[0] > 0.6]
    for r in rng.sample(bad, min(22, len(bad))): print(f"{r[0]:.1f} {r[1]} left{r[9]} hand[{r[5]}] last[{r[6]}] we:{r[7]} | dz:{r[8]}")
