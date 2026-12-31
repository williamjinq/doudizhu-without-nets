"""Same positions, three players: who leads a straight? Positions come from the search bot's recorded games."""
import json
from multiprocessing import get_context
from arena import ROOT, SEATS, make

def straight(m): return len(m) >= 5 and len(set(m)) == len(m)

def init():
    global NET, RULES
    import torch
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    NET, RULES = make("douzero-adp"), make("code")

def one(line):
    from douzero.env.game import GameEnv
    hands, bottom, moves = json.loads(line); it = iter(moves); out = []
    class Replay:
        def act(self, s):
            m = next(it)
            if not s.last_move and any(map(straight, s.legal_actions)) and len(m) < len(s.player_hand_cards):
                out.append((len(s.player_hand_cards), straight(RULES.act(s)), straight(m), straight(NET.act(s))))
            return sorted(m)
    e = GameEnv({p: Replay() for p in SEATS})
    e.card_play_init(dict(zip(SEATS, map(sorted, hands)), three_landlord_cards=sorted(bottom)))
    while not e.game_over: e.step()
    return out

if __name__ == "__main__":
    with get_context("spawn").Pool(7, init) as p:
        rows = sum(p.map(one, open(ROOT / "data/g2.jsonl").readlines(), chunksize=8), [])
    for name, lo, hi in (("all", 0, 20), ("15-20 cards", 15, 20), ("10-14 cards", 10, 14), ("6-9 cards", 6, 9)):
        r = [x for x in rows if lo <= x[0] <= hi]
        print(f"{name:12s} n={len(r):5d}  rules {100*sum(x[1] for x in r)/len(r):.0f}%  search {100*sum(x[2] for x in r)/len(r):.0f}%  DouZero-ADP {100*sum(x[3] for x in r)/len(r):.0f}%")
