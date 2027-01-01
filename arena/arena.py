"""Duplicate arena. DouZero's own GameEnv is the referee and rejects illegal moves.

Each deal is played twice with sides swapped: A landlord vs B farmers, then B landlord vs A farmers.
  python arena/arena.py code douzero-adp --deals 1000 --seed 1
"""
import argparse, collections, json, math, os, random, sys, time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor/DouZero"), str(ROOT / "vendor/HyperDou")]
SEATS = ["landlord", "landlord_down", "landlord_up"]
DECK = [r for r in range(3, 15) for _ in range(4)] + [17] * 4 + [20, 30]


class Code:
    def __init__(self, weights=None):
        import ddzbot
        self.bot, self.w = ddzbot, weights

    def new_game(self, deal): pass

    def act(self, s):
        # Only public information goes in: `other_hand_cards` is the two unseen hands pooled together.
        return list(self.bot.act(SEATS.index(s.player_position), s.player_hand_cards, s.other_hand_cards,
                            [s.num_cards_left_dict[p] for p in SEATS], s.last_move,
                            SEATS.index(s.last_pid), s.three_landlord_cards, self.w))


class Search:
    """Rules + guessed hidden hands + playouts + endgame solver. Options: search:worlds=64,temp=0.5"""
    BASE = dict(worlds=512, cands=8, endgame=16, temp=0.5, eps=0.02, points=0.4, prior=0.6, open=1, noise=0.15, nodes=2000, leads=1, draws=3, swaps=0, sims=5000, cpuct=2.0, ptemp=0.5, width=6, straight=0, ms=800)

    def __init__(self, opts=""):
        import ddzbot
        c, self.w, self.bw, self.pw = dict(self.BASE), None, None, None  # w: candidates, bw: predicting others, pw: playouts
        self.bw = self.pw = json.loads((ROOT / "bot/predict.json").read_text())  # learned from our own games, arena/learn.py
        for kv in filter(None, opts.split(",")):
            k, v = kv.split("=")
            if k in ("w", "bw", "pw"): setattr(self, k, json.loads(Path(v).read_text()))
            else: c[k] = type(self.BASE[k])(v)
        self.bot, self.c = ddzbot, {k: float(v) for k, v in c.items()}

    def new_game(self, deal): self.bottom = list(deal["three_landlord_cards"])  # shown to everyone
    def peek(self, s): return None
    def ban(self, s): return None

    def act(self, s):
        return list(self.bot.act_search(SEATS.index(s.player_position), s.player_hand_cards, self.bottom,
                                        s.card_play_action_seq, self.c, random.getrandbits(40), self.w, self.bw, self.pw, self.peek(s), self.ban(s)))


class Cheat(Search):
    """Diagnosis only: told the real hidden hands, to see what perfect guessing would be worth."""
    def peek(self, s): return [s.all_handcards[p] for p in SEATS]


class Random:
    def new_game(self, deal): pass
    def act(self, s): return random.choice(s.legal_actions)


class DouZero:
    def __init__(self, kind):
        from douzero.evaluation.deep_agent import DeepAgent
        self.a = {p: DeepAgent(p, str(ROOT / f"weights/{kind}/{p}.ckpt")) for p in SEATS}

    def new_game(self, deal): pass
    def act(self, s):
        # Same result as DeepAgent.act, but the move history is identical for every candidate, so encode it once.
        import torch
        from douzero.env.env import get_obs
        if len(s.legal_actions) == 1: return s.legal_actions[0]
        o, m = get_obs(s), self.a[s.player_position].model
        x = torch.from_numpy(o["x_batch"])
        h = m.lstm(torch.from_numpy(o["z_batch"][:1]))[0][:, -1].expand(len(x), -1)
        x = torch.cat([h, x], -1)
        for f in (m.dense1, m.dense2, m.dense3, m.dense4, m.dense5): x = torch.relu(f(x))
        return s.legal_actions[int(m.dense6(x)[:, 0].argmax())]


class HyperDou:
    """The wrapper needs all hands to deal; its per-seat caches keep hidden cards out of each decision."""
    def __init__(self):
        from hyperdou.player import HyperDouNetPlayer
        self.p = HyperDouNetPlayer(ROOT / "weights/hyperdou_net.pt", device="cpu")

    def new_game(self, d):
        first = list(d["landlord"])
        for c in d["three_landlord_cards"]: first.remove(c)
        self.p.reset(first, d["landlord_down"], d["landlord_up"], d["three_landlord_cards"], mode="pure")
        self.seen = 0

    def act(self, s):
        for m in s.card_play_action_seq[self.seen:]: self.p.sync_external_action(m)
        self.seen = len(s.card_play_action_seq) + 1
        return sorted(self.p.act())


def make(name):
    if name.startswith("code"):  # "code" or "code:weights.json"
        return Code(json.loads(Path(name[5:]).read_text()) if ":" in name else None)
    if name.startswith("cheat"): return Cheat(name[6:])
    if name.startswith("search"): return Search(name[7:])
    return {"random": Random, "douzero-adp": lambda: DouZero("adp"), "douzero-wp": lambda: DouZero("wp"),
            "hyperdou": HyperDou}[name]()


def init(a, b):
    global PA, PB
    import torch
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    PA, PB = make(a), make(b)


class Timed:
    def __init__(self, p, t): self.p, self.t = p, t
    def act(self, s):
        t = time.thread_time(); m = self.p.act(s); dt = time.thread_time() - t  # CPU time, fair on a busy machine
        self.t[0] += dt; self.t[1] += 1; self.t[2] = max(self.t[2], dt); self.t[3] += dt > 1
        return m


def game(deal, landlord, farmer, tl, tf):
    from douzero.env.game import GameEnv
    for p in {id(landlord): landlord, id(farmer): farmer}.values(): p.new_game(deal)
    e = GameEnv({s: Timed(landlord, tl) if s == "landlord" else Timed(farmer, tf) for s in SEATS})
    e.card_play_init({k: sorted(v) for k, v in deal.items()})
    while not e.game_over: e.step()
    return e.get_winner() == "landlord", 2 * 2 ** e.get_bomb_num()


def one(seed):
    rng = random.Random(seed); random.seed(seed)
    d = DECK[:]; rng.shuffle(d)
    deal = dict(landlord=d[:20], landlord_down=d[20:37], landlord_up=d[37:], three_landlord_cards=d[17:20])
    ta, tb = [0] * 4, [0] * 4
    w1, p1 = game(deal, PA, PB, ta, tb)
    w2, p2 = game(deal, PB, PA, tb, ta)
    return w1, not w2, p1 if w1 else -p1, -p2 if w2 else p2, ta, tb


def ci(x):
    m = sum(x) / len(x)
    return m, 1.96 * math.sqrt(sum((i - m) ** 2 for i in x) / max(1, len(x) - 1) / len(x))


def run(a, b, deals, seed, procs):
    make(a), make(b)  # fail here, not in an endless pool-restart loop
    t = time.time()
    with get_context("spawn").Pool(procs, init, (a, b)) as pool:
        r = pool.map(one, [f"{seed}-{i}" for i in range(deals)], chunksize=4)
    wp, wc = ci([(x[0] + x[1]) / 2 for x in r]); net, nc = ci([(x[2] + x[3]) / 2 for x in r])
    ms = lambda i: 1000 * sum(x[i][0] for x in r) / sum(x[i][1] for x in r)
    return dict(a=a, b=b, games=2 * deals, seed=seed, wp=round(100 * wp, 2), wp_ci=round(100 * wc, 2),
                net=round(net, 3), net_ci=round(nc, 3), landlord_wp=round(100 * ci([x[0] for x in r])[0], 1),
                farmer_wp=round(100 * ci([x[1] for x in r])[0], 1), a_ms=round(ms(4), 2), b_ms=round(ms(5), 2),
                a_max_ms=round(1000 * max(x[4][2] for x in r), 1), a_over_1s=sum(x[4][3] for x in r), secs=round(time.time() - t, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--deals", type=int, default=500); ap.add_argument("--seed", default="dev")
    ap.add_argument("--procs", type=int, default=7)
    q = ap.parse_args()
    res = run(q.a, q.b, q.deals, q.seed, q.procs)
    print(json.dumps(res))
    with open(ROOT / "arena/results.jsonl", "a") as f: f.write(json.dumps(res) + "\n")
