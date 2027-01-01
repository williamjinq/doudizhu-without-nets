"""When should you lead a straight? Two experiments; both need the lead, a straight in hand, and no way to finish at once.

  python arena/when_straight.py match DEALS SEED OUT.jsonl   force a policy on the search bot, play DouZero-ADP on the same deals
  ONLY="free,rule of thumb" ...                             run some policies only; the rule was tested this way on seed str2
  python arena/when_straight.py fork  K OUT.jsonl            take recorded positions, play both choices out K times with the real hands
"""
import collections, json, os, random, sys
from multiprocessing import get_context
import arena
from arena import ROOT, SEATS, Search, ci, make
from straights import straight

N = int(os.environ.get("WORKERS", 4))
asks = lambda s: not s.last_move and any(map(straight, s.legal_actions)) and len(s.player_hand_cards) not in map(len, s.legal_actions)

class Policy(Search):
    """want(s, self) -> True: must lead a straight, False: must not, None: free. Certain wins are exempt."""
    def __init__(self, want, opts): super().__init__("worlds=256,sims=1500" + opts); self.want, self.net = want, None; self.n = self.led = 0
    def ban(self, s):
        w = self.want and asks(s) and self.want(s, self)
        return [m for m in s.legal_actions if straight(m) != w] if w in (True, False) and asks(s) and self.want else None
    def act(self, s):
        m = super().act(s)
        if asks(s): self.n += 1; self.led += straight(m)
        return m

def like_douzero(s, me):
    me.net = me.net or make("douzero-adp"); return straight(me.net.act(s))
def thumb(s, me):
    """Rule of thumb read off the fork results, then tested here on new deals."""
    h = collections.Counter(s.player_hand_cards)
    lone = lambda m: sum(v == 1 for v in (h - collections.Counter(m)).values())
    return len(s.player_hand_cards) <= 9 or min(lone(m) for m in s.legal_actions if straight(m)) <= 1
VARIANTS = {
    "free": (None, ""),
    "always lead it": (lambda s, me: True, ""),
    "never lead it": (lambda s, me: False, ""),
    "when DouZero would": (like_douzero, ""),
    "search looks harder at straights": (None, ",straight=2"),
    "rule of thumb": (thumb, ""),
}

def init_match(name):
    import torch
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    arena.PA, arena.PB = Policy(*VARIANTS[name]), make("douzero-adp")

def match(seed):
    a = arena.PA; n, k = a.n, a.led; w1, w2, p1, p2, _, _ = arena.one(seed)
    return dict(seed=seed, landlord=w1, farmer=w2, pts=(p1 + p2) / 2, n=a.n - n, led=a.led - k)

def init_fork():
    global NET, PICK, FAST
    import torch
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    NET = make("douzero-adp"); PICK = {b: Policy(lambda s, me, b=b: b, "") for b in (True, False)}; FAST = Search("worlds=96,sims=400,draws=2")

def play(hands, bottom, seat_act):
    from douzero.env.game import GameEnv
    e = GameEnv({p: seat_act for p in SEATS})
    e.card_play_init(dict(zip(SEATS, map(sorted, hands)), three_landlord_cards=sorted(bottom)))
    while not e.game_over: e.step()
    return e.get_winner() == "landlord", 2 * 2 ** e.get_bomb_num()

def fork(job):
    gi, line, K = job
    hands, bottom, moves = json.loads(line); spots = []
    for p in (*PICK.values(), FAST): p.new_game(dict(three_landlord_cards=bottom))
    class Replay:
        t = -1
        def act(self, s):
            self.t += 1; m = moves[self.t]
            if asks(s):
                random.seed(f"{gi}-{self.t}")
                spots.append(dict(game=gi, t=self.t, seat=SEATS.index(s.player_position), hand=sorted(s.player_hand_cards), left=[s.num_cards_left_dict[p] for p in SEATS],
                    unseen=sorted(s.other_hand_cards), led=straight(m), net=straight(NET.act(s)), yes=sorted(PICK[True].act(s)), no=sorted(PICK[False].act(s))))
            return sorted(m)
    play(hands, bottom, Replay())
    for x in spots:
        for b in ("yes", "no"):
            class Branch:
                t = -1
                def act(self, s):
                    self.t += 1
                    return sorted(moves[self.t]) if self.t < x["t"] else x[b] if self.t == x["t"] else FAST.act(s)
            r = []
            for k in range(K):
                random.seed(f"{gi}-{x['t']}-{k}"); won, pts = play(hands, bottom, Branch()); won = won == (x["seat"] == 0)
                r.append((won, pts if won else -pts))
            x[b + "_win"] = sum(a for a, _ in r) / K; x[b + "_pts"] = sum(p for _, p in r) / K
    return spots

if __name__ == "__main__":
    if sys.argv[1] == "fork":
        K, out = int(sys.argv[2]), sys.argv[3]; lines = open(ROOT / "data/g2.jsonl").readlines()[:int(os.environ.get("GAMES", 10**9))]
        with get_context("spawn").Pool(N, init_fork) as p, open(out, "w") as f:
            for xs in p.imap_unordered(fork, [(i, l, K) for i, l in enumerate(lines)]): f.writelines(json.dumps(x) + "\n" for x in xs); f.flush()
        sys.exit()
    deals, seed, out = int(sys.argv[2]), sys.argv[3], sys.argv[4]; base = None
    for name in os.environ["ONLY"].split(",") if "ONLY" in os.environ else VARIANTS:
        with get_context("spawn").Pool(N, init_match, (name,)) as p: r = p.map(match, [f"{seed}-{i}" for i in range(deals)], chunksize=4)
        base = base or r
        with open(out, "a") as f: f.writelines(json.dumps(dict(variant=name, **x)) + "\n" for x in r)
        d = lambda g: "{:+.1f}±{:.1f}".format(*(100 * v for v in ci([g(x) - g(y) for x, y in zip(r, base)])))
        q, qc = ci([x["pts"] - y["pts"] for x, y in zip(r, base)]); w, wc = ci([(x["landlord"] + x["farmer"]) / 2 for x in r])
        print(f"{name:34s} wp {100*w:.1f}±{100*wc:.1f} | vs free {d(lambda x: (x['landlord'] + x['farmer']) / 2)} landlord {d(lambda x: x['landlord'])} farmer {d(lambda x: x['farmer'])} pts {q:+.2f}±{qc:.2f} | led {sum(x['led'] for x in r)}/{sum(x['n'] for x in r)}", flush=True)
