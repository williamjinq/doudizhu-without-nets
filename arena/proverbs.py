"""Common table advice, checked on identical positions: how often does each player break it?

Positions come from the search bot's recorded games. n counts only positions where the advice applies.
"""
import collections, json
from multiprocessing import get_context
from arena import ROOT, SEATS, make

def init():
    global NET, RULES
    import torch
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    NET, RULES = make("douzero-adp"), make("code")

def is_bomb(m): return m == [20, 30] or (len(m) == 4 and m[0] == m[3])
def in_straight(cards, r): return r < 15 and any(all(x in cards for x in range(a, a + 5)) for a in range(max(3, r - 4), min(10, r) + 1))

def questions(s):
    """(advice, test that is True when a move breaks it) for every piece of advice that applies here."""
    hand, last, n = s.player_hand_cards, s.last_move, collections.Counter(s.player_hand_cards)
    seat = SEATS.index(s.player_position); left = [s.num_cards_left_dict[p] for p in SEATS]
    legal = [sorted(a) for a in s.legal_actions]; plain = [a for a in legal if a and not is_bomb(a)]
    enemy = min(left[1:]) if seat == 0 else left[0]; partner = None if seat == 0 else left[3 - seat]
    who = ("landlord", "farmer after", "farmer before")[seat]
    loose = sorted(r for r in n if n[r] == 1 and not in_straight(n, r) and r < 20)
    out = []
    ask = lambda name, broken: out.append((name, broken))
    if len(hand) in map(len, legal): return out  # can finish now
    if not last:
        if len(loose) >= 2 and len(hand) > 5:
            ask(f"lead your lowest loose single, not a higher one [{who}]", lambda m: None if len(m) != 1 or m[0] not in loose else m[0] != loose[0])
            ask("shed loose singles from below 10 before pairs", lambda m: None if loose[0] >= 10 or len(m) > 2 else len(m) == 2)
        if len(hand) > 8: ask("do not lead K, A, 2 or a joker as a single early", lambda m: None if len(m) != 1 else m[0] >= 13)
        if enemy == 1 and any(len(a) > 1 for a in plain): ask("enemy has one card: do not lead a single", lambda m: len(m) == 1)
        if enemy == 2 and any(len(a) != 2 for a in plain): ask("enemy has two cards: do not lead a pair", lambda m: len(m) == 2 and m[0] == m[1])
        if partner == 1: ask(f"partner has one card: lead a small single (below 10) [{who}]", lambda m: not (len(m) == 1 and m[0] < 10) if min(hand) < 10 else None)
        if any(len(a) in (4, 5) and max(collections.Counter(a).values()) == 3 for a in plain): ask("play a bare triple with a kicker", lambda m: None if len(set(m)) > 2 or n[m[0]] < 3 and len(m) < 3 else len(m) == 3)
    else:
        foe = seat == 0 or s.last_pid == "landlord"
        if len(last) == 1 and plain:
            up = sorted({a[0] for a in plain}); clean = [r for r in up if r in loose]
            if foe:
                if len(clean) > 1: ask(f"answer with your smallest loose single that wins [{who}]", lambda m: None if len(m) != 1 or m[0] not in clean else m[0] != clean[0])
                if clean and clean[0] <= 14 and len(hand) > 5: ask(f"a cheap loose single wins: take it [{who}]", lambda m: not m)
                if not clean and any(n[r] == 2 for r in up): ask(f"do not split a pair to win a single [{who}]", lambda m: len(m) == 1 and n[m[0]] == 2)
                if clean: ask("do not split a pair when a loose single would win", lambda m: len(m) == 1 and n[m[0]] >= 2)
                if n[20] and n[30]: ask("do not split the rocket", lambda m: m in ([20], [30]))
            elif last[0] >= 14: ask(f"never overtake your partner's A or better [{who}]", lambda m: bool(m))
            if foe and last[0] == 17 and (n[20] or n[30]) and not (n[20] and n[30]): ask("enemy plays a 2: take it with your joker", lambda m: not m)
        if len(last) == 2 and last[0] == last[1] and foe and plain and len(hand) > 5: ask(f"you can win the pair: take it [{who}]", lambda m: not m)
        if foe and any(map(is_bomb, legal)) and enemy <= 2: ask("enemy has one or two cards: bomb", lambda m: not (is_bomb(m)) if not plain else None)
    return out

def one(line):
    from douzero.env.game import GameEnv
    hands, bottom, moves = json.loads(line); it = iter(moves); out = []
    class Replay:
        def act(self, s):
            m = sorted(next(it)); q = questions(s) if len(s.legal_actions) > 1 else []
            if q:
                r, d = sorted(RULES.act(s)), sorted(NET.act(s))
                out.extend((name, f(r), f(m), f(d)) for name, f in q)
            return m
    e = GameEnv({p: Replay() for p in SEATS})
    e.card_play_init(dict(zip(SEATS, map(sorted, hands)), three_landlord_cards=sorted(bottom)))
    while not e.game_over: e.step()
    return out

if __name__ == "__main__":
    with get_context("spawn").Pool(7, init) as p:
        rows = sum(p.map(one, open(ROOT / "data/g2.jsonl").readlines(), chunksize=8), [])
    t = collections.defaultdict(list)
    for r in rows: t[r[0]].append(r[1:])
    print(f"{'advice':70s} {'broken by: rules':>18s} {'search':>14s} {'DouZero-ADP':>14s}")
    for k, v in sorted(t.items(), key=lambda x: x[0]):
        f = lambda i: (lambda a: f"{100*sum(a)/len(a):4.0f}% ({len(a)})" if a else "-")([x[i] for x in v if x[i] is not None])
        print(f"{k:70s} {f(0):>18s} {f(1):>14s} {f(2):>14s}")
