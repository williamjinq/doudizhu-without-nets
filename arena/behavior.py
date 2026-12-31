"""How does the strong bot actually play? Counts habits in its 800 recorded search-vs-search games."""
import collections, json
from arena import ROOT
import ddzbot

c = collections.Counter()
def rate(text, key): print(f"{text:66s} {100 * c[key, 1] / max(1, c[key, 0]):5.1f}%  (n={c[key, 0]})")
def note(key, yes): c[key, 0] += 1; c[key, 1] += bool(yes)
def bomb(m): return sorted(m) == [20, 30] or (len(m) == 4 and len(set(m)) == 1)
def straight(m): return len(m) >= 5 and len(set(m)) == len(m)
def height(r): return "3-9" if r <= 9 else "10-Q" if r <= 12 else "K and up"

for line in open(ROOT / "data/g2.jsonl"):
    hands, _, moves = json.loads(line)
    last, owner = [], 0
    for i, m in enumerate(moves):
        s = i % 3; hand = hands[s]
        if owner == s: last = []
        legal = [a for a in ddzbot.legal_moves(hand, last) if len(a)]
        plain = [a for a in legal if not bomb(a)]
        enemy_left = len(hands[0]) if s else min(len(hands[1]), len(hands[2]))
        if not last:
            if any(straight(a) for a in legal): note("straight", straight(m))
            if len(m) == 1: note(("low", s), m[0] == min(hand))
        else:
            enemy = s == 0 or owner == 0
            if plain and enemy: note(("decline", s), not m)
            if plain and not enemy and len(last) == 1: note(("over", s, height(last[0])), m)
            if enemy and any(bomb(a) for a in legal): note(("bomb", "1-5" if enemy_left <= 5 else "6-10" if enemy_left <= 10 else "11+"), bomb(m))
        if len(m) in (4, 5) and len(set(m)) == 2 and not bomb(m):
            k = next(x for x in m if m.count(x) < 3)
            note("kicker", k >= 17)
            if len(m) == 4: note("small kicker", k <= 7)
        for x in m: hand.remove(x)
        if m: last, owner = m, s

for h in ("3-9", "10-Q", "K and up"):
    rate(f"landlord_up   overtakes partner's single {h}", ("over", 2, h))
    rate(f"landlord_down overtakes partner's single {h}", ("over", 1, h))
for b in ("11+", "6-10", "1-5"): rate(f"bombs an enemy trick when the closest enemy has {b} cards", ("bomb", b))
for s, n in enumerate(("landlord", "landlord_down", "landlord_up")): rate(f"{n} passes on an enemy trick it could beat without a bomb", ("decline", s))
for s, n in enumerate(("landlord", "landlord_down", "landlord_up")): rate(f"{n} leading a single: it is the lowest card in hand", ("low", s))
rate("leads a straight when it has one", "straight")
rate("triple's kicker is a 2 or a joker", "kicker")
rate("triple with a single: the kicker is 3 to 7", "small kicker")
