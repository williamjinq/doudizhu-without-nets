"""Swap the two hidden hands' cards at random mid-game: the search bot's move must not change."""
import copy, random, sys
import arena
from arena import *
bot = make("search:ms=100000,worlds=128"); n = 0  # no clock, so runs are repeatable
class Probe:
    def act(self, s):
        global n
        random.seed(n); a = bot.act(s)
        t = copy.deepcopy(s); others = [p for p in SEATS if p != s.player_position]
        pool = t.other_hand_cards[:]; random.Random(n + 1).shuffle(pool)
        k = s.num_cards_left_dict[others[0]]
        t.all_handcards = {s.player_position: s.player_hand_cards, others[0]: sorted(pool[:k]), others[1]: sorted(pool[k:])}
        t.other_hand_cards = pool
        random.seed(n); assert bot.act(t) == a, "move depends on hidden cards"
        n += 1; return a
    def new_game(self, d): bot.new_game(d)
arena.PA = arena.PB = Probe()
for i in range(int(sys.argv[1])): arena.one(f"leak-{i}")
print("no leak across", n, "decisions")
