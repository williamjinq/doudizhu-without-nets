"""Our Rust move generator must agree with DouZero's official one on random positions."""
import random, sys
from arena import DECK, ROOT  # noqa: sets sys.path
import ddzbot
from douzero.env.game import GameEnv

class Probe:
    n = 0
    def act(self, s):
        ours = sorted(ddzbot.legal_moves(s.player_hand_cards, s.last_move))
        ref = sorted({tuple(m) for m in s.legal_actions})
        assert sorted({tuple(m) for m in ours}) == ref, (s.player_hand_cards, s.last_move)
        Probe.n += 1
        return list(random.choice(ref))

random.seed(7)
for _ in range(int(sys.argv[1])):
    d = DECK[:]; random.shuffle(d); p = Probe()
    e = GameEnv(dict(landlord=p, landlord_up=p, landlord_down=p))
    e.card_play_init(dict(landlord=sorted(d[:20]), landlord_down=sorted(d[20:37]), landlord_up=sorted(d[37:]), three_landlord_cards=d[17:20]))
    while not e.game_over: e.step()
print("rules agree on", Probe.n, "positions")
