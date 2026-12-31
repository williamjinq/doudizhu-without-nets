"""Learn to predict moves from our own search games: python arena/learn.py GAMES OUT [l2]"""
import json, sys
import ddzbot
g = [tuple(json.loads(l)) for l in open(sys.argv[1])]
l2 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
w, a, b = ddzbot.learn(ddzbot.default_weights(), g, 0.5, l2, 12, 0.02)
print(len(g), "games, l2", l2, "| held-out log-chance %.3f -> %.3f" % (a, b))
json.dump([round(x, 4) for x in w], open(sys.argv[2], "w"))
