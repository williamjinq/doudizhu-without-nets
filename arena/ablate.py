"""What is each hand-written rule worth? Switch one off, play DouZero-ADP on the same deals, compare.

  python arena/ablate.py [deals]     rules-only bot, so about 20-60 s per line
"""
import json, sys, tempfile
from pathlib import Path
import ddzbot
from arena import run

N = 19
OFF = {  # name: {weight index: value}; indices are explained above DEFAULT in bot/src/policy.rs
    "all rules on": {},
    "winning cards only cancel their own turn": {0: 1, 15: 1, 16: 1, 17: 1},
    "ignore who can beat what": {0: 0, 15: 0, 16: 0, 17: 0},
    "no fear of an enemy with few cards": {2: 0, 3: 0, 10: 0},
    "bombs are free to use": {4: 0, 18: 0},
    "partner's trick is worth nothing": {5: 0, 11: 0},
    "kickers do not absorb loose cards": {8: 0},
    "the lead is worth nothing": {1: 0},
}
if __name__ == "__main__":
    deals = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    for name, change in OFF.items():
        w = ddzbot.default_weights()
        for s in range(3):
            for i, v in change.items(): w[s * N + i] = v
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            f.write(json.dumps(w)); f.flush()
            r = run("code:" + f.name, "douzero-adp", deals, "ablate", 7)
        print(f"{name:42s} wp {r['wp']:.1f} ± {r['wp_ci']:.1f}   net {r['net']:+.2f} ± {r['net_ci']:.2f}", flush=True)
