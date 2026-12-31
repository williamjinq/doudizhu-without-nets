# DouDizhu without a neural net

A DouDizhu (斗地主) bot that beats [DouZero](https://github.com/kwai/DouZero)-ADP and runs no neural network. It is
rules, card counting, tree search and an exact endgame solver, written in Rust by a coding agent (Claude Code) over
repeated rounds of play, review and rewrite. The idea of improving a program instead of training a network comes from
Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/).

## Results

Every deal is played twice with sides swapped, on deals never used during development. DouZero's own `GameEnv` is the
referee. ± is a 95% interval. "Points" is the average score per game, where each bomb doubles the stake.

| Opponent | Games | Win rate | Points per game | Verdict |
|---|---|---|---|---|
| DouZero-ADP (trained for points) | 10,000 | **55.7% ± 0.7** | **+0.11 ± 0.05** | wins both |
| DouZero-WP (trained for win rate) | 2,000 | 51.4% ± 1.4 | **+0.28 ± 0.10** | wins on points, win rate is a tie |
| [HyperDou](https://github.com/ysyms/HyperDou)-Net | 1,000 | 47.7% ± 1.9 | -0.23 ± 0.13 | loses narrowly |

The bot used 0.32 to 0.34 s of CPU time per move on an M1 Pro, 0.81 s at most.

### What this does not show

- **Compute is not equal.** We search for about 0.32 s per move; DouZero answers in about 0.001 s without searching.
- **It is not all hand-written.** `bot/predict.json` holds about 2,200 learned bonuses and penalties. They come from
  2,680 games the bot played against itself, never from a neural net's moves.
- **DouZero-ADP was the development opponent.** Search settings and one rule weight were chosen by looking at results
  against it. The other two opponents were only used for checks.
- **Not the strongest AI.** HyperDou is still ahead, and PerfectDou and FPDou were not tested.
- No bidding: the landlord is fixed, as in DouZero's evaluation.

## What the rules reveal

A network gives you a move. Here you can switch a rule off and see what it was worth. This is the rules-only bot against
DouZero-ADP, 3,000 games per line on the same deals (`arena/ablate.py`). The other weights were not retuned, so these
are upper estimates.

| Rule switched off | Win rate | Change |
|---|---|---|
| none | 40.0% ± 1.3 | |
| knowing which cards can still be beaten | 14.4% ± 1.2 | **-25.6** |
| respecting the partner's trick | 34.5% ± 1.4 | **-5.5** |
| fear of an enemy with few cards | 35.9% ± 1.4 | **-4.1** |
| a price on using bombs | 37.3% ± 1.4 | -2.7 |
| kickers absorbing loose cards | 37.9% ± 1.4 | -2.1 |
| valuing the lead | 38.4% ± 1.4 | -1.6 |

The habits below are counted in 800 games of the search bot against itself (`arena/behavior.py`). They show how this bot
plays, which is not proof that it is the best way to play.

### 1. Count how often you must win the lead back, not how many cards you hold

A group of cards costs one turn, minus a credit for how likely it is to win the trick. The fitted credit is 1.198, just
over 1, so a sure winner costs less than nothing: it pays for itself and helps carry a loser out. This is the rule worth
25 points.

```rust
let credit = if len > 1 { w[17] } else { [w[0], w[15], w[16]][k - 1] };   // 1.198
b.cost[..] = 1.0 - credit * b.hold(&d, (k * len) as u8);                  // hold = chance nobody beats it
```

### 2. The two farmers have different jobs

The rules know only one asymmetry: when `landlord_down` answers a partner's trick, the landlord has already passed, so
the trick is safe.

```rust
let keep = if v.me == 1 { 1.0 } else { self.hold(&d, ls) };
```

Search turns that into two clearly different styles. The farmer who plays just before the landlord is a gatekeeper and
covers the partner's small cards to deny the landlord a cheap one. The other farmer mostly lets them through.

| Partner played a single | `landlord_up` overtakes | `landlord_down` overtakes |
|---|---|---|
| 3 to 9 | **92%** (n=721) | 48% (n=73) |
| 10 to Q | **61%** (n=373) | 33% (n=79) |
| K and up | 22% (n=567) | 21% (n=254) |

The learned table agrees. When `landlord_up` overtakes the partner's single, a jump of five or more ranks gets +0.32 and
the smallest possible one gets -0.20. For `landlord_down` the signs flip, though weakly: -0.06 and +0.09.

### 3. A bomb is a finishing move

The price of a bomb grows with the turns you still need afterwards, because it doubles the loss too.

```rust
if is_bomb(m) { s -= w[18] * t.max(0.0); }   // t = turns still needed after the bomb
```

Holding a bomb that could take an enemy's trick, the bot uses it 4% of the time while every enemy has 11 or more cards,
16% at 6 to 10, and 32% at 5 or fewer.

### 4. Danger grows as 1 / cards left

```rust
let danger = w[10] + w[2] / v.left[v.last_seat].max(1) as f64;   // 0.367 + 2.41 / cards left
```

Leaving the lead to an enemy costs 0.49 turns at 20 cards, 1.6 at two and 2.8 at one. On top of that comes a separate
penalty of 7.7, scaled by its probability, for a trick the enemy could go out on.

### 5. Being able to beat a trick is not a reason to

Even without counting bombs, the landlord declines 26% of the enemy tricks it could beat, `landlord_down` 16% and
`landlord_up` 13%.

### 6. Kickers are for the card you could never get rid of

Holding 888, which single do you throw in with it? The one that is hardest to play alone. A lone 3 almost always loses
the trick, so it costs a whole turn to win the lead back; carried by the triple it costs nothing. A 2 or a joker wins
the lead by itself, so spending one as a kicker is a waste.

```rust
l.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());                     // costliest loose cards first
tot += if i < cap && *x > 0.0 { x * (1.0 - self.w[8]) } else { *x };      // carried by a triple
```

When the bot plays a triple with a single, the kicker is a 3 to 7 in 63% of cases. Over all 1,136 triples with a kicker
it is a 2 or a joker in 0.6%.

### 7. "Play your straight early" failed the test

A straight sheds five or more cards and can mostly be played only when you lead, so getting it out early sounds right.
DouZero's own estimates also said we led straights too late. We added a bonus for leading them, at four strengths. All
four made the rules-only bot worse: about 41% down to 37-38%.

Our reading, which we did not test separately: DouZero can lead the straight because it knows how to play the loose cards
left behind. Our rules did not, so the straight went out and a pile of losers stayed. **Copying one move of a stronger
player does not help if you cannot play the moves that come after it.** The final search bot decides case by case: with
the lead and a straight in hand, it plays a straight 30% of the time.

## What made it stronger

| Version | DouZero-ADP | DouZero-WP | HyperDou-Net |
|---|---|---|---|
| Hand-written rules | 40.6% | 34.4% | 30.5% |
| + guessing hidden hands, playouts, endgame solver | 50.9% | 46.2% | 40.8% |
| + tree search, learned prediction table | 54.9% | 50.1% | 46.9% |
| + table relearned on stronger games, more search | **55.7%** | **51.4%** | **47.7%** |

The second row ran on a busy machine with a wall-clock limit, so it may be a little low. Limits now use CPU time.

### Surprises along the way

Win rates here are against DouZero-ADP on development deals, usually 800 to 3,000 games, so read small gaps with care.

- **Beating yourself is not progress.** Weights tuned by self-play beat our previous version 53% of the time, then scored
  39.0% against DouZero where the old ones scored 41.6%. Sparring with DouZero directly for 25 minutes did not help
  either (39.9% against 41.2%). Rule weights stalled near 41% whatever we did; changing the structure is what moved it.
- **More compute did nothing until the playouts were good.** Early on, spending 2.5 times the time per move changed
  nothing (45.3% against 46.3%). After the playouts were fixed, more search started to pay.
- **A cheating bot was the best debugger.** We let a copy see the real hidden hands. It still won only 53%, so guessing
  the cards was not the bottleneck; the way we played the guessed games out was. Letting everyone in a playout see the
  guessed hands, plus a little randomness, took the honest bot from 46.3% to 49.1%.
- **Predicting others and choosing your own move are different jobs.** One learned table, two uses. Letting it drive every
  player inside the playouts gave the biggest late jump, 53.6% to 57.6%. An earlier table used to pick the bot's own
  candidate moves dropped it from 52.6% to 48.4%, probably because it repeated the search's own mistakes, while the
  hand-written rules gave a second opinion.
- **Imitating the search's choices made the rules worse.** Many moves are nearly equal, so copying which one was picked
  teaches mostly noise.
- **Hidden cards stay hidden.** A finer sampler for the unseen hands brought no gain. With the real hands revealed, the
  tree search went from 52% to 66%, but the moves played so far carry only part of that information.
- **Limit CPU time, not wall-clock time.** Another job on the same machine was quietly starving our bot and making it
  look weaker than it was.

## How it works

1. `policy.rs` splits a hand into groups, counts the odds that each can be beaten, and scores every legal move.
2. `search.rs` deals the unseen cards at random and keeps deals that explain what the others have played.
3. It searches a tree in which each player decides only from what that player can see, then plays the game out.
4. Near the end of a playout it switches to an exact open-hand solver.

## Run it

Needs macOS or Linux, Rust, [uv](https://docs.astral.sh/uv/), git and curl. Only macOS on Apple silicon was tested.

```bash
./setup.sh                                                              # opponents, weights, build, rule check
.venv/bin/python arena/arena.py search douzero-adp --deals 50 --seed x  # 100 games
.venv/bin/python arena/check_leak.py 5                                  # shuffling hidden cards must not change a move
.venv/bin/python arena/ablate.py
.venv/bin/python arena/behavior.py
```

The headline match is `arena.py search douzero-adp --deals 5000 --seed final-v3` and takes hours. Results can differ
slightly between runs, because the CPU-time limit cuts some searches short. Use a new seed to test a changed bot.

To relearn the table: `arena/record.py`, then `arena/learn.py`. Every match we logged is in `arena/results.jsonl`.

## License and credits

MIT, see `LICENSE`.

- `bot/src/cards.rs` and `bot/src/moves.rs` are adapted from HyperDou (MIT, see `bot/LICENSE-HyperDou`).
- DouZero (Apache-2.0) provides the referee and the main opponent. Its code and weights are downloaded, not included.
