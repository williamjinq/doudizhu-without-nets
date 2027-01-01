# We beat DouZero without a neural net

English | [中文](README.zh-CN.md)

It started with a question, inspired by the blog post
[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/), which argues that a coding agent, rewriting a program over and over, can replace a trained network. So: could plain code beat
the AI everyone measures against in DouDizhu (斗地主), China's three-player card game of one landlord against two farmers?

The first version won 41% of its games against [DouZero](https://github.com/kwai/DouZero). The last one won 56% of
10,000. This is what happened in between, and what the code can tell you about the game that a network can't.

| Opponent | Games | Win rate | Points per game | |
|---|---|---|---|---|
| DouZero-ADP (trained for points) | 10,000 | **55.7% ± 0.7** | **+0.11 ± 0.05** | wins both |
| DouZero-WP (trained for win rate) | 2,000 | 51.4% ± 1.4 | **+0.28 ± 0.10** | wins on points, win rate is a tie |
| [HyperDou](https://github.com/ysyms/HyperDou)-Net | 1,000 | 47.7% ± 1.9 | -0.23 ± 0.13 | still loses narrowly |

Every deal is played twice with sides swapped, on deals never used in development, with DouZero's own `GameEnv` as
referee. ± is a 95% interval; each bomb doubles the points.

**Before you quote this:**

- **We think longer.** About 0.32 s of CPU per move, against 0.001 s for DouZero, which does not search.
- **Not every number is hand-written.** `bot/predict.json` holds about 2,200 bonuses and penalties learned from 2,680 of
  the bot's own games. No neural net's moves were used.
- **DouZero-ADP was our development opponent.** Search settings and one rule weight were chosen by results against it.
  The other two were only used for checks.
- **This is not the strongest AI.** HyperDou is ahead, and PerfectDou and FPDou were not tested. There is no bidding: the
  landlord is fixed, as in DouZero's evaluation.

## The story

### 41%: the rules hit a wall

Version one was what a careful player would write down. Split the hand into groups, count the cards, work out who can
still beat what, respect your partner, don't waste bombs. It took 0.04 ms per move and won 40.6%.

Then we tuned it, and learned the first lesson: **beating yourself is not progress.** Weights found by self-play beat the
old version 53% of the time, then dropped from 41.6% to 39.0% against DouZero. Twenty-five minutes of sparring with
DouZero itself did no better. The numbers were fine. The structure was the problem.

### 51%: the cheating bot

So the bot learned to imagine. Guess the hidden hands, play each candidate move out to the end, pick the best. That gave
about 46%, and then more thinking time bought nothing.

Was it guessing the cards badly? We built a cheater that could see everyone's real hand. **It still won only 49%.** Even
with perfect information it played badly, so the guesses were not the problem; the imagined games were. Everyone in them
played too stiffly. We let the imagined players see the guessed cards and wobble a little, and the honest bot reached 49%,
then 50.9% in a 5,000-game test. A tie.

### 55%: the table we threw away

Next came a proper tree search, where every player decides only from what that player could see. We also had the bot learn
a table from its own games: which moves had paid off. With it shortlisting our moves and guessing the hidden cards, the
win rate fell from 52.6% to 48.4%. We deleted it.

Then we saw the mistake. We had been asking a table to tell us what to play, when what the bot lacked was a feel for what
others would play. So we taught a new one to predict moves instead, and kept it away from our own choices. Guessing cards
and reading the other seats, it helped a little. Playing everyone in the imagined games, it took us **from 53.6% to
57.6%** on development deals, the biggest late jump in the project. Knowing what others will do and knowing what you should do turned
out to be different skills.

### 56%: the second half of the win

On fresh deals that version won 54.9% of its games, but its points were dead even. More wins, bigger losses. We had said
beforehand that both had to be positive, so it did not count. The bot recorded new games with its stronger self, relearned
the table, cared more about points and searched deeper. Ten thousand fresh games later: 55.7%, and +0.11 points.

| Version, final test | DouZero-ADP | DouZero-WP | HyperDou-Net |
|---|---|---|---|
| Hand-written rules | 40.6% | 34.4% | 30.5% |
| + imagined games, endgame solver | 50.9% | 46.2% | 40.8% |
| + tree search, prediction table | 54.9% | 50.1% | 46.9% |
| + relearned table, deeper search | **55.7%** | **51.4%** | **47.7%** |

One trap on the way: the 50.9% test limited wall-clock time while another program was hogging the machine, so the bot was
quietly thinking less. It may be a little low. Limits now count CPU time.

## What the code knows about DouDizhu

A network gives you a move. Code lets you ask why, and even switch a reason off to see what it was worth. Here is the
rules-only bot with one idea removed at a time, 3,000 games each (`arena/ablate.py`). Nothing else was retuned, so read
these as upper estimates.

| Remove this idea | Win rate | Change |
|---|---|---|
| nothing | 40.0% | |
| knowing which cards can still be beaten | 14.4% | **-25.6** |
| respecting the partner's trick | 34.5% | **-5.5** |
| fear of an enemy with few cards | 35.9% | **-4.1** |
| a price on using bombs | 37.3% | -2.7 |
| throwing loose cards in with triples | 37.9% | -2.1 |
| valuing the lead | 38.4% | -1.6 |

The habits below come from 800 games of the search bot against itself (`arena/behavior.py`). They show how a bot that
beats DouZero plays, not proof of the best way to play.

### We made the winner follow common advice

Most of what the bot taught itself, regular players already know. So we looked for table advice it keeps breaking, forced it
to obey, and replayed the same deals against DouZero-ADP: 3,000 games per row, `arena/obey.py`. The bot thinks for a fixed,
smaller amount here, so its free win rate is 54.1%, not 55.7%.

| Forced to obey | Win rate change | As landlord | As farmers |
|---|---|---|---|
| Don't split a pair to win a single | **-3.2 ± 1.1** | -4.2 ± 1.5 | -2.2 ± 1.5 |
| If you can win a pair, win it | **-1.8 ± 0.9** | -2.7 ± 1.2 | -0.9 ± 1.4 |
| Answer with your smallest loose single that wins | -0.1 ± 0.6 | +0.1 ± 0.5 | -0.3 ± 1.0 |
| Lead your lowest loose single, not a higher one | -0.0 ± 1.2 | +0.3 ± 1.4 | -0.4 ± 1.9 |
| All four | **-4.3 ± 1.4** | -5.5 ± 2.0 | -3.1 ± 2.1 |

**Protecting your pairs is the expensive habit.** When only a split pair (or a bomb) can win the trick, the bot splits 61% of
the time (n=947). It is not a last resort: with 11 or more cards left in the closest enemy's hand it still splits 63%. Nor is
it only about 2s, which are 39% of the splits. Holding 5 6 6 7 7 8 8 9 10 J J Q K K A A and a 4, facing a single 4, it broke the
jacks. Our reading is that a tidy hand is worth less than the lead, but the experiment shows the price, not the reason.

**It lets pairs go, too.** It passes on 23% of the enemy pairs it could beat without a bomb (n=1,958), and doing so pays.

**Which small single goes first hardly matters.** The bot ignores "lowest first" 63% of the time (n=1,065), yet obeying costs nothing
we can measure. One good theory is that a higher lead stops the landlord from slipping out a low card. We tested the farmer
just before the landlord alone: -0.7 ± 1.3 in farmer games. That leans the right way but is well within noise.

### Don't count your cards, count the leads you still have to win

Beginners look at how many cards are left. The code asks how many times it must win the lead back. Every group costs one
turn, minus a credit if it will probably take the trick:

```rust
let credit = if len > 1 { w[17] } else { [w[0], w[15], w[16]][k - 1] };   // 1.198
b.cost[..] = 1.0 - credit * b.hold(&d, (k * len) as u8);                  // hold = chance nobody beats it
```

Self-play settled on a credit of 1.198, just over 1. A sure winner costs less than nothing: it pays for itself and helps
carry a loser out. Remove this and the bot falls apart, from 40% to 14%.

### One farmer guards the door, the other leaves it open

This is our favourite, because nobody wrote it down. The rules contain one small fact: when `landlord_down` answers a
partner's card, the landlord has already passed.

```rust
let keep = if v.me == 1 { 1.0 } else { self.hold(&d, ls) };
```

Out of that, search grew two different jobs. The farmer sitting just before the landlord covers the partner's small cards,
so the landlord never gets a cheap one. The other farmer mostly lets them through.

| Partner plays a single | Farmer before the landlord overtakes | Farmer after the landlord overtakes |
|---|---|---|
| 3 to 9 | **92%** (n=721) | 48% (n=73) |
| 10 to Q | **61%** (n=373) | 33% (n=79) |
| K and up | 22% (n=567) | 21% (n=254) |

The doorkeeper doesn't nudge, either. The learned table gives it +0.32 for jumping five or more ranks over its partner and
-0.20 for the smallest step up.

### A bomb is for finishing

A bomb doubles the stakes, including the ones you lose. So its price grows with the work still left afterwards:

```rust
if is_bomb(m) { s -= w[18] * t.max(0.0); }   // t = turns still needed after the bomb
```

With a bomb that could take the trick, the bot uses it 4% of the time while every enemy holds 11 or more cards, 16% at 6
to 10, and 32% at 5 or fewer.

### Danger is one over cards left

```rust
let danger = w[10] + w[2] / v.left[v.last_seat].max(1) as f64;   // 0.367 + 2.41 / cards left
```

Giving the lead to an enemy with 20 cards costs half a turn. With two cards it costs 1.6, with one 2.8.

### You can beat it. That doesn't mean you should

Bombs aside, the landlord lets 26% of the enemy tricks it could beat go by. The farmers let 16% and 13% go.

### Triples are garbage trucks

Holding 888, which single goes along? The one you could never get rid of alone. A lone 3 costs a whole turn; riding with
the triple it is free. A 2 or a joker wins the lead by itself, so throwing it in is a waste.

```rust
l.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());                     // costliest loose cards first
tot += if i < cap && *x > 0.0 { x * (1.0 - self.w[8]) } else { *x };      // carried by a triple
```

With a triple and a single, the kicker is a 3 to 7 in 63% of cases. Across 1,136 triples it was a 2 or a joker 0.6% of the
time.

### When do you play your straight?

While we were still losing, we checked our moves against DouZero's estimates. It kept saying: lead the straight, you are
too slow. So we paid the rules bot extra for leading straights. It got worse at all four strengths we tried, from about
41% to 37-38%. **Copying one move of a stronger player doesn't help if you can't play the moves that follow.**

Then we became the stronger player, and still disagreed. Holding the lead and a straight (`arena/straights.py`, n=2,518),
DouZero leads it 57% of the time and our search bot 27%. Is DouZero too eager, or do we have a blind spot? We forced the
search bot to follow different policies and replayed the same deals against DouZero-ADP, 3,000 games per row:

| Policy | Win rate change | As landlord | As farmers |
|---|---|---|---|
| Always lead the straight | **-6.4 ± 1.5** | -10.3 ± 2.1 | -2.5 ± 2.0 |
| Never lead it | **-7.1 ± 1.4** | -6.3 ± 1.9 | -7.9 ± 2.0 |
| Lead it exactly when DouZero would | **-1.7 ± 1.2** | -3.2 ± 1.6 | -0.1 ± 1.7 |
| Make the search look harder at straights | -0.4 ± 1.3 | -0.1 ± 1.9 | -0.7 ± 1.8 |

(Moves that already win for certain were exempt.) The last row is the blind-spot test: we raised straights to the same standing
as the rules' favourite move, and nothing measurable was gained. So for this bot DouZero's timing is too eager, mostly as
landlord. That does not prove it is wrong for DouZero, which plays the rest of the hand differently.

So when is it right? We took 2,265 recorded positions and played both choices out eight times each with the real hands:

| Situation | Leading the straight, in win rate |
|---|---|
| 18 to 20 cards in hand | **-4.5 ± 1.8** |
| 15 to 17 | **-2.8 ± 2.1** |
| 10 to 14 | -0.7 ± 2.4 |
| 9 or fewer | **+9.2 ± 8.0** |
| It leaves at most one lone card | **+5.0 ± 4.1** |
| It leaves five or more lone cards | **-4.7 ± 2.0** |
| It takes cards from three or more pairs or triples | **-6.6 ± 2.2** |

**The surprise: a straight nobody can beat is one to keep.** You might think a safe straight can go first. With 18 or more cards
it cost 6.3 ± 3.7 to lead one; with 9 or fewer it gained 19.6 ± 9.0 (n=93). Our reading: it can't be beaten later either, so
it is worth most as a guaranteed way back to the lead. We looked at about 40 groups and our own bot played the hands out, so
trust the trend over any single row.

We tried to boil this down to a rule: lead it with 9 or fewer cards, or if it leaves at most one lone card, otherwise hold. On
3,000 fresh games that rule **lost 2.3 ± 1.2** against letting the bot think. The trend is real, but a two-line rule is not a
substitute for reading the hand.

## How it works

1. `policy.rs` splits a hand into groups, counts the odds that each can be beaten, and scores every legal move.
2. `search.rs` deals the unseen cards at random and keeps the deals that explain what the others have played.
3. It searches a tree in which each player decides only from what that player can see, then plays the game out.
4. Near the end of an imagined game it switches to an exact open-hand solver.

The real hidden cards never reach the bot. `arena/check_leak.py` shuffles them and checks that no move changes.

## Play with it

Needs macOS or Linux, Rust, [uv](https://docs.astral.sh/uv/), git and curl. Only macOS on Apple silicon was tested.

```bash
./setup.sh                                                              # opponents, weights, build, rule check
.venv/bin/python arena/arena.py search douzero-adp --deals 50 --seed x  # 100 games
.venv/bin/python arena/ablate.py                                        # switch ideas off
.venv/bin/python arena/behavior.py                                      # count habits
WORKERS=12 .venv/bin/python arena/obey.py 1500 obey1 obey.jsonl        # force common advice (100 min on 12 cores)
.venv/bin/python arena/when_straight.py match 1500 str1 match.jsonl     # force straight policies
.venv/bin/python arena/when_straight.py fork 8 fork.jsonl               # play both choices out
.venv/bin/python arena/when_report.py fork.jsonl                        # ...and summarise
```

The headline match is `arena.py search douzero-adp --deals 5000 --seed final-v3` and takes hours. Results can differ
slightly between runs, because the CPU-time limit cuts some searches short. If you change the bot, test it on a new seed.
To relearn the table, run `arena/record.py`, then `arena/learn.py`. Every match we logged is in `arena/results.jsonl`.

## Credits

The code was written by a coding agent, Claude Code. MIT, see `LICENSE`. `bot/src/cards.rs` and `bot/src/moves.rs` are
adapted from HyperDou (MIT, see `bot/LICENSE-HyperDou`). DouZero (Apache-2.0) provides the referee and the main opponent;
its code and weights are downloaded, not included.
