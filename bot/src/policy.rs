//! Pure-code DouDizhu policy: hand splitting + card-counting odds + hand-written move rules.
//! No neural network. Input is public information only (see `View`).
use crate::cards::*;
use crate::moves::*;
use std::collections::HashMap;

/// Number of tunable weights per seat. 0-11 were fitted by self-play (arena/tune.py), 15-17 copy weight 0, 12-14 are unused,
/// and 18 was picked by hand while testing against DouZero-ADP.
pub const NP: usize = 19;
// 0 credit for a single that is likely to win the trick
// 1 value of holding the lead
// 2 danger of leaving the lead to an enemy, scaled by 1/cards left
// 3 penalty when an enemy may go out on this trick
// 4 extra value of keeping a bomb
// 5 share of lead value when the partner holds the trick
// 6 how often an enemy that can beat a move does so
// 7 same, for bombs
// 8 how much of a loose card's cost a kicker slot absorbs
// 9 bonus when the partner may go out on this trick
// 10 fixed cost of leaving the lead to an enemy
// 11 fixed cost of overtaking the partner
// 12 cost of each card still in hand
// 13 extra value of the partner's trick when the partner is nearly out
// 14 extra value of the lead when I am nearly out
// 15 like 0, for pairs
// 16 like 0, for triples
// 17 like 0, for chains
// 18 cost of bombing, per turn I would still need afterwards
/// One row per seat: landlord, landlord_down, landlord_up.
pub const DEFAULT: [f64; 3 * NP] = [
    1.198, 0.58, 2.41, 7.748, 1.141, 0.916, 0.44, 0.208, 1.281, 4.126, 0.367, 0.296, 0.0, 0.0, 0.0, 1.198, 1.198, 1.198, 1.0,
    1.198, 0.58, 2.41, 7.748, 1.141, 0.916, 0.44, 0.208, 1.281, 4.126, 0.367, 0.296, 0.0, 0.0, 0.0, 1.198, 1.198, 1.198, 1.0,
    1.198, 0.58, 2.41, 7.748, 1.141, 0.916, 0.44, 0.208, 1.281, 4.126, 0.367, 0.296, 0.0, 0.0, 0.0, 1.198, 1.198, 1.198, 1.0,
];

/// Seats: 0 landlord, 1 landlord_down (acts after 0), 2 landlord_up (acts after 1).
pub struct View {
    pub me: usize,
    pub hand: CardCounts,
    /// Every card not in my hand and not played: the two other hands pooled.
    pub pool: CardCounts,
    pub left: [u8; 3],
    pub last: CardCounts,
    pub last_seat: usize,
    /// Unplayed bottom cards, publicly known to sit in the landlord's hand.
    pub bottom: CardCounts,
    /// Set only inside playouts, where every hand is already a guess: lets the policy see that guess.
    pub open: Option<[CardCounts; 3]>,
}

const fn binomials() -> [[f64; 40]; 40] {
    let mut c = [[0.0; 40]; 40];
    let mut n = 0;
    while n < 40 {
        c[n][0] = 1.0;
        let mut k = 1;
        while k <= n { c[n][k] = c[n - 1][k - 1] + c[n - 1][k]; k += 1; }
        n += 1;
    }
    c
}
static BINOM: [[f64; 40]; 40] = binomials();

/// Chance of drawing at least k of `good` cards when taking `draw` out of `pool`.
fn at_least(pool: u32, good: u32, draw: u32, k: u32) -> f64 {
    if k == 0 { return 1.0; }
    if good < k || draw < k { return 0.0; }
    let c = |n: u32, r: u32| BINOM[n as usize][r as usize];
    ((k..=good.min(draw)).map(|x| c(good, x) * c(pool - good, draw - x)).sum::<f64>() / c(pool, draw)).min(1.0)
}

#[derive(Default, Clone, Copy)]
pub struct Mix(u64);
impl std::hash::Hasher for Mix {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, b: &[u8]) { for x in b { self.write_u64(*x as u64); } }
    fn write_u64(&mut self, x: u64) { let y = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15); self.0 = y ^ (y >> 29); }
    fn write_usize(&mut self, x: usize) { self.write_u64(x as u64); }
}
pub type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Mix>>;
/// Four bits per rank.
pub fn pack(h: &CardCounts) -> u64 { h.iter().fold(0, |a, &c| a << 4 | c as u64) }

struct Odds {
    /// beat[seat][k-1][len][rank]: chance the seat holds k copies of `len` consecutive ranks starting above rank.
    beat: Vec<f64>,
    bomb: [[f64; 16]; 3],
    left: [u8; 3],
    /// Open hands only: bit st of [seat][k-1][len] is set when the seat holds that chain starting at st.
    open: Option<[[[u16; 13]; 3]; 3]>,
}
impl Odds {
    fn new(v: &View) -> Self {
        if let Some(h) = &v.open { return Self::known(v, h); }
        let mut o = Odds { beat: vec![0.0; 3 * 3 * 13 * 16], bomb: [[0.0; 16]; 3], left: v.left, open: None };
        let known = total_cards(&v.bottom) as u32;
        let pool_n = total_cards(&v.pool) as u32;
        for s in 0..3 {
            if s == v.me { continue; }
            // Bottom cards only pin down anything when the landlord is somebody else.
            let (kn, is_l) = if v.me == 0 { (0, false) } else { (known, s == 0) };
            let draw = v.left[s] as u32 - if is_l { kn } else { 0 };
            let mut p = [[0.0f64; 5]; 15];
            for r in 0..15 {
                let b = if v.me == 0 { 0 } else { v.bottom[r] as u32 };
                let have = if is_l { b } else { 0 };
                for k in 1..=4u32 {
                    p[r][k as usize] = at_least(pool_n - kn, v.pool[r] as u32 - b, draw, k.saturating_sub(have));
                }
            }
            for k in 1..=3usize {
                for len in 1..=12usize {
                    let top = if len == 1 { 15 } else { 12 };
                    let mut none = 1.0;
                    for st in (0..15).rev() {
                        // table entry `rank` = chance of something starting strictly above rank
                        o.beat[Self::ix(s, k, len, st)] = 1.0 - none;
                        if st + len <= top {
                            let q: f64 = (st..st + len).map(|r| p[r][k]).product();
                            none *= 1.0 - q;
                        }
                    }
                }
            }
            let rocket = if v.pool[13] == 1 && v.pool[14] == 1 { p[13][1] * p[14][1] } else { 0.0 };
            let mut none = 1.0 - rocket;
            for r in (0..13).rev() {
                o.bomb[s][r + 1] = 1.0 - none;
                none *= 1.0 - p[r][4];
            }
            o.bomb[s][0] = 1.0 - none; // index 0: any bomb at all
        }
        o
    }
    /// Same tables when every hand is known: plain yes/no, answered with bit masks.
    fn known(v: &View, h: &[CardCounts; 3]) -> Self {
        let mut o = Odds { beat: Vec::new(), bomb: [[0.0; 16]; 3], left: v.left, open: None };
        let mut m = [[[0u16; 13]; 3]; 3];
        for s in 0..3 {
            if s == v.me { continue; }
            for k in 0..3 {
                let mut a = 0u16;
                for r in 0..15 { a |= ((h[s][r] as usize > k) as u16) << r; }
                m[s][k][1] = a;
                let a = a & 0xFFF; // 2 and jokers never join chains
                let mut c = a;
                for len in 2..=12 { c &= a >> (len - 1); if c == 0 { break; } m[s][k][len] = c; }
            }
            let mut any = h[s][13] == 1 && h[s][14] == 1;
            for r in (0..13).rev() {
                o.bomb[s][r + 1] = any as u8 as f64;
                any |= h[s][r] == 4;
            }
            o.bomb[s][0] = any as u8 as f64;
        }
        o.open = Some(m);
        o
    }
    #[inline]
    fn ix(s: usize, k: usize, len: usize, r: usize) -> usize { ((s * 3 + k - 1) * 13 + len) * 16 + r }

    /// (chance to beat with the same type, chance to beat with a bomb)
    fn beats(&self, s: usize, d: &DetectedMove, size: u8) -> (f64, f64) {
        use MoveType::*;
        let n = self.left[s];
        let bomb = |i: usize| if n >= 4 || (n >= 2 && self.bomb[s][13] > 0.0) { self.bomb[s][i] } else { 0.0 };
        let k = match d.move_type {
            KingBomb | Pass | Invalid => return (0.0, 0.0),
            Bomb => return (0.0, bomb(d.rank + 1)),
            Single | Straight => 1,
            Pair | PairStraight => 2,
            Four2 | Four22 => return (0.0, bomb(0)),
            _ => 3,
        };
        let same = if n < size { 0.0 } else if let Some(m) = &self.open {
            ((m[s][k - 1][d.chain_len.max(1)] as u32) >> (d.rank + 1) != 0) as u8 as f64
        } else { self.beat[Self::ix(s, k, d.chain_len.max(1), d.rank)] };
        (same, bomb(0))
    }
}

/// Yes/no conditions about a move. Each one that holds adds a learned bonus or penalty to the rule score.
/// Used to predict what other players do, not to pick our own moves. Learned from our own search games
/// (arena/learn.py); the table follows the 3 * NP rule weights.
const GROUPS: [usize; 11] = [45, 180, 75, 90, 90, 21, 24, 75, 30, 24, 80];
pub const NF: usize = 734;
const fn start(g: usize) -> usize { let (mut i, mut a) = (0, 0); while i < g { a += GROUPS[i]; i += 1; } a }
const START: [usize; 11] = [start(0), start(1), start(2), start(3), start(4), start(5), start(6), start(7), start(8), start(9), start(10)];
fn left_bucket(n: u8) -> usize { match n { 0 | 1 => 0, 2 => 1, 3 | 4 => 2, 5..=7 => 3, 8..=11 => 4, _ => 5 } }

fn features(v: &View, m: &CardCounts, d: &DetectedMove, rest: &CardCounts, hold: f64, turns: f64, out: &mut Vec<u16>) {
    use MoveType::*;
    let mut on = |g: usize, i: usize| { debug_assert!(i < GROUPS[g]); out.push((START[g] + i) as u16) };
    let leading = total_cards(&v.last) == 0;
    // 0 leading, 1 answering the next seat's trick, 2 answering the previous seat's
    let ctx = if leading { 0 } else if v.last_seat == (v.me + 1) % 3 { 1 } else { 2 };
    let t = d.move_type as usize;
    let family = match d.move_type { Single => 0, Pair => 1, Triple | Triple1 | Triple2 => 2, Straight | PairStraight | Airplane | Airplane1 | Airplane2 => 3, _ => 4 };
    let turn_bucket = ((turns.clamp(-1.0, 5.9) + 1.0) as usize).min(6);
    on(0, ctx * 15 + t);
    if family < 4 { on(1, (ctx * 4 + family) * 15 + d.rank); }
    for r in 0..15 { on(2, r * 5 + rest[r] as usize); }
    let (a, b) = if v.me == 0 { (v.left[1].min(v.left[2]), v.left[1].max(v.left[2])) } else { (v.left[0], v.left[3 - v.me]) };
    on(3, left_bucket(a) * 15 + t);
    on(4, left_bucket(b) * 15 + t);
    on(5, total_cards(rest) as usize);
    on(6, ctx * 8 + turn_bucket);
    if t != 0 { on(7, (ctx * 5 + family) * 5 + (hold * 4.99) as usize); }
    if matches!(d.move_type, Triple1 | Triple2 | Airplane1 | Airplane2 | Four2 | Four22) {
        for r in 0..15 { if m[r] > 0 && !(r >= d.rank && r < d.rank + d.chain_len.max(1)) { on(8, (m[r] > 1) as usize * 15 + r); } }
    }
    if !leading && family < 2 {
        let last = detect_legal(&v.last);
        if last.move_type == d.move_type {
            let gap = match d.rank - last.rank { 1 => 0, 2 => 1, 3 | 4 => 2, _ => 3 };
            on(9, (ctx * 2 + family) * 4 + gap);
        }
    }
    if family < 4 {
        let above: u8 = v.pool[(d.rank + 1).min(15)..].iter().sum();
        let q = match above { 0 => 0, 1 => 1, 2 => 2, 3 | 4 => 3, 5..=8 => 4, _ => 5 };
        on(10, (ctx * 4 + family) * 6 + q);
    } else if is_bomb(m) { on(10, 72 + turn_bucket); }
}

struct Brain<'a> {
    v: &'a View,
    w: &'a [f64],
    table: &'a [f64],
    keep: bool,
    feats: Vec<u16>,
    o: Odds,
    memo: FastMap<u64, f64>,
    sure: FastMap<u64, bool>,
    /// group cost by [k-1][len][rank]
    cost: Vec<f64>,
    bomb_cost: [f64; 15],
}

impl<'a> Brain<'a> {
    fn new(v: &'a View, all: &'a [f64]) -> Self {
        let w = &all[v.me * NP..(v.me + 1) * NP];
        let table = if all.len() > 3 * NP { &all[3 * NP + v.me * NF..3 * NP + (v.me + 1) * NF] } else { &[] };
        let o = Odds::new(v);
        let mut b = Brain { v, w, table, keep: false, feats: Vec::new(), o, memo: FastMap::default(), sure: FastMap::default(), cost: vec![0.0; 3 * 13 * 16], bomb_cost: [0.0; 15] };
        use MoveType::*;
        for k in 1..=3usize {
            for len in 1..=12usize {
                for r in 0..15usize {
                    // only groups I can form are ever priced
                    if r + len > 15 || (r..r + len).any(|i| (v.hand[i] as usize) < k) { continue; }
                    let t = match (k, len) { (1, 1) => Single, (2, 1) => Pair, (3, 1) => Triple, (1, _) => Straight, (2, _) => PairStraight, _ => Airplane };
                    let d = DetectedMove { move_type: t, rank: r, chain_len: len };
                    let credit = if len > 1 { w[17] } else { [w[0], w[15], w[16]][k - 1] };
                    b.cost[((k - 1) * 13 + len) * 16 + r] = 1.0 - credit * b.hold(&d, (k * len) as u8);
                }
            }
        }
        for r in 0..15 {
            let t = if r >= 13 { KingBomb } else { Bomb };
            let d = DetectedMove { move_type: t, rank: r, chain_len: 1 };
            b.bomb_cost[r] = 1.0 - w[0] * b.hold(&d, 4) - w[4];
        }
        b
    }
    fn is_enemy(&self, s: usize) -> bool { s != self.v.me && (self.v.me == 0 || s == 0) }

    /// Chance that no enemy takes the trick away from this move.
    fn hold(&self, d: &DetectedMove, size: u8) -> f64 {
        (0..3).filter(|&s| self.is_enemy(s)).map(|s| {
            let (a, b) = self.o.beats(s, d, size);
            (1.0 - self.w[6] * a) * (1.0 - self.w[7] * b)
        }).product()
    }
    fn unbeatable(&self, d: &DetectedMove, size: u8) -> bool {
        (0..3).filter(|&s| self.is_enemy(s)).all(|s| { let (a, b) = self.o.beats(s, d, size); a <= 1e-12 && b <= 1e-12 })
    }

    /// Estimated number of times I still need to be given the lead. Lower is better.
    fn turns(&mut self, h: &CardCounts) -> f64 {
        if let Some(&x) = self.memo.get(&pack(h)) { return x; }
        let mut best = f64::MAX;
        let mut work = *h;
        self.split(&mut work, 0, 0.0, &mut Vec::new(), &mut best);
        self.memo.insert(pack(h), best);
        best
    }
    /// Try every set of chains, then price what is left rank by rank.
    fn split(&self, h: &mut CardCounts, from: usize, acc: f64, slots: &mut Vec<usize>, best: &mut f64) {
        let leaf = acc + self.rest_cost(h, slots);
        if leaf < *best { *best = leaf; }
        let mut has = [0u32; 3];
        for r in 0..12 { for k in 0..3 { has[k] |= ((h[r] as usize > k) as u32) << r; } }
        // bit st set: a chain of minimum length can start at st
        let two = has[2] & has[2] >> 1;
        let pairs = has[1] & has[1] >> 1;
        let ones = has[0] & has[0] >> 1;
        let start = [ones & ones >> 2 & has[0] >> 4, pairs & has[1] >> 2, two];
        if start == [0; 3] { return; }
        for code in from..36 {
            let (st, k) = (code / 3, code % 3 + 1);
            if start[k - 1] >> st & 1 == 0 { continue; }
            let min = [5, 3, 2][k - 1];
            let len = (has[k - 1] >> st).trailing_ones() as usize;
            for l in min..=len {
                for r in st..st + l { h[r] -= k as u8; }
                if k == 3 { slots.push(l); }
                // the same chain may appear twice, so recurse from `code`, not code + 1
                self.split(h, code, acc + self.cost[((k - 1) * 13 + l) * 16 + st], slots, best);
                if k == 3 { slots.pop(); }
                for r in st..st + l { h[r] += k as u8; }
            }
        }
    }
    fn rest_cost(&self, h: &CardCounts, slots: &[usize]) -> f64 {
        let c = |k: usize, r: usize| self.cost[((k - 1) * 13 + 1) * 16 + r];
        let mut tot = 0.0;
        let mut loose = [0.0f64; 24];
        let mut n = 0;
        let mut cap: usize = slots.iter().sum();
        for r in 0..13 {
            match h[r] {
                1 | 2 => { loose[n] = c(h[r] as usize, r); n += 1; }
                3 => { tot += c(3, r); cap += 1; }
                4 => tot += self.bomb_cost[r],
                _ => {}
            }
        }
        if h[13] == 1 && h[14] == 1 { tot += self.bomb_cost[14]; }
        else { for r in 13..15 { if h[r] == 1 { loose[n] = c(1, r); n += 1; } } }
        if cap == 0 { return loose[..n].iter().fold(tot, |a, x| a + x); }
        let l = &mut loose[..n];
        l.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());
        for (i, x) in l.iter().enumerate() {
            tot += if i < cap && *x > 0.0 { x * (1.0 - self.w[8]) } else { *x };
        }
        tot
    }

    /// Can I run out without ever losing the lead, whatever the others hold?
    fn sure_win(&mut self, h: &CardCounts) -> bool {
        if total_cards(h) == 0 || detect_move_type(h).move_type != MoveType::Invalid { return true; }
        if let Some(&x) = self.sure.get(&pack(h)) { return x; }
        self.sure.insert(pack(h), false);
        let mut ok = false;
        for m in generate_legal_moves(h, &EMPTY_CARDS) {
            if self.unbeatable(&detect_legal(&m), total_cards(&m)) {
                let mut r = *h;
                subtract_in_place(&mut r, &m);
                if self.sure_win(&r) { ok = true; break; }
            }
        }
        self.sure.insert(pack(h), ok);
        ok
    }

    fn learned(&mut self, m: &CardCounts, d: &DetectedMove, rest: &CardCounts, hold: f64, turns: f64) -> f64 {
        if self.table.is_empty() && !self.keep { return 0.0; }
        self.feats.clear();
        features(self.v, m, d, rest, hold, turns, &mut self.feats);
        if self.table.is_empty() { 0.0 } else { self.feats.iter().map(|&i| self.table[i as usize]).sum() }
    }

    fn score(&mut self, m: &CardCounts) -> f64 {
        let v = self.v;
        let w = self.w;
        let size = total_cards(m);
        let partner = if v.me == 0 { 9 } else { 3 - v.me };
        if size == 0 {
            let t = self.turns(&v.hand);
            let base = -t - w[12] * total_cards(&v.hand) as f64 + self.learned(m, &DetectedMove { move_type: MoveType::Pass, rank: 0, chain_len: 0 }, &v.hand, 0.0, t);
            let d = detect_legal(&v.last);
            let ls = total_cards(&v.last);
            if v.last_seat == partner {
                // landlord_down answers after the landlord already passed, so the partner's trick stands
                let keep = if v.me == 1 { 1.0 } else { self.hold(&d, ls) };
                return base + (w[1] * w[5] + w[13] / v.left[partner].max(1) as f64) * keep - (1.0 - keep) * w[2] / v.left[0].max(1) as f64;
            }
            let danger = w[10] + w[2] / v.left[v.last_seat].max(1) as f64;
            // landlord_down passes and the partner may still answer
            let cover = if v.me == 1 { let (a, b) = self.o.beats(2, &d, ls); (w[6] * a).max(w[7] * b) } else { 0.0 };
            return base - danger * (1.0 - cover);
        }
        let mut rest = v.hand;
        subtract_in_place(&mut rest, m);
        if total_cards(&rest) == 0 { return 1e9; }
        let d = detect_legal(m);
        if total_cards(&rest) <= 14 && self.unbeatable(&d, size) && self.sure_win(&rest) { return 1e8 - size as f64; }
        let hold = self.hold(&d, size);
        let t = self.turns(&rest);
        let mut s = -t - w[12] * total_cards(&rest) as f64 + (w[1] + w[14] / t.max(0.5)) * hold;
        s += self.learned(m, &d, &rest, hold, t);
        if is_bomb(m) { s -= w[18] * t.max(0.0); }
        for e in 0..3 {
            if !self.is_enemy(e) { continue; }
            let (a, b) = self.o.beats(e, &d, size);
            let p = w[6] * a + w[7] * b;
            s -= p.min(1.0) * w[2] / v.left[e].max(1) as f64;
            if v.left[e] == size { s -= a * w[3]; }
        }
        if partner < 3 {
            if v.left[partner] == size {
                let (a, _) = self.o.beats(partner, &d, size);
                let through = if v.me == 1 { 1.0 } else { hold };
                s += a * through * w[9];
            }
            if total_cards(&v.last) > 0 && v.last_seat == partner { s -= w[11]; }
        }
        s
    }
}

/// Every legal move with its score, higher is better.
pub fn scored(v: &View, w: &[f64]) -> Vec<(f64, CardCounts)> {
    let moves = generate_legal_moves(&v.hand, &v.last);
    if moves.len() == 1 { return vec![(0.0, moves[0])]; }
    let mut b = Brain::new(v, w);
    moves.iter().map(|m| (b.score(m), *m)).collect()
}

/// Scores plus the conditions that hold for each move, for learning.
pub fn explained(v: &View, w: &[f64]) -> Vec<(f64, CardCounts, Vec<u16>)> {
    let mut b = Brain::new(v, w);
    b.keep = true;
    generate_legal_moves(&v.hand, &v.last).iter().map(|m| { b.feats.clear(); let s = b.score(m); (s, *m, b.feats.clone()) }).collect()
}

pub fn choose(v: &View, w: &[f64]) -> CardCounts {
    let s = scored(v, w);
    let mut best = s[0];
    for x in &s[1..] { if x.0 > best.0 { best = *x; } }
    best.1
}
