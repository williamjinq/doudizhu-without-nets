//! Search on top of the rule policy: guess the hidden hands, play each candidate out, solve endgames exactly.
use crate::cards::*;
use crate::moves::*;
use crate::policy::*;
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};

/// CPU milliseconds used by this thread. Unlike wall time it does not shrink the search when the machine is busy.
fn cpu_ms() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 / 1e6
}

#[derive(Clone, Copy)]
pub struct Cfg {
    pub worlds: usize,  // hidden-hand samples for the finalists; 0 = rules only
    pub cands: usize,   // candidate moves kept from the rule policy
    pub endgame: u8,    // solve exactly once this many cards are left in total; 0 = never
    pub temp: f64,      // softness of the opponent model used to weigh samples; 0 = no weighing
    pub eps: f64,       // chance that a player does something the model does not expect
    pub points: f64,    // weight of points against plain win/loss
    pub prior: f64,     // weight of the rule policy's own score
    pub open: u8,       // who sees the guessed hands in playouts: 0 nobody, 1 everybody, 2 everybody but me
    pub noise: f64,     // random wobble on move scores in playouts, so one world is tried in several ways
    pub nodes: usize,   // endgame solver budget per playout
    pub leads: usize,   // 1 = also learn from leads, not only from follow-or-pass
    pub draws: usize,   // random deals drawn per world kept
    pub swaps: usize,   // card swaps tried per kept world to move it towards plausible hands
    pub sims: usize,    // tree-search playouts; 0 = compare only the current move
    pub cpuct: f64,     // how strongly the tree explores
    pub ptemp: f64,     // softness of the rule policy when used as tree prior
    pub width: usize,   // moves considered below the root
    pub straight: u8,   // experiment: when leading, give this many straights the same standing as the favourite move
    pub ms: u64,        // hard CPU-time limit per move
}

#[derive(Clone, Copy)]
pub struct State {
    pub hands: [CardCounts; 3],
    pub bottom: CardCounts,
    pub last: CardCounts,
    pub last_seat: usize,
    pub me: usize,
    pub bombs: u32,
}
impl State {
    pub fn new(hands: [CardCounts; 3], bottom: CardCounts) -> Self {
        State { hands, bottom, last: EMPTY_CARDS, last_seat: 0, me: 0, bombs: 0 }
    }
    pub fn view(&self) -> View {
        let mut pool = EMPTY_CARDS;
        for s in 0..3 { if s != self.me { add_in_place(&mut pool, &self.hands[s]); } }
        View { me: self.me, hand: self.hands[self.me], pool, left: self.left(), last: self.last, last_seat: self.last_seat, bottom: self.bottom, open: None }
    }
    pub fn left(&self) -> [u8; 3] { [0, 1, 2].map(|s| total_cards(&self.hands[s])) }
    /// Returns the winner's seat if the move ends the game.
    pub fn step(&mut self, m: &CardCounts) -> Option<usize> {
        let me = self.me;
        if total_cards(m) > 0 {
            subtract_in_place(&mut self.hands[me], m);
            if me == 0 { for r in 0..15 { self.bottom[r] -= self.bottom[r].min(m[r]); } }
            if is_bomb(m) { self.bombs += 1; }
            self.last = *m;
            self.last_seat = me;
            if total_cards(&self.hands[me]) == 0 { return Some(me); }
        }
        self.me = (me + 1) % 3;
        if self.last_seat == self.me { self.last = EMPTY_CARDS; }
        None
    }
}

/// What the player to move may legitimately know.
pub struct Public {
    pub me: usize,
    pub hand: CardCounts,
    pub bottom: CardCounts, // the three bottom cards as revealed at the start
    pub history: Vec<CardCounts>,
    /// Diagnosis only (measures how much perfect guessing would be worth). Never set in real play.
    pub peek: Option<[CardCounts; 3]>,
    /// Moves this decision may not use, for experiments that force the bot to follow some advice.
    pub ban: Vec<CardCounts>,
}

fn goes_out(h: &CardCounts, last: &CardCounts) -> bool {
    let (n, l) = (total_cards(h), total_cards(last));
    if l != 0 && l != n && n != 4 && n != 2 { return false; }
    let a = detect_move_type(h);
    if a.move_type == MoveType::Invalid { return false; }
    if l == 0 { return true; }
    let b = detect_legal(last);
    if a.move_type == b.move_type { return a.chain_len == b.chain_len && a.rank > b.rank; }
    a.move_type == MoveType::KingBomb || (a.move_type == MoveType::Bomb && b.move_type != MoveType::KingBomb)
}

struct Solver { tt: FastMap<(u64, u64, u64, u64), bool>, nodes: usize }
impl Solver {
    /// Open-hand result: does the landlord win? None when the node budget runs out.
    fn landlord_wins(&mut self, s: &State) -> Option<bool> {
        let key = (pack(&s.hands[0]), pack(&s.hands[1]), pack(&s.hands[2]), pack(&s.last) << 4 | (s.me * 3 + s.last_seat) as u64);
        if let Some(&x) = self.tt.get(&key) { return Some(x); }
        if self.nodes == 0 { return None; }
        self.nodes -= 1;
        // Out in one move? Then there is nothing to search.
        if goes_out(&s.hands[s.me], &s.last) { return Some(s.me == 0); }
        let mut ms = generate_legal_moves(&s.hands[s.me], &s.last);
        ms.sort_unstable_by_key(|m| (is_bomb(m), std::cmp::Reverse(total_cards(m))));
        let mine = s.me == 0;
        let mut res = !mine;
        for m in &ms {
            let mut n = *s;
            let r = match n.step(m) { Some(w) => w == 0, None => self.landlord_wins(&n)? };
            if r == mine { res = mine; break; }
        }
        self.tt.insert(key, res);
        Some(res)
    }
}

/// Finish the game from `s`; result from the landlord's side.
fn playout(mut s: State, root: usize, w: &[f64], c: &Cfg, sol: &mut Solver, rng: &mut SmallRng) -> f64 {
    let mut tried = false;
    loop {
        if !tried && s.left().iter().sum::<u8>() <= c.endgame {
            tried = true;
            sol.nodes = c.nodes;
            if let Some(x) = sol.landlord_wins(&s) { return util(x, s.bombs, c); }
        }
        let mut v = s.view();
        if c.open == 1 || (c.open == 2 && s.me != root) { v.open = Some(s.hands); }
        let m = if c.noise > 0.0 {
            let mut best = (f64::MIN, EMPTY_CARDS);
            for x in scored(&v, w) {
                let y = x.0 - c.noise * (-(rng.random::<f64>().max(1e-12)).ln()).ln();
                if y > best.0 { best = (y, x.1); }
            }
            best.1
        } else { choose(&v, w) };
        if let Some(x) = s.step(&m) { return util(x == 0, s.bombs, c); }
    }
}
fn util(landlord: bool, bombs: u32, c: &Cfg) -> f64 {
    let u = 1.0 + c.points * (1u64 << bombs.min(6)) as f64;
    if landlord { u } else { -u }
}

/// Deal the unseen cards at random, respecting hand sizes and the revealed bottom cards.
fn deal(p: &Public, pool: &CardCounts, left: [u8; 3], bottom: &CardCounts, rng: &mut SmallRng) -> [CardCounts; 3] {
    let mut h = [EMPTY_CARDS; 3];
    h[p.me] = p.hand;
    let mut rest = *pool;
    if p.me != 0 { h[0] = *bottom; subtract_in_place(&mut rest, bottom); }
    let mut cards = Vec::with_capacity(37);
    for r in 0..15 { for _ in 0..rest[r] { cards.push(r); } }
    cards.shuffle(rng);
    for s in 0..3 {
        if s == p.me { continue; }
        while total_cards(&h[s]) < left[s] { h[s][cards.pop().unwrap()] += 1; }
    }
    h
}

/// Log-chance that `seat`, holding `now` today, would have acted as it did all game.
/// Its own view only depends on its own hand, so the result can be cached per hand.
fn plausibility(p: &Public, seat: usize, now: &CardCounts, w: &[f64], c: &Cfg) -> f64 {
    let mut hand = *now;
    let mut others = [4u8; 15];
    others[13] = 1; others[14] = 1;
    for (i, m) in p.history.iter().enumerate() { if i % 3 == seat { add_in_place(&mut hand, m); } }
    subtract_in_place(&mut others, &hand);
    let mut s = State::new([[9; 15]; 3], p.bottom);
    let mut left = [20u8, 17, 17];
    let mut lp = 0.0;
    for m in &p.history {
        // Leads are optional: many legal moves make them slow to replay.
        if s.me == seat && (total_cards(&s.last) > 0 || c.leads > 0) {
            let v = View { me: seat, hand, pool: others, left, last: s.last, last_seat: s.last_seat, bottom: s.bottom, open: None };
            let sc = scored(&v, w);
            if sc.len() > 1 { lp += likelihood(&sc, m, c.temp, c.eps).ln(); }
        }
        subtract_in_place(if s.me == seat { &mut hand } else { &mut others }, m);
        left[s.me] -= total_cards(m);
        s.hands = [[9; 15]; 3];
        s.step(m);
    }
    lp
}
pub fn likelihood(sc: &[(f64, CardCounts)], m: &CardCounts, temp: f64, eps: f64) -> f64 {
    let top = sc.iter().fold(f64::MIN, |a, x| a.max(x.0));
    let z: f64 = sc.iter().map(|x| ((x.0 - top) / temp).exp()).sum();
    let mine = sc.iter().find(|x| x.1 == *m).map_or(0.0, |x| ((x.0 - top) / temp).exp() / z);
    (1.0 - eps) * mine + eps / sc.len() as f64
}

struct Edge { m: CardCounts, prior: f64, n: f64, sum: f64 }
fn edges(sc: &[(f64, CardCounts)], c: &Cfg, width: usize) -> Vec<Edge> {
    let mut sc = sc.to_vec();
    sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    sc.truncate(width);
    let top = sc[0].0;
    let z: f64 = sc.iter().map(|x| ((x.0 - top) / c.ptemp).exp()).sum();
    sc.iter().map(|x| Edge { m: x.1, prior: 0.9 * ((x.0 - top) / c.ptemp).exp() / z + 0.1 / sc.len() as f64, n: 0.0, sum: 0.0 }).collect()
}

/// Tree search over information sets. A node is (public move list, own hand of the player to move), so nobody,
/// including the guessed opponents, can choose differently because of cards they could not see.
fn tree(p: &Public, st: &State, worlds: &[([CardCounts; 3], f64)], sc: &[(f64, CardCounts)], w: &[f64], bw: &[f64], pw: &[f64], c: &Cfg, seed: u64, began: f64) -> CardCounts {
    use std::hash::Hasher;
    let mut nodes: FastMap<(u64, u64), Vec<Edge>> = FastMap::default();
    let mut sols: FastMap<usize, Solver> = FastMap::default();
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x5EED);
    let root = (0u64, pack(&p.hand));
    nodes.insert(root, edges(sc, c, c.cands));
    let mut order: Vec<usize> = worlds.iter().enumerate().flat_map(|(i, x)| std::iter::repeat_n(i, x.1 as usize)).collect();
    for sim in 0..c.sims {
        if sim >= 16 && cpu_ms() - began >= c.ms as f64 { break; }
        if sim % order.len() == 0 { order.shuffle(&mut rng); }
        let wi = order[sim % order.len()];
        let mut s = State { hands: worlds[wi].0, ..*st };
        s.me = p.me;
        let mut key = root;
        let mut path: Vec<((u64, u64), usize, bool)> = Vec::new();
        let r = loop {
            let Some(es) = nodes.get(&key) else {
                let v = s.view();
                nodes.insert(key, edges(&scored(&v, if s.me == p.me { w } else { bw }), c, c.width));
                let sol = sols.entry(wi).or_insert_with(|| Solver { tt: FastMap::default(), nodes: 0 });
                break playout(s, p.me, pw, c, sol, &mut rng);
            };
            let n: f64 = es.iter().map(|e| e.n).sum();
            let mean = if n > 0.0 { es.iter().map(|e| e.sum).sum::<f64>() / n } else { 0.0 };
            let mut best = (f64::MIN, 0);
            for (i, e) in es.iter().enumerate() {
                let q = if e.n > 0.0 { e.sum / e.n } else { mean };
                let u = q + c.cpuct * e.prior * (n + 1.0).sqrt() / (1.0 + e.n);
                if u > best.0 { best = (u, i); }
            }
            let m = es[best.1].m;
            path.push((key, best.1, s.me == 0));
            if let Some(x) = s.step(&m) { break util(x == 0, s.bombs, c); }
            let mut h = Mix::default();
            h.write_u64(key.0.wrapping_add(1));
            h.write_u64(pack(&m));
            key = (h.finish(), pack(&s.hands[s.me]));
        };
        for (k, i, landlord) in path {
            let e = &mut nodes.get_mut(&k).unwrap()[i];
            e.n += 1.0;
            e.sum += if landlord { r } else { -r };
        }
    }
    nodes[&root].iter().max_by(|a, b| a.n.partial_cmp(&b.n).unwrap()).unwrap().m
}

/// `w` picks candidates, `bw` predicts what the others do (guessing hands, tree priors), `pw` plays the guessed games out.
pub fn search(p: &Public, w: &[f64], bw: &[f64], pw: &[f64], c: &Cfg, seed: u64) -> CardCounts {
    let began = cpu_ms();
    let late = |share: f64| cpu_ms() - began > c.ms as f64 * share;
    // Rebuild the public state; hidden hands are only ever known as one pool plus counts.
    let mut pool = [4u8; 15];
    pool[13] = 1; pool[14] = 1;
    subtract_in_place(&mut pool, &p.hand);
    let mut st = State::new([EMPTY_CARDS; 3], p.bottom);
    let mut left = [20u8, 17, 17];
    for m in &p.history {
        subtract_in_place(&mut pool, m);
        left[st.me] -= total_cards(m);
        for s in 0..3 { st.hands[s] = [9; 15]; } // placeholders so step() can subtract
        st.step(m);
    }
    let v = View { me: p.me, hand: p.hand, pool, left, last: st.last, last_seat: st.last_seat, bottom: st.bottom, open: None };
    let mut sc = scored(&v, w);
    if sc.iter().any(|x| !p.ban.contains(&x.1)) { sc.retain(|x| x.0 >= 1e7 || !p.ban.contains(&x.1)); }
    sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    if c.straight > 0 && total_cards(&v.last) == 0 && sc[0].0 < 1e7 {
        let top = sc[0].0;
        for x in sc.iter_mut().filter(|x| total_cards(&x.1) >= 5 && x.1.iter().all(|&k| k < 2)).take(c.straight as usize) { x.0 = top; }
        sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    }
    if sc.len() == 1 || c.worlds == 0 || sc[0].0 >= 1e7 { return sc[0].1; }
    let pass = sc.iter().position(|x| total_cards(&x.1) == 0);
    if let Some(i) = pass { if i >= c.cands { sc.swap(i, c.cands - 1); } }
    sc.truncate(c.cands);

    let mut rng = SmallRng::seed_from_u64(seed);
    let mut worlds: Vec<[CardCounts; 3]> = (0..c.worlds * if c.temp > 0.0 { c.draws } else { 1 }).map(|_| deal(p, &pool, left, &st.bottom, &mut rng)).collect();
    if let Some(h) = &p.peek { worlds = vec![*h; c.worlds]; }
    if p.peek.is_none() && c.temp > 0.0 && !p.history.is_empty() {
        let mut seen: FastMap<(u64, u64), f64> = FastMap::default();
        let mut lp_of = |s: usize, h: &CardCounts| *seen.entry((s as u64, pack(h))).or_insert_with(|| plausibility(p, s, h, bw, c));
        let (x, y) = ((p.me + 1) % 3, (p.me + 2) % 3);
        let mut lp: Vec<f64> = Vec::with_capacity(worlds.len());
        for h in &worlds {
            if late(0.3) { break; }
            lp.push(lp_of(x, &h[x]) + lp_of(y, &h[y]));
        }
        worlds.truncate(lp.len());
        let top = lp.iter().cloned().fold(f64::MIN, f64::max);
        let q: Vec<f64> = lp.iter().map(|x| (x - top).exp()).collect();
        let step = q.iter().sum::<f64>() / c.worlds as f64;
        // systematic resampling keeps each sample in proportion to its plausibility
        let (mut at, mut acc, mut out) = (rng.random::<f64>() * step, 0.0, Vec::with_capacity(c.worlds));
        for ((h, x), l) in worlds.iter().zip(&q).zip(&lp) { acc += x; while at < acc && out.len() < c.worlds { out.push((*h, *l)); at += step; } }
        out.shuffle(&mut rng);
        // Metropolis: trade a card (or all copies of a rank) between the two hidden hands, keep it if plausible.
        // The unseen bottom cards must stay with the landlord.
        let fixed = |s: usize, r: usize| if s == 0 && p.me != 0 { st.bottom[r] } else { 0 };
        'mix: for _ in 0..c.swaps {
            for (h, l) in out.iter_mut() {
                if late(0.45) { break 'mix; }
                let pick = |s: usize, h: &[CardCounts; 3], rng: &mut SmallRng| -> Option<usize> {
                    let n: u8 = (0..15).map(|r| h[s][r] - fixed(s, r)).sum();
                    if n == 0 { return None; }
                    let mut k = rng.random_range(0..n);
                    for r in 0..15 { let a = h[s][r] - fixed(s, r); if k < a { return Some(r); } k -= a; }
                    None
                };
                // one or two single-card trades per proposal; picking cards uniformly keeps proposals reversible
                let mut n = *h;
                for _ in 0..rng.random_range(1..=2) {
                    let (Some(a), Some(b)) = (pick(x, &n, &mut rng), pick(y, &n, &mut rng)) else { continue };
                    n[x][a] -= 1; n[y][a] += 1; n[y][b] -= 1; n[x][b] += 1;
                }
                if n == *h { continue; }
                let nl = lp_of(x, &n[x]) + lp_of(y, &n[y]);
                if nl >= *l || rng.random::<f64>() < (nl - *l).exp() { *h = n; *l = nl; }
            }
        }
        worlds = out.into_iter().map(|x| x.0).collect();
    }
    worlds.truncate(c.worlds);
    // Late in the game few distinct hands remain: play each once and count it as often as it was drawn.
    let mut at: FastMap<(u64, u64), usize> = FastMap::default();
    let mut uniq: Vec<([CardCounts; 3], f64)> = Vec::new();
    for h in &worlds {
        if c.noise > 0.0 { uniq.push((*h, 1.0)); continue; }
        let i = *at.entry((pack(&h[(p.me + 1) % 3]), pack(&h[(p.me + 2) % 3]))).or_insert(uniq.len());
        if i == uniq.len() { uniq.push((*h, 1.0)) } else { uniq[i].1 += 1.0 }
    }
    let worlds = uniq;

    if c.sims > 0 { return tree(p, &st, &worlds, &sc, w, bw, pw, c, seed, began); }
    let side = if p.me == 0 { 1.0 } else { -1.0 };
    let mut live: Vec<(f64, f64, CardCounts)> = sc.iter().map(|x| (0.0, c.prior * (x.0 - sc[0].0).max(-9.0), x.1)).collect();
    let mut sols: Vec<Solver> = worlds.iter().map(|_| Solver { tt: FastMap::default(), nodes: 0 }).collect();
    // Successive halving: everyone plays the first worlds, only the better half goes on.
    let (mut done, mut upto, mut mass) = (0, (worlds.len() / 8).max(8), 0.0);
    'all: while done < worlds.len() && live.len() > 1 {
        upto = upto.min(worlds.len());
        for i in done..upto {
            if i >= 4 && late(0.9) { break 'all; }
            mass += worlds[i].1;
            let mut s = State { hands: worlds[i].0, ..st };
            s.me = p.me;
            let mut got = Vec::with_capacity(live.len());
            for l in &live {
                if i >= 4 && late(1.0) { mass -= worlds[i].1; break 'all; }
                let mut n = s;
                got.push( worlds[i].1 * side * match n.step(&l.2) { Some(x) => util(x == 0, n.bombs, c), None => playout(n, p.me, pw, c, &mut sols[i], &mut SmallRng::seed_from_u64(seed ^ (i as u64) << 20)) });
            }
            for (l, g) in live.iter_mut().zip(got) { l.0 += g; }
        }
        done = upto;
        upto *= 2;
        live.sort_by(|a, b| (b.0 / mass + b.1).partial_cmp(&(a.0 / mass + a.1)).unwrap());
        if done < worlds.len() { live.truncate((live.len() + 1) / 2); }
    }
    live.sort_by(|a, b| (b.0 / mass + b.1).partial_cmp(&(a.0 / mass + a.1)).unwrap());
    live[0].2
}
