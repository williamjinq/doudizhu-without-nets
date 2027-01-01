pub mod cards;
pub mod moves;
pub mod policy;
pub mod search;
use cards::*;
use policy::*;
use search::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use rayon::prelude::*;

/// Search settings by name; Python always sends the full set (see Search.BASE in arena.py).
type CfgT = std::collections::HashMap<String, f64>;
fn cfg(c: CfgT) -> Cfg {
    let g = |k: &str| *c.get(k).unwrap_or_else(|| panic!("missing search setting {k}"));
    Cfg {
        worlds: g("worlds") as usize, cands: g("cands") as usize, endgame: g("endgame") as u8, temp: g("temp"), eps: g("eps"),
        points: g("points"), prior: g("prior"), open: g("open") as u8, noise: g("noise"), nodes: g("nodes") as usize,
        leads: g("leads") as usize, draws: g("draws") as usize, swaps: g("swaps") as usize, sims: g("sims") as usize, cpuct: g("cpuct"), ptemp: g("ptemp"), width: g("width") as usize, ms: g("ms") as u64, straight: g("straight") as u8,
    }
}

/// Play one fixed-landlord deal; returns (landlord won, bombs).
fn play(hands: [CardCounts; 3], bottom: CardCounts, w: [&[f64]; 3], c: [Option<Cfg>; 3], seed: u64, open: bool) -> (bool, u32) {
    let mut s = State::new(hands, bottom);
    let mut history = Vec::new();
    loop {
        let m = match &c[s.me] {
            None => { let mut v = s.view(); if open { v.open = Some(s.hands); } choose(&v, w[s.me]) }
            Some(c) => search(&Public { me: s.me, hand: s.hands[s.me], bottom, history: history.clone(), peek: None, ban: Vec::new() }, w[s.me], w[s.me], w[s.me], c, seed + history.len() as u64),
        };
        history.push(m);
        if let Some(x) = s.step(&m) { return (x == 0, s.bombs); }
    }
}

/// Search bot. Takes own hand, the revealed bottom cards and the public move list, nothing else.
#[pyfunction]
#[pyo3(signature = (me, hand, bottom, history, c, seed, w=None, bw=None, pw=None, peek=None, ban=None))]
fn act_search(py: Python<'_>, me: usize, hand: Vec<u8>, bottom: Vec<u8>, history: Vec<Vec<u8>>, c: CfgT, seed: u64, w: Option<Vec<f64>>, bw: Option<Vec<f64>>, pw: Option<Vec<f64>>, peek: Option<[Vec<u8>; 3]>, ban: Option<Vec<Vec<u8>>>) -> PyResult<Vec<u8>> {
    let k = |x: &Vec<u8>| env_vec_to_counts(x).map_err(PyValueError::new_err);
    let p = Public { me, hand: k(&hand)?, bottom: k(&bottom)?, history: history.iter().map(k).collect::<PyResult<_>>()?,
        peek: match &peek { None => None, Some(h) => Some([k(&h[0])?, k(&h[1])?, k(&h[2])?]) },
        ban: ban.unwrap_or_default().iter().map(k).collect::<PyResult<_>>()? };
    Ok(counts_to_env_vec(&py.allow_threads(|| search(&p, w.as_deref().unwrap_or(&DEFAULT), bw.as_deref().unwrap_or(&DEFAULT), pw.as_deref().unwrap_or(&DEFAULT), &cfg(c), seed))))
}

#[pyfunction]
fn act(me: usize, hand: Vec<u8>, pool: Vec<u8>, left: [u8; 3], last: Vec<u8>, last_seat: usize, bottom: Vec<u8>, w: Option<Vec<f64>>) -> PyResult<Vec<u8>> {
    let c = |x: &Vec<u8>| env_vec_to_counts(x).map_err(PyValueError::new_err);
    let v = View { me, hand: c(&hand)?, pool: c(&pool)?, left, last: c(&last)?, last_seat, bottom: c(&bottom)?, open: None };
    Ok(counts_to_env_vec(&choose(&v, w.as_deref().unwrap_or(&DEFAULT))))
}

fn random_deal(rng: &mut SmallRng) -> ([CardCounts; 3], CardCounts) {
    let mut d = full_deck();
    d.shuffle(rng);
    let mut h = [EMPTY_CARDS; 3];
    for (j, &c) in d.iter().enumerate() { h[if j < 20 { 0 } else if j < 37 { 1 } else { 2 }][c as usize] += 1; }
    let mut bottom = EMPTY_CARDS;
    for &c in &d[17..20] { bottom[c as usize] += 1; }
    (h, bottom)
}

/// Duplicate self-play, a vs b. Returns per-deal (wins of a out of 2, net points of a over 2 games).
#[pyfunction]
#[pyo3(signature = (a, b, deals, seed, ca=None, cb=None, open=false))]
fn duel(py: Python<'_>, a: Vec<f64>, b: Vec<f64>, deals: u64, seed: u64, ca: Option<CfgT>, cb: Option<CfgT>, open: bool) -> Vec<(u32, f64)> {
    let (ca, cb) = (ca.map(cfg), cb.map(cfg));
    py.allow_threads(|| (0..deals).into_par_iter().map(|i| {
        let mut rng = SmallRng::seed_from_u64(seed.wrapping_mul(1_000_003).wrapping_add(i));
        let (h, bottom) = random_deal(&mut rng);
        let (l1, b1) = play(h, bottom, [&a, &b, &b], [ca, cb, cb], i * 1000, open);
        let (l2, b2) = play(h, bottom, [&b, &a, &a], [cb, ca, ca], i * 1000, open);
        let pt = |win: bool, b: u32| if win { 2.0 } else { -2.0 } * (1u64 << b) as f64;
        (l1 as u32 + !l2 as u32, pt(l1, b1) + pt(!l2, b2))
    }).collect())
}

type Game = ([Vec<u8>; 3], Vec<u8>, Vec<Vec<u8>>);
/// Search-vs-search games: hands, bottom cards, moves.
#[pyfunction]
fn record(py: Python<'_>, w: Vec<f64>, bw: Vec<f64>, c: CfgT, deals: u64, seed: u64) -> Vec<Game> {
    let c = cfg(c);
    py.allow_threads(|| (0..deals).into_par_iter().map(|i| {
        let mut rng = SmallRng::seed_from_u64(seed.wrapping_mul(1_000_003).wrapping_add(i));
        let (h, bottom) = random_deal(&mut rng);
        let mut s = State::new(h, bottom);
        let mut hist = Vec::new();
        loop {
            let m = search(&Public { me: s.me, hand: s.hands[s.me], bottom, history: hist.clone(), peek: None, ban: Vec::new() }, &w, &bw, &bw, &c, i * 1000 + hist.len() as u64);
            hist.push(m);
            if s.step(&m).is_some() { break; }
        }
        (h.map(|x| counts_to_env_vec(&x)), counts_to_env_vec(&bottom), hist.iter().map(counts_to_env_vec).collect())
    }).collect())
}

/// Learn the condition table by softmax regression on recorded moves; the rule weights stay fixed.
/// Returns (rule weights + table, held-out log-chance before, after).
#[pyfunction]
fn learn(py: Python<'_>, rules: Vec<f64>, games: Vec<Game>, temp: f64, l2: f64, epochs: usize, lr: f64) -> (Vec<f64>, f64, f64) {
    struct Case { seat: usize, right: usize, base: Vec<f32>, feats: Vec<Vec<u16>> }
    let k = |x: &Vec<u8>| env_vec_to_counts(x).unwrap();
    py.allow_threads(|| {
        let cases = |gs: &[Game]| -> Vec<Case> { gs.par_iter().flat_map_iter(|g| {
            let mut s = State::new([k(&g.0[0]), k(&g.0[1]), k(&g.0[2])], k(&g.1));
            let mut out = Vec::new();
            for m in &g.2 {
                let m = k(m);
                let e = explained(&s.view(), &rules);
                // moves the rules already know to be winning are not up for learning
                if e.len() > 1 && e.iter().all(|x| x.0 < 1e7) {
                    out.push(Case { seat: s.me, right: e.iter().position(|x| x.1 == m).unwrap(), base: e.iter().map(|x| x.0 as f32).collect(), feats: e.into_iter().map(|x| x.2).collect() });
                }
                s.step(&m);
            }
            out
        }).collect() };
        let cut = games.len() / 10;
        let (test, train) = (cases(&games[..cut]), cases(&games[cut..]));
        let n = 3 * NF;
        let probs = |c: &Case, t: &[f64]| -> Vec<f64> {
            let z: Vec<f64> = c.base.iter().zip(&c.feats).map(|(b, f)| (*b as f64 + f.iter().map(|&i| t[c.seat * NF + i as usize]).sum::<f64>()) / temp).collect();
            let top = z.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = z.iter().map(|x| (x - top).exp()).collect();
            let s: f64 = e.iter().sum();
            e.iter().map(|x| x / s).collect()
        };
        let eval = |t: &[f64]| test.par_iter().map(|c| probs(c, t)[c.right].max(1e-9).ln()).sum::<f64>() / test.len() as f64;
        let mut t = vec![0.0; n];
        let before = eval(&t);
        let (mut m1, mut m2, mut step) = (vec![0.0; n], vec![0.0; n], 0i32);
        let mut order: Vec<usize> = (0..train.len()).collect();
        let mut rng = SmallRng::seed_from_u64(1);
        for ep in 0..epochs {
            order.shuffle(&mut rng);
            let rate = lr * (1.0 - ep as f64 / epochs as f64);
            for batch in order.chunks(1024) {
                let mut g = batch.par_chunks(128).map(|b| {
                    let mut g = vec![0.0; n];
                    for &i in b {
                        let c = &train[i];
                        for (j, p) in probs(c, &t).into_iter().enumerate() {
                            let e = p - (j == c.right) as u8 as f64;
                            for &f in &c.feats[j] { g[c.seat * NF + f as usize] += e; }
                        }
                    }
                    g
                }).reduce(|| vec![0.0; n], |mut a, b| { for i in 0..n { a[i] += b[i]; } a });
                step += 1;
                for i in 0..n {
                    g[i] = g[i] / batch.len() as f64 / temp + l2 * t[i];
                    m1[i] = 0.9 * m1[i] + 0.1 * g[i];
                    m2[i] = 0.999 * m2[i] + 0.001 * g[i] * g[i];
                    t[i] -= rate * (m1[i] / (1.0 - 0.9f64.powi(step))) / ((m2[i] / (1.0 - 0.999f64.powi(step))).sqrt() + 1e-8);
                }
            }
        }
        let after = eval(&t);
        let mut full = rules.clone();
        full.extend(t);
        (full, before, after)
    })
}

#[pyfunction]
fn default_weights() -> Vec<f64> { DEFAULT.to_vec() }

#[pyfunction]
fn legal_moves(hand: Vec<u8>, last: Vec<u8>) -> PyResult<Vec<Vec<u8>>> {
    let c = |x: &Vec<u8>| env_vec_to_counts(x).map_err(PyValueError::new_err);
    Ok(moves::generate_legal_moves(&c(&hand)?, &c(&last)?).iter().map(counts_to_env_vec).collect())
}

#[pymodule]
fn ddzbot(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(act, m)?)?;
    m.add_function(wrap_pyfunction!(act_search, m)?)?;
    m.add_function(wrap_pyfunction!(record, m)?)?;
    m.add_function(wrap_pyfunction!(learn, m)?)?;
    m.add_function(wrap_pyfunction!(duel, m)?)?;
    m.add_function(wrap_pyfunction!(default_weights, m)?)?;
    m.add_function(wrap_pyfunction!(legal_moves, m)?)?;
    Ok(())
}
