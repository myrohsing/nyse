//! Machine-learning lab: builds a supervised dataset from daily price history, trains a
//! logistic-regression or small neural-network classifier (pure Rust, no ML crates) to predict
//! whether a stock will be higher `horizon` days later, and evaluates it honestly on a
//! chronological hold-out test set (with purging between splits to avoid leakage).

use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

pub const NF: usize = 12;
pub const FEATS: [&str; NF] = [
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "vol_10d", "vol_20d", "rsi_14", "macd_hist",
    "dist_sma20", "dist_sma50", "boll_pct_b", "volume_ratio",
];
const WARM: usize = 50;
const HID: usize = 16;

pub struct Series {
    pub sym: String,
    pub t: Vec<i64>,
    pub c: Vec<f64>,
    pub v: Vec<f64>,
}

#[derive(Clone, Deserialize)]
pub struct Params {
    pub model: String, // "logit" | "mlp"
    pub horizon: usize,
    pub epochs: usize,
    pub source: String, // "sim" | "csv"
    pub max_stocks: usize,
}

#[derive(Default, Serialize, Clone)]
pub struct MlResult {
    pub model: String,
    pub source: String,
    pub horizon: usize,
    pub stocks: usize,
    pub n_train: usize,
    pub n_val: usize,
    pub n_test: usize,
    pub test_from: String,
    pub test_to: String,
    pub up_rate_test: f64,
    pub accuracy: f64,
    pub baseline_accuracy: f64,
    pub auc: f64,
    pub logloss: f64,
    pub baseline_logloss: f64,
    pub brier: f64,
    pub top_decile_acc: f64,
    pub periods: usize,
    pub avg_top: f64,
    pub avg_bottom: f64,
    pub avg_all: f64,
    pub spread: f64,
    pub t_stat: f64,
    pub equity_top: Vec<f64>,
    pub equity_all: Vec<f64>,
    pub importance: Vec<(String, f64)>,
    pub verdict: String,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Trained {
    pub kind: String,
    pub params: Vec<f32>,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub horizon: usize,
    pub source: String,
    pub trained_at: i64,
    pub test_auc: f64,
    pub test_acc: f64,
}

#[derive(Default)]
pub struct MlState {
    pub status: String, // idle | training | done | error
    pub msg: String,
    pub epoch: usize,
    pub epochs: usize,
    pub log: Vec<(usize, f32, f32, f32)>, // epoch, train loss, val loss, val acc
    pub result: Option<MlResult>,
    pub model: Option<Trained>,
    pub error: Option<String>,
}

// ---------------------------------------------------------------- features

struct Pre {
    r1: Vec<f64>,
    pc: Vec<f64>,  // prefix sum of closes
    pc2: Vec<f64>, // prefix sum of squared closes
    pv: Vec<f64>,  // prefix sum of volume
    macd_h: Vec<f64>,
}

fn ema(x: &[f64], n: usize) -> Vec<f64> {
    let k = 2.0 / (n as f64 + 1.0);
    let mut o = Vec::with_capacity(x.len());
    let mut e = x[0];
    for &v in x {
        e = v * k + e * (1.0 - k);
        o.push(e);
    }
    o
}

fn pre(s: &Series) -> Pre {
    let n = s.c.len();
    let mut r1 = vec![0.0; n];
    for i in 1..n {
        r1[i] = s.c[i] / s.c[i - 1] - 1.0;
    }
    let (mut pc, mut pc2, mut pv) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
    for i in 0..n {
        pc[i + 1] = pc[i] + s.c[i];
        pc2[i + 1] = pc2[i] + s.c[i] * s.c[i];
        pv[i + 1] = pv[i] + s.v[i];
    }
    let e12 = ema(&s.c, 12);
    let e26 = ema(&s.c, 26);
    let macd: Vec<f64> = (0..n).map(|i| e12[i] - e26[i]).collect();
    let sig = ema(&macd, 9);
    let macd_h = (0..n).map(|i| (macd[i] - sig[i]) / s.c[i]).collect();
    Pre { r1, pc, pc2, pv, macd_h }
}

fn std_of(r: &[f64]) -> f64 {
    let m = r.iter().sum::<f64>() / r.len() as f64;
    (r.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / r.len() as f64).sqrt()
}

fn feats(s: &Series, p: &Pre, i: usize) -> [f32; NF] {
    let c = &s.c;
    let ret = |k: usize| (c[i] / c[i - k] - 1.0).clamp(-0.5, 0.5);
    let sma = |k: usize| (p.pc[i + 1] - p.pc[i + 1 - k]) / k as f64;
    let (m20, m50) = (sma(20), sma(50));
    let var20 = ((p.pc2[i + 1] - p.pc2[i - 19]) / 20.0 - m20 * m20).max(0.0);
    let sd20 = var20.sqrt().max(1e-9);
    // RSI(14), simple averages
    let (mut g, mut l) = (0.0, 0.0);
    for j in (i - 13)..=i {
        let d = c[j] - c[j - 1];
        if d > 0.0 { g += d } else { l -= d }
    }
    let rsi = if g + l <= 0.0 { 50.0 } else { 100.0 * g / (g + l) };
    let vavg = ((p.pv[i + 1] - p.pv[i - 19]) / 20.0).max(1.0);
    [
        ret(1) as f32,
        ret(5) as f32,
        ret(10) as f32,
        ret(20) as f32,
        std_of(&p.r1[i - 9..=i]) as f32,
        std_of(&p.r1[i - 19..=i]) as f32,
        ((rsi - 50.0) / 50.0) as f32,
        (p.macd_h[i] * 20.0).clamp(-1.0, 1.0) as f32,
        (c[i] / m20 - 1.0).clamp(-0.5, 0.5) as f32,
        (c[i] / m50 - 1.0).clamp(-0.8, 0.8) as f32,
        ((c[i] - m20) / (2.0 * sd20)).clamp(-3.0, 3.0) as f32,
        ((s.v[i].max(1.0) / vavg).ln()).clamp(-3.0, 3.0) as f32,
    ]
}

/// Features for the most recent point of a series (used for live predictions).
pub fn latest_features(s: &Series) -> Option<[f32; NF]> {
    if s.c.len() < WARM + 1 {
        return None;
    }
    let p = pre(s);
    Some(feats(s, &p, s.c.len() - 1))
}

// ---------------------------------------------------------------- dataset

struct Data {
    x: Vec<[f32; NF]>,
    y: Vec<f32>,
    fwd: Vec<f32>,
    day: Vec<i64>, // unix days
}

fn build(series: &[Series], h: usize) -> Data {
    let mut d = Data { x: vec![], y: vec![], fwd: vec![], day: vec![] };
    for s in series {
        let n = s.c.len();
        if n < WARM + h + 2 {
            continue;
        }
        let p = pre(s);
        for i in WARM..(n - h) {
            let f = s.c[i + h] / s.c[i] - 1.0;
            if !f.is_finite() || f.abs() > 2.0 {
                continue;
            }
            d.x.push(feats(s, &p, i));
            d.y.push(if f > 0.0 { 1.0 } else { 0.0 });
            d.fwd.push(f as f32);
            d.day.push(s.t[i] / 86400);
        }
    }
    d
}

// ---------------------------------------------------------------- model

#[derive(Clone)]
pub struct Net {
    pub mlp: bool,
    pub p: Vec<f32>,
}

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}

impl Net {
    fn new(mlp: bool, rng: &mut StdRng) -> Net {
        let n = if mlp { HID * NF + HID + HID + 1 } else { NF + 1 };
        let mut p = vec![0.0f32; n];
        if mlp {
            for v in p[..HID * NF].iter_mut() {
                *v = (rng.gen::<f32>() - 0.5) * 0.6;
            }
            for v in p[HID * NF + HID..HID * NF + 2 * HID].iter_mut() {
                *v = (rng.gen::<f32>() - 0.5) * 0.6;
            }
        }
        Net { mlp, p }
    }
    pub fn from(kind: &str, p: Vec<f32>) -> Net {
        Net { mlp: kind == "mlp", p }
    }
    pub fn predict(&self, x: &[f32; NF]) -> f32 {
        if !self.mlp {
            let mut z = self.p[NF];
            for k in 0..NF {
                z += self.p[k] * x[k];
            }
            return sigmoid(z);
        }
        let (b1, w2, b2) = (HID * NF, HID * NF + HID, HID * NF + 2 * HID);
        let mut z = self.p[b2];
        for j in 0..HID {
            let mut a = self.p[b1 + j];
            for k in 0..NF {
                a += self.p[j * NF + k] * x[k];
            }
            z += self.p[w2 + j] * a.tanh();
        }
        sigmoid(z)
    }
    /// Accumulates gradient of the mean log-loss over the batch into `g`; returns the loss.
    fn grad(&self, xs: &[[f32; NF]], ys: &[f32], idx: &[usize], g: &mut [f32]) -> f32 {
        for v in g.iter_mut() {
            *v = 0.0;
        }
        let mut loss = 0.0;
        let inv = 1.0 / idx.len() as f32;
        for &i in idx {
            let x = &xs[i];
            if !self.mlp {
                let p = self.predict(x);
                let dz = (p - ys[i]) * inv;
                for k in 0..NF {
                    g[k] += dz * x[k];
                }
                g[NF] += dz;
                loss -= ys[i] * (p + 1e-7).ln() + (1.0 - ys[i]) * (1.0 - p + 1e-7).ln();
            } else {
                let (b1, w2, b2) = (HID * NF, HID * NF + HID, HID * NF + 2 * HID);
                let mut a = [0.0f32; HID];
                let mut z = self.p[b2];
                for j in 0..HID {
                    let mut s = self.p[b1 + j];
                    for k in 0..NF {
                        s += self.p[j * NF + k] * x[k];
                    }
                    a[j] = s.tanh();
                    z += self.p[w2 + j] * a[j];
                }
                let p = sigmoid(z);
                let dz = (p - ys[i]) * inv;
                g[b2] += dz;
                for j in 0..HID {
                    g[w2 + j] += dz * a[j];
                    let dp = dz * self.p[w2 + j] * (1.0 - a[j] * a[j]);
                    g[b1 + j] += dp;
                    for k in 0..NF {
                        g[j * NF + k] += dp * x[k];
                    }
                }
                loss -= ys[i] * (p + 1e-7).ln() + (1.0 - ys[i]) * (1.0 - p + 1e-7).ln();
            }
        }
        loss * inv
    }
}

fn logloss(p: &[f32], y: &[f32]) -> f64 {
    let n = p.len().max(1) as f64;
    p.iter()
        .zip(y)
        .map(|(&p, &y)| -((y * (p + 1e-7).ln() + (1.0 - y) * (1.0 - p + 1e-7).ln()) as f64))
        .sum::<f64>()
        / n
}
fn acc_of(p: &[f32], y: &[f32]) -> f64 {
    p.iter().zip(y).filter(|(&p, &y)| (p >= 0.5) == (y >= 0.5)).count() as f64 / p.len().max(1) as f64
}
fn auc_of(p: &[f32], y: &[f32]) -> f64 {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap_or(std::cmp::Ordering::Equal));
    let (mut rank_sum, mut npos) = (0.0f64, 0.0f64);
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && p[idx[j + 1]] == p[idx[i]] {
            j += 1;
        }
        let r = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            if y[idx[k]] >= 0.5 {
                rank_sum += r;
                npos += 1.0;
            }
        }
        i = j + 1;
    }
    let nneg = p.len() as f64 - npos;
    if npos == 0.0 || nneg == 0.0 {
        return 0.5;
    }
    (rank_sum - npos * (npos + 1.0) / 2.0) / (npos * nneg)
}

fn scale(x: &[f32; NF], mean: &[f32], std: &[f32]) -> [f32; NF] {
    let mut o = [0.0; NF];
    for k in 0..NF {
        o[k] = (x[k] - mean[k]) / std[k];
    }
    o
}

pub fn predict_raw(t: &Trained, x: &[f32; NF]) -> f32 {
    Net::from(&t.kind, t.params.clone()).predict(&scale(x, &t.mean, &t.std))
}

/// Probability plus the three features that moved it most (occlusion: set one feature to its mean).
pub fn explain(t: &Trained, x: &[f32; NF]) -> (f32, Vec<(String, f32)>) {
    let net = Net::from(&t.kind, t.params.clone());
    let z = scale(x, &t.mean, &t.std);
    let p0 = net.predict(&z);
    let mut d: Vec<(String, f32)> = (0..NF)
        .map(|k| {
            let mut z2 = z;
            z2[k] = 0.0;
            (FEATS[k].to_string(), p0 - net.predict(&z2))
        })
        .collect();
    d.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap());
    d.truncate(3);
    (p0, d)
}

// ---------------------------------------------------------------- training

fn set(state: &Arc<Mutex<MlState>>, f: impl FnOnce(&mut MlState)) {
    f(&mut state.lock().unwrap());
}

pub fn run_training(series: Vec<Series>, pr: Params, state: Arc<Mutex<MlState>>, data_dir: String) {
    let h = pr.horizon.clamp(1, 20);
    set(&state, |s| {
        s.status = "training".into();
        s.msg = "Building dataset…".into();
        s.epoch = 0;
        s.epochs = pr.epochs;
        s.log.clear();
        s.result = None;
        s.error = None;
    });
    let fail = |m: String| {
        set(&state, |s| {
            s.status = "error".into();
            s.error = Some(m);
        })
    };
    let d = build(&series, h);
    if d.x.len() < 3000 {
        return fail(format!("Not enough data to train ({} samples, need 3000+).", d.x.len()));
    }
    // chronological split with purging
    let mut days = d.day.clone();
    days.sort_unstable();
    let q = |f: f64| days[((days.len() - 1) as f64 * f) as usize];
    let (t1, t2) = (q(0.6), q(0.8));
    let purge = (h as f64 * 1.5) as i64 + 3;
    let (mut tr, mut va, mut te) = (vec![], vec![], vec![]);
    for i in 0..d.x.len() {
        let dd = d.day[i];
        if dd < t1 - purge {
            tr.push(i)
        } else if dd >= t1 && dd < t2 - purge {
            va.push(i)
        } else if dd >= t2 {
            te.push(i)
        }
    }
    if tr.len() < 1000 || va.len() < 300 || te.len() < 300 {
        return fail("Dataset too small after splitting by date.".into());
    }
    // standardise with training statistics
    let mut mean = vec![0.0f32; NF];
    let mut std = vec![0.0f32; NF];
    for &i in &tr {
        for k in 0..NF {
            mean[k] += d.x[i][k];
        }
    }
    for k in 0..NF {
        mean[k] /= tr.len() as f32;
    }
    for &i in &tr {
        for k in 0..NF {
            std[k] += (d.x[i][k] - mean[k]).powi(2);
        }
    }
    for k in 0..NF {
        std[k] = (std[k] / tr.len() as f32).sqrt().max(1e-6);
    }
    let xs: Vec<[f32; NF]> = d.x.iter().map(|x| scale(x, &mean, &std)).collect();

    let mut rng = StdRng::seed_from_u64(42);
    let mlp = pr.model == "mlp";
    let mut net = Net::new(mlp, &mut rng);
    let np = net.p.len();
    let (mut m1, mut m2, mut g) = (vec![0.0f32; np], vec![0.0f32; np], vec![0.0f32; np]);
    let (lr, l2, bs) = (if mlp { 0.003f32 } else { 0.01 }, 1e-4f32, 512usize);
    let mut best = (f64::MAX, net.p.clone());
    let mut stale = 0;
    let mut step = 0i32;
    let tr_cap = tr.len().min(400_000);
    let eval_idx = |ix: &[usize], net: &Net| -> (Vec<f32>, Vec<f32>) {
        (ix.iter().map(|&i| net.predict(&xs[i])).collect(), ix.iter().map(|&i| d.y[i]).collect())
    };
    for ep in 1..=pr.epochs.clamp(1, 300) {
        tr.shuffle(&mut rng);
        let mut tl = 0.0f32;
        let mut nb = 0;
        for chunk in tr[..tr_cap].chunks(bs) {
            let loss = net.grad(&xs, &d.y, chunk, &mut g);
            step += 1;
            let (b1, b2) = (0.9f32, 0.999f32);
            for k in 0..np {
                let gk = g[k] + l2 * net.p[k];
                m1[k] = b1 * m1[k] + (1.0 - b1) * gk;
                m2[k] = b2 * m2[k] + (1.0 - b2) * gk * gk;
                let mh = m1[k] / (1.0 - b1.powi(step));
                let vh = m2[k] / (1.0 - b2.powi(step));
                net.p[k] -= lr * mh / (vh.sqrt() + 1e-8);
            }
            tl += loss;
            nb += 1;
        }
        let (pv, yv) = eval_idx(&va, &net);
        let vl = logloss(&pv, &yv);
        let va_acc = acc_of(&pv, &yv);
        set(&state, |s| {
            s.epoch = ep;
            s.msg = format!("Epoch {}/{}", ep, pr.epochs);
            s.log.push((ep, tl / nb as f32, vl as f32, va_acc as f32));
        });
        if vl < best.0 - 1e-5 {
            best = (vl, net.p.clone());
            stale = 0;
        } else {
            stale += 1;
            if stale >= 6 {
                break;
            }
        }
    }
    net.p = best.1;

    // ---- evaluation on the untouched test period
    let (pt, yt) = eval_idx(&te, &net);
    let up_test = yt.iter().sum::<f32>() as f64 / yt.len() as f64;
    let up_train = tr.iter().map(|&i| d.y[i]).sum::<f32>() as f64 / tr.len() as f64;
    let base_pred = if up_train >= 0.5 { 1.0f32 } else { 0.0 };
    let baseline_acc = yt.iter().filter(|&&y| y == base_pred).count() as f64 / yt.len() as f64;
    let base_p = vec![up_train as f32; yt.len()];
    let accuracy = acc_of(&pt, &yt);
    let auc = auc_of(&pt, &yt);

    // top-decile precision
    let mut order: Vec<usize> = (0..pt.len()).collect();
    order.sort_by(|&a, &b| pt[b].partial_cmp(&pt[a]).unwrap_or(std::cmp::Ordering::Equal));
    let top_n = (pt.len() / 10).max(1);
    let top_decile_acc = order[..top_n].iter().filter(|&&k| yt[k] >= 0.5).count() as f64 / top_n as f64;

    // backtest: rebalance every `h` trading days (~h*7/5 calendar days), long the top decile
    let mut by_day: std::collections::BTreeMap<i64, Vec<usize>> = Default::default();
    for (k, &i) in te.iter().enumerate() {
        by_day.entry(d.day[i]).or_default().push(k);
    }
    let step_days = ((h as f64) * 7.0 / 5.0).ceil() as i64;
    let mut next = i64::MIN;
    let (mut tops, mut bots, mut alls) = (vec![], vec![], vec![]);
    for (&day, ks) in &by_day {
        if day < next || ks.len() < 20 {
            continue;
        }
        next = day + step_days;
        let mut ks = ks.clone();
        ks.sort_by(|&a, &b| pt[b].partial_cmp(&pt[a]).unwrap_or(std::cmp::Ordering::Equal));
        let n = (ks.len() / 10).max(2);
        let avg = |s: &[usize]| s.iter().map(|&k| d.fwd[te[k]] as f64).sum::<f64>() / s.len() as f64;
        tops.push(avg(&ks[..n]));
        bots.push(avg(&ks[ks.len() - n..]));
        alls.push(avg(&ks));
    }
    let mean_of = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    let spreads: Vec<f64> = tops.iter().zip(&alls).map(|(a, b)| a - b).collect();
    let sp = mean_of(&spreads);
    let sd = if spreads.len() > 1 {
        (spreads.iter().map(|x| (x - sp).powi(2)).sum::<f64>() / (spreads.len() - 1) as f64).sqrt()
    } else {
        0.0
    };
    let t_stat = if sd > 0.0 { sp / (sd / (spreads.len() as f64).sqrt()) } else { 0.0 };
    let curve = |r: &[f64]| {
        let mut e = 1.0;
        let mut o = vec![1.0];
        for x in r {
            e *= 1.0 + x;
            o.push(e);
        }
        o
    };

    // permutation importance (increase in test log-loss when a feature is shuffled)
    let base_ll = logloss(&pt, &yt);
    let sample: Vec<usize> = te.iter().cloned().step_by((te.len() / 40_000).max(1)).collect();
    let ys: Vec<f32> = sample.iter().map(|&i| d.y[i]).collect();
    let mut imp = vec![];
    for k in 0..NF {
        let mut col: Vec<f32> = sample.iter().map(|&i| xs[i][k]).collect();
        col.shuffle(&mut rng);
        let pp: Vec<f32> = sample
            .iter()
            .enumerate()
            .map(|(r, &i)| {
                let mut x = xs[i];
                x[k] = col[r];
                net.predict(&x)
            })
            .collect();
        imp.push((FEATS[k].to_string(), logloss(&pp, &ys) - logloss(&sample.iter().map(|&i| net.predict(&xs[i])).collect::<Vec<_>>(), &ys)));
    }
    imp.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let verdict = if auc > 0.52 && t_stat > 2.0 && accuracy > baseline_acc {
        "The model shows a statistically notable edge on the hold-out period. Check it on more data before trusting it."
    } else if auc > 0.515 && accuracy > baseline_acc && t_stat > 1.0 {
        "A small, not clearly significant edge. Treat it as noise until it holds on other periods."
    } else {
        "No reliable edge on unseen data. That is the normal outcome for price-only models, and expected on simulated history."
    };
    let date = |d: i64| chrono::DateTime::from_timestamp(d * 86400, 0).map(|x| x.format("%Y-%m-%d").to_string()).unwrap_or_default();
    let res = MlResult {
        model: pr.model.clone(),
        source: pr.source.clone(),
        horizon: h,
        stocks: series.len(),
        n_train: tr.len(),
        n_val: va.len(),
        n_test: te.len(),
        test_from: date(t2),
        test_to: date(*days.last().unwrap()),
        up_rate_test: up_test,
        accuracy,
        baseline_accuracy: baseline_acc,
        auc,
        logloss: base_ll,
        baseline_logloss: logloss(&base_p, &yt),
        brier: pt.iter().zip(&yt).map(|(&p, &y)| ((p - y) as f64).powi(2)).sum::<f64>() / pt.len() as f64,
        top_decile_acc,
        periods: tops.len(),
        avg_top: mean_of(&tops),
        avg_bottom: mean_of(&bots),
        avg_all: mean_of(&alls),
        spread: sp,
        t_stat,
        equity_top: curve(&tops),
        equity_all: curve(&alls),
        importance: imp,
        verdict: verdict.into(),
    };
    let trained = Trained {
        kind: pr.model.clone(),
        params: net.p.clone(),
        mean,
        std,
        horizon: h,
        source: pr.source.clone(),
        trained_at: chrono::Utc::now().timestamp(),
        test_auc: auc,
        test_acc: accuracy,
    };
    if let Ok(j) = serde_json::to_string(&trained) {
        let _ = std::fs::write(format!("{}/ml_model.json", data_dir), j);
    }
    set(&state, |s| {
        s.status = "done".into();
        s.msg = "Finished".into();
        s.result = Some(res);
        s.model = Some(trained);
    });
}

// ---------------------------------------------------------------- real history from CSV

/// Reads `data/history/*.csv` (Stooq / Yahoo style: Date,Open,High,Low,Close[,Adj Close],Volume).
pub fn load_csvs(dir: &str) -> Vec<Series> {
    let mut out = vec![];
    let Ok(rd) = std::fs::read_dir(format!("{}/history", dir)) else { return out };
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("csv")) != Some(true) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let mut lines = text.lines();
        let Some(head) = lines.next() else { continue };
        let cols: Vec<String> = head.split(',').map(|c| c.trim().trim_matches('"').to_lowercase()).collect();
        let (Some(di), Some(ci)) = (cols.iter().position(|c| c == "date"), cols.iter().position(|c| c == "close")) else { continue };
        let vi = cols.iter().position(|c| c == "volume");
        let mut rows: Vec<(i64, f64, f64)> = vec![];
        for l in lines {
            let f: Vec<&str> = l.split(',').collect();
            if f.len() <= di.max(ci) {
                continue;
            }
            let Ok(dt) = chrono::NaiveDate::parse_from_str(f[di].trim().trim_matches('"'), "%Y-%m-%d") else { continue };
            let Ok(c) = f[ci].trim().parse::<f64>() else { continue };
            let v = vi.and_then(|i| f.get(i)).and_then(|x| x.trim().parse::<f64>().ok()).unwrap_or(1.0);
            if c > 0.0 {
                rows.push((dt.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp(), c, v));
            }
        }
        rows.sort_by_key(|r| r.0);
        if rows.len() < 150 {
            continue;
        }
        let start = rows.len().saturating_sub(2500);
        let rows = &rows[start..];
        out.push(Series {
            sym: path.file_stem().and_then(|s| s.to_str()).unwrap_or("?").to_uppercase(),
            t: rows.iter().map(|r| r.0).collect(),
            c: rows.iter().map(|r| r.1).collect(),
            v: rows.iter().map(|r| r.2).collect(),
        });
    }
    out
}
