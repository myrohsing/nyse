//! Market engine: stock universe, synthetic price history, and the live tick simulator.

use chrono::{Datelike, Duration, NaiveDate, Weekday};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rand_distr::StandardNormal;
use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};

pub const HIST_DAYS: usize = 260;
const MKT_SIGMA: f64 = 0.0075; // daily
const SEC_SIGMA: f64 = 0.0055; // daily

#[derive(Clone, Serialize)]
pub struct Candle {
    pub t: i64,
    pub o: f64,
    pub h: f64,
    pub l: f64,
    pub c: f64,
    pub v: f64,
}

#[derive(Clone)]
pub struct SeedRow {
    pub symbol: String,
    pub name: String,
    pub sector: String,
    pub industry: String,
    pub price: f64,
    pub mcap_bn: f64,
    pub pe: f64,
    pub dy: f64,
    pub beta: f64,
    pub exch: String,
    /// true when the profile (price, cap, ratios) was synthesised because only
    /// the listing (symbol + name) is known.
    pub simulated: bool,
}

#[derive(Clone, Serialize)]
pub struct NewsItem {
    pub id: u64,
    pub ts: i64,
    pub symbol: Option<String>,
    pub sector: Option<String>,
    pub headline: String,
    pub impact: f64,
    pub kind: String,
}

pub struct Stock {
    pub symbol: String,
    pub name: String,
    pub sector: String,
    pub industry: String,
    pub sector_idx: usize,
    pub price: f64,
    pub prev_close: f64,
    pub shares: f64,
    pub pe: f64,
    pub dy: f64,
    pub beta: f64,
    pub daily_vol: f64,
    pub avg_vol: f64,
    pub simulated: bool,
    pub exch: String,
    pub candles: Vec<Candle>,
    pub ticks: Vec<f32>,
    pub hi52: f64,
    pub lo52: f64,
    /// unix time of the last real quote applied (0 = purely simulated)
    pub live_ts: i64,
}

impl Stock {
    pub fn mcap(&self) -> f64 {
        self.price * self.shares
    }
    pub fn day(&self) -> &Candle {
        self.candles.last().unwrap()
    }
    pub fn change_pct(&self) -> f64 {
        (self.price / self.prev_close - 1.0) * 100.0
    }
}

pub struct Market {
    pub stocks: Vec<Stock>,
    pub index: HashMap<String, usize>,
    pub sectors: Vec<String>,
    hist_mkt: Vec<f64>,
    hist_sec: Vec<Vec<f64>>,
    pub day_ts: Vec<i64>,
    pub sim_date: NaiveDate,
    pub tick: u64,
    pub ticks_per_day: u64,
    pub day: u64,
    pub regime: String,
    regime_drift: f64,
    regime_left: u32,
    pub divisor: f64,
    pub idx_ticks: Vec<f32>,
    pub news: VecDeque<NewsItem>,
    news_id: u64,
    rng: StdRng,
}

fn gauss(rng: &mut StdRng) -> f64 {
    rng.sample(StandardNormal)
}

fn prev_weekday(mut d: NaiveDate) -> NaiveDate {
    loop {
        d -= Duration::days(1);
        if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) {
            return d;
        }
    }
}

fn next_weekday(mut d: NaiveDate) -> NaiveDate {
    loop {
        d += Duration::days(1);
        if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) {
            return d;
        }
    }
}

fn ts_of(d: NaiveDate) -> i64 {
    d.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp()
}

pub fn parse_seed(text: &str, exch: &str) -> Vec<SeedRow> {
    text.lines()
        .filter_map(|l| {
            let l = l.trim();
            if l.is_empty() || l.starts_with('#') {
                return None;
            }
            let f: Vec<&str> = l.split('|').collect();
            if f.len() < 9 {
                return None;
            }
            Some(SeedRow {
                symbol: f[0].trim().to_string(),
                name: f[1].trim().to_string(),
                sector: f[2].trim().to_string(),
                industry: f[3].trim().to_string(),
                price: f[4].trim().parse().ok()?,
                mcap_bn: f[5].trim().parse().ok()?,
                pe: f[6].trim().parse().ok()?,
                dy: f[7].trim().parse().ok()?,
                beta: f[8].trim().parse().ok()?,
                exch: exch.to_string(),
                simulated: false,
            })
        })
        .collect()
}

impl Market {
    pub fn new(seed: Vec<SeedRow>, ticks_per_day: u64) -> Self {
        let mut date = chrono::Local::now().date_naive();
        while matches!(date.weekday(), Weekday::Sat | Weekday::Sun) {
            date -= Duration::days(1);
        }
        let mut days = Vec::with_capacity(HIST_DAYS);
        let mut d = date;
        for _ in 0..HIST_DAYS {
            days.push(d);
            d = prev_weekday(d);
        }
        days.reverse();
        let day_ts: Vec<i64> = days.iter().map(|d| ts_of(*d)).collect();

        let mut rng = StdRng::from_entropy();
        let hist_mkt: Vec<f64> = (0..HIST_DAYS)
            .map(|_| 0.0003 + (MKT_SIGMA + 0.0015) * gauss(&mut rng))
            .collect();

        let mut m = Market {
            stocks: Vec::new(),
            index: HashMap::new(),
            sectors: Vec::new(),
            hist_mkt,
            hist_sec: Vec::new(),
            day_ts,
            sim_date: date,
            tick: 0,
            ticks_per_day,
            day: 1,
            regime: "Steady bull".into(),
            regime_drift: 0.0035,
            regime_left: 240,
            divisor: 1.0,
            idx_ticks: Vec::new(),
            news: VecDeque::new(),
            news_id: 0,
            rng,
        };
        for s in &seed {
            m.push_stock(s);
        }
        m.divisor = m.total_cap() / 20000.0;
        let v = m.index_value() as f32;
        m.idx_ticks.push(v);
        m
    }

    fn sector_index(&mut self, name: &str) -> usize {
        if let Some(i) = self.sectors.iter().position(|s| s == name) {
            return i;
        }
        self.sectors.push(name.to_string());
        let arr: Vec<f64> = (0..HIST_DAYS)
            .map(|_| SEC_SIGMA * gauss(&mut self.rng))
            .collect();
        self.hist_sec.push(arr);
        self.sectors.len() - 1
    }

    fn push_stock(&mut self, s: &SeedRow) {
        if self.index.contains_key(&s.symbol) {
            return;
        }
        let sec = self.sector_index(&s.sector);
        let n = HIST_DAYS;
        let price = s.price;
        let mut vol = 0.010 + 0.007 * s.beta + if s.pe == 0.0 { 0.006 } else { 0.0 };
        vol -= (s.dy / 100.0).min(0.07) * 0.08;
        let vol = vol.clamp(0.008, 0.05);
        let shares = s.mcap_bn * 1e9 / price;
        let avg_vol = (shares * 0.0045).clamp(3.0e5, 2.5e8);

        let prev_close = price / (1.0 + 0.4 * vol * gauss(&mut self.rng));
        let mut closes = vec![0.0f64; n - 1];
        closes[n - 2] = prev_close;
        for i in (0..n - 2).rev() {
            let r = s.beta * self.hist_mkt[i + 1]
                + self.hist_sec[sec][i + 1]
                + vol * 0.8 * gauss(&mut self.rng)
                + 0.0002;
            let r = r.clamp(-0.35, 0.35);
            closes[i] = (closes[i + 1] / (1.0 + r)).max(0.5);
        }
        let mut candles = Vec::with_capacity(n);
        for i in 0..n - 1 {
            let c = closes[i];
            let o = if i == 0 {
                c * (1.0 + 0.2 * vol * gauss(&mut self.rng))
            } else {
                closes[i - 1] * (1.0 + 0.25 * vol * gauss(&mut self.rng))
            };
            let up = (gauss(&mut self.rng).abs()) * 0.35 * vol;
            let dn = (gauss(&mut self.rng).abs()) * 0.35 * vol;
            let h = o.max(c) * (1.0 + up);
            let l = o.min(c) * (1.0 - dn);
            let ret = if i == 0 { 0.0 } else { (c / closes[i - 1] - 1.0).abs() };
            let v = avg_vol * (0.35 * gauss(&mut self.rng)).exp() * (1.0 + 9.0 * ret);
            candles.push(Candle { t: self.day_ts[i], o, h, l, c, v });
        }
        let t0 = self.day_ts[n - 1];
        let pre_v = avg_vol * self.rng.gen_range(0.05..0.2);
        candles.push(Candle { t: t0, o: price, h: price, l: price, c: price, v: pre_v });

        let hi52 = candles.iter().map(|c| c.h).fold(f64::MIN, f64::max);
        let lo52 = candles.iter().map(|c| c.l).fold(f64::MAX, f64::min);
        let ticks = vec![price as f32; self.tick as usize + 1];

        let st = Stock {
            symbol: s.symbol.clone(),
            name: s.name.clone(),
            sector: s.sector.clone(),
            industry: s.industry.clone(),
            sector_idx: sec,
            price,
            prev_close,
            shares,
            pe: s.pe,
            dy: s.dy,
            beta: s.beta,
            daily_vol: vol,
            avg_vol,
            simulated: s.simulated,
            exch: s.exch.clone(),
            candles,
            ticks,
            hi52,
            live_ts: 0,
            lo52,
        };
        self.index.insert(st.symbol.clone(), self.stocks.len());
        self.stocks.push(st);
    }

    /// Append extra listed companies at runtime, keeping index continuity.
    pub fn add_listing(&mut self, rows: &[SeedRow]) -> usize {
        let before = self.index_value();
        let n0 = self.stocks.len();
        for r in rows {
            self.push_stock(r);
        }
        let added = self.stocks.len() - n0;
        if added > 0 {
            self.divisor = self.total_cap() / before;
        }
        added
    }

    pub fn total_cap(&self) -> f64 {
        self.stocks.iter().map(|s| s.price * s.shares).sum()
    }
    pub fn index_value(&self) -> f64 {
        self.total_cap() / self.divisor
    }
    pub fn index_prev_close(&self) -> f64 {
        self.stocks.iter().map(|s| s.prev_close * s.shares).sum::<f64>() / self.divisor
    }
    pub fn index_daily(&self) -> Vec<(i64, f64)> {
        let n = HIST_DAYS;
        (0..n)
            .map(|i| {
                let tot: f64 = self.stocks.iter().map(|s| s.candles[i].c * s.shares).sum();
                (self.day_ts[i], tot / self.divisor)
            })
            .collect()
    }

    pub fn session_progress(&self) -> f64 {
        self.tick as f64 / self.ticks_per_day as f64
    }

    pub fn quote(&self, i: usize) -> (f64, f64, f64) {
        let p = self.stocks[i].price;
        let spread = (p * 0.0004).max(0.01);
        let bid = ((p - spread / 2.0) * 100.0).round() / 100.0;
        let ask = ((p + spread / 2.0) * 100.0).round() / 100.0;
        (bid.max(0.01), ask.max(0.02), p)
    }

    /// Synthetic level-2 order book around the current price.
    pub fn book(&mut self, i: usize) -> (Vec<(f64, u64)>, Vec<(f64, u64)>) {
        let (bid, ask, _) = self.quote(i);
        let avg = self.stocks[i].avg_vol;
        let base = (avg / 900.0).max(100.0);
        let tick = ((self.stocks[i].price * 0.0002).max(0.01) * 100.0).round() / 100.0;
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for k in 0..10 {
            let sz = |rng: &mut StdRng| ((base * rng.gen_range(0.2..1.6) * (1.0 + k as f64 * 0.15)) as u64 / 100 + 1) * 100;
            bids.push((((bid - tick * k as f64) * 100.0).round() / 100.0, sz(&mut self.rng)));
            asks.push((((ask + tick * k as f64) * 100.0).round() / 100.0, sz(&mut self.rng)));
        }
        (bids, asks)
    }

    fn rollover(&mut self) {
        self.sim_date = next_weekday(self.sim_date);
        let ts = ts_of(self.sim_date);
        self.day_ts.remove(0);
        self.day_ts.push(ts);
        for st in self.stocks.iter_mut() {
            let close = st.price;
            let gap = if st.live_ts > 0 { 1.0 } else { 1.0 + 0.25 * st.daily_vol * gauss(&mut self.rng) };
            let open = (close * gap).max(0.5);
            st.prev_close = close;
            st.price = open;
            st.candles.remove(0);
            st.candles.push(Candle { t: ts, o: open, h: open, l: open, c: open, v: 0.0 });
            st.ticks.clear();
            st.ticks.push(open as f32);
        }
        self.tick = 0;
        self.day += 1;
        self.idx_ticks.clear();
        let v = self.index_value() as f32;
        self.idx_ticks.push(v);
    }

    fn pick_regime(&mut self) {
        let table: [(&str, f64, f64); 5] = [
            ("Steady bull", 0.0035, 3.0),
            ("Choppy", 0.0, 3.0),
            ("Risk-off", -0.0045, 1.5),
            ("Rally", 0.009, 1.0),
            ("Sell-off", -0.011, 1.0),
        ];
        let total: f64 = table.iter().map(|t| t.2).sum();
        let mut r = self.rng.gen_range(0.0..total);
        for t in table.iter() {
            if r < t.2 {
                self.regime = t.0.to_string();
                self.regime_drift = t.1;
                break;
            }
            r -= t.2;
        }
        self.regime_left = self.rng.gen_range(120..420);
    }

    fn pick_weighted(&mut self) -> usize {
        let a = self.rng.gen_range(0..self.stocks.len());
        let b = self.rng.gen_range(0..self.stocks.len());
        if self.stocks[a].mcap() > self.stocks[b].mcap() { a } else { b }
    }

    fn gen_news(&mut self, now: i64) -> Option<NewsItem> {
        if self.stocks.is_empty() {
            return None;
        }
        self.news_id += 1;
        let id = self.news_id;
        let roll: f64 = self.rng.gen();
        if roll < 0.80 {
            let i = self.pick_weighted();
            let (name, sym) = (self.stocks[i].name.clone(), self.stocks[i].symbol.clone());
            let short = name.split(',').next().unwrap_or(&name).to_string();
            let k = self.rng.gen_range(0..9);
            let mag = |rng: &mut StdRng, lo: f64, hi: f64| rng.gen_range(lo..hi) / 100.0;
            let (kind, headline, pct) = match k {
                0 => ("earnings", format!("{} beats earnings estimates and raises full-year outlook", short), mag(&mut self.rng, 2.5, 8.0)),
                1 => ("earnings", format!("{} misses on revenue; shares slide after guidance cut", short), -mag(&mut self.rng, 2.5, 9.0)),
                2 => ("analyst", format!("Analysts upgrade {} to Buy on improving margins", sym), mag(&mut self.rng, 1.2, 3.8)),
                3 => ("analyst", format!("{} downgraded as growth outlook cools", sym), -mag(&mut self.rng, 1.2, 3.8)),
                4 => ("product", format!("{} unveils new product line to strong early reception", short), mag(&mut self.rng, 1.5, 5.0)),
                5 => ("regulatory", format!("Regulators open probe into {}; shares tumble", short), -mag(&mut self.rng, 2.0, 7.0)),
                6 => ("deal", format!("{} reportedly exploring strategic acquisition", short), mag(&mut self.rng, 3.0, 11.0)),
                7 => ("buyback", format!("{} announces expanded share buyback programme", short), mag(&mut self.rng, 0.8, 2.8)),
                _ => ("guidance", format!("{} warns on margins as input costs climb", short), -mag(&mut self.rng, 1.5, 5.5)),
            };
            if self.stocks[i].live_ts > 0 {
                return None;
            }
            let st = &mut self.stocks[i];
            st.price = (st.price * (1.0 + pct)).max(0.5);
            let av = st.avg_vol;
            st.candles.last_mut().unwrap().v += av * 0.12;
            Some(NewsItem { id, ts: now, symbol: Some(sym), sector: None, headline, impact: pct * 100.0, kind: kind.into() })
        } else if roll < 0.93 {
            let si = self.rng.gen_range(0..self.sectors.len());
            let sec = self.sectors[si].clone();
            let up = self.rng.gen_bool(0.5);
            let pct = self.rng.gen_range(0.5..1.6) / 100.0 * if up { 1.0 } else { -1.0 };
            let headline = if up {
                format!("{} stocks rally as sentiment improves", sec)
            } else {
                format!("{} stocks sell off on rate worries", sec)
            };
            for st in self.stocks.iter_mut().filter(|s| s.sector_idx == si && s.live_ts == 0) {
                st.price = (st.price * (1.0 + pct * st.beta.max(0.3))).max(0.5);
            }
            Some(NewsItem { id, ts: now, symbol: None, sector: Some(sec), headline, impact: pct * 100.0, kind: "sector".into() })
        } else {
            let opts: [(&str, f64); 6] = [
                ("Fed signals patience on rates; markets cheer", 0.8),
                ("Hotter-than-expected inflation print rattles markets", -0.9),
                ("Strong jobs report lifts risk appetite", 0.6),
                ("Treasury yields spike, pressuring equities", -0.7),
                ("Consumer confidence beats forecasts", 0.5),
                ("Geopolitical tensions weigh on global stocks", -0.8),
            ];
            let (h, base) = opts[self.rng.gen_range(0..opts.len())];
            let pct = base * self.rng.gen_range(0.6..1.4) / 100.0;
            for st in self.stocks.iter_mut().filter(|s| s.live_ts == 0) {
                st.price = (st.price * (1.0 + pct * st.beta)).max(0.5);
            }
            Some(NewsItem { id, ts: now, symbol: None, sector: None, headline: h.to_string(), impact: pct * 100.0, kind: "macro".into() })
        }
    }

    /// Apply a real quote. History stays synthetic but is rescaled once so it
    /// joins up with the real previous close.
    pub fn apply_quote(&mut self, sym: &str, c: f64, pc: f64, o: f64, h: f64, l: f64, ts: i64) -> bool {
        let Some(&i) = self.index.get(sym) else { return false };
        let st = &mut self.stocks[i];
        let n = st.candles.len();
        if st.live_ts == 0 && n >= 2 {
            let base = st.candles[n - 2].c;
            if base > 0.0 {
                let f = pc / base;
                for cd in st.candles[..n - 1].iter_mut() {
                    cd.o *= f; cd.h *= f; cd.l *= f; cd.c *= f;
                }
                st.hi52 *= f;
                st.lo52 *= f;
            }
        }
        st.live_ts = ts;
        st.price = c;
        st.prev_close = pc;
        let d = st.candles.last_mut().unwrap();
        let op = if o > 0.0 { o } else { c };
        d.o = op;
        d.h = if h > 0.0 { h.max(c) } else { c.max(op) };
        d.l = if l > 0.0 { l.min(c) } else { c.min(op) };
        d.c = c;
        if c > st.hi52 { st.hi52 = c; }
        if c < st.lo52 { st.lo52 = c; }
        true
    }

    /// Advance the market by one tick. Returns any freshly generated headlines.
    pub fn step(&mut self) -> Vec<NewsItem> {
        if self.tick >= self.ticks_per_day {
            self.rollover();
        }
        let now = chrono::Utc::now().timestamp();
        let mut fresh = Vec::new();

        if self.regime_left == 0 {
            self.pick_regime();
        } else {
            self.regime_left -= 1;
        }
        if self.rng.gen_bool(0.09) {
            if let Some(n) = self.gen_news(now) {
                self.news.push_front(n.clone());
                self.news.truncate(80);
                fresh.push(n);
            }
        }

        let t = self.ticks_per_day as f64;
        let sqt = t.sqrt();
        let mkt = self.regime_drift / t + MKT_SIGMA / sqt * gauss(&mut self.rng);
        let sec_r: Vec<f64> = (0..self.sectors.len())
            .map(|_| SEC_SIGMA / sqt * gauss(&mut self.rng))
            .collect();

        for st in self.stocks.iter_mut() {
            if st.live_ts > 0 {
                st.ticks.push(st.price as f32);
                continue;
            }
            let z = gauss(&mut self.rng);
            let r = st.beta * mkt + sec_r[st.sector_idx] + st.daily_vol * 0.8 / sqt * z;
            st.price = (st.price * (1.0 + r)).max(0.5);
            let p = st.price;
            let burst = 1.0 + 60.0 * r.abs() / (st.daily_vol / sqt).max(1e-9) * 0.02;
            let dv = st.avg_vol / t * self.rng.gen_range(0.3..2.0) * burst;
            let c = st.candles.last_mut().unwrap();
            c.c = p;
            if p > c.h {
                c.h = p;
            }
            if p < c.l {
                c.l = p;
            }
            c.v += dv;
            if p > st.hi52 {
                st.hi52 = p;
            }
            if p < st.lo52 {
                st.lo52 = p;
            }
            st.ticks.push(p as f32);
        }
        self.tick += 1;
        let v = self.index_value() as f32;
        self.idx_ticks.push(v);
        fresh
    }
}

// ---- helpers used by the API ----

pub fn hash_of(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}
