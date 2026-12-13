//! Optional live-quote mode (Finnhub-compatible `/quote` endpoint).
//! The API key stays on this machine (env var or data/settings.json) and is
//! never logged or sent to the browser.
use crate::App;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct LiveState {
    pub key: Option<String>,
    pub paused: bool, // set after a 401/403 until the key changes
    pub last_error: Option<String>,
    pub calls: u64,
    pub ok: u64,
    pub last_ok_ts: i64,
}

#[derive(Deserialize)]
struct Quote {
    #[serde(default)] c: f64,
    #[serde(default)] pc: f64,
    #[serde(default)] o: f64,
    #[serde(default)] h: f64,
    #[serde(default)] l: f64,
    #[serde(default)] t: i64,
}

pub fn load_key(dir: &str) -> Option<String> {
    if let Ok(k) = std::env::var("FINNHUB_API_KEY") {
        let k = k.trim().to_string();
        if !k.is_empty() {
            return Some(k);
        }
    }
    let s = std::fs::read_to_string(format!("{}/settings.json", dir)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&s).ok()?;
    v.get("finnhub_key")?.as_str().map(|s| s.to_string()).filter(|s| !s.is_empty())
}

pub fn save_key(dir: &str, key: Option<&str>) {
    let v = serde_json::json!({ "finnhub_key": key.unwrap_or("") });
    let _ = std::fs::write(format!("{}/settings.json", dir), v.to_string());
}

pub async fn run(app: Arc<App>) {
    let base = std::env::var("LIVE_BASE").unwrap_or_else(|_| "https://finnhub.io/api/v1".into());
    let client = reqwest::Client::builder().timeout(Duration::from_secs(8)).build().unwrap();
    let mut polled: HashMap<String, Instant> = HashMap::new();
    let mut cursor: usize = 0;
    loop {
        tokio::time::sleep(Duration::from_millis(1100)).await;
        let key = {
            let l = app.live.lock().unwrap();
            if l.paused { None } else { l.key.clone() }
        };
        let Some(key) = key else { continue };

        // choose a symbol: priority (positions, watchlist, open stock) first
        let sym = {
            let m = app.market.lock().unwrap();
            let acct = app.account.lock().unwrap();
            let mut pri: Vec<String> = acct.positions.iter().map(|p| p.symbol.clone()).collect();
            pri.extend(acct.watchlist.iter().cloned());
            let f = app.focus.lock().unwrap().clone();
            if !f.is_empty() {
                pri.insert(0, f);
            }
            let stale = |s: &String| polled.get(s).map(|t| t.elapsed().as_secs() >= 20).unwrap_or(true);
            let us = |s: &String| m.index.get(s).map(|&i| matches!(m.stocks[i].exch.as_str(), "NYSE" | "NASDAQ" | "NYSE American")).unwrap_or(false);
            let pick = pri.into_iter().filter(|s| us(s)).find(stale);
            match pick {
                Some(s) => Some(s),
                None if !m.stocks.is_empty() => {
                    let n = m.stocks.len();
                    let mut found = None;
                    for _ in 0..n.min(50) {
                        cursor = (cursor + 1) % n;
                        let s = &m.stocks[cursor].symbol;
                        if !us(s) {
                            continue;
                        }
                        if polled.get(s).map(|t| t.elapsed().as_secs() >= 120).unwrap_or(true) {
                            found = Some(s.clone());
                            break;
                        }
                    }
                    found
                }
                None => None,
            }
        };
        let Some(sym) = sym else { continue };
        polled.insert(sym.clone(), Instant::now());

        app.live.lock().unwrap().calls += 1;
        let url = format!("{}/quote", base);
        let res = client.get(&url).query(&[("symbol", sym.as_str()), ("token", key.as_str())]).send().await;
        let resp = match res {
            Ok(r) => r,
            Err(e) => {
                // do not echo the URL (it contains the token)
                let msg = if e.is_timeout() { "request timed out".to_string() } else { "network error".to_string() };
                app.live.lock().unwrap().last_error = Some(msg);
                continue;
            }
        };
        let status = resp.status().as_u16();
        if status == 401 || status == 403 {
            let mut l = app.live.lock().unwrap();
            l.last_error = Some("API key rejected (HTTP ".to_string() + &status.to_string() + "). Live mode paused.");
            l.paused = true;
            continue;
        }
        if status == 429 {
            app.live.lock().unwrap().last_error = Some("Rate limited; backing off 30s".into());
            tokio::time::sleep(Duration::from_secs(30)).await;
            continue;
        }
        if status != 200 {
            app.live.lock().unwrap().last_error = Some(format!("HTTP {}", status));
            continue;
        }
        let body = resp.text().await.unwrap_or_default();
        let q: Quote = match serde_json::from_str(&body) {
            Ok(q) => q,
            Err(_) => {
                app.live.lock().unwrap().last_error = Some("unreadable response".into());
                continue;
            }
        };
        if q.c <= 0.0 || q.pc <= 0.0 {
            continue; // unknown symbol on this plan
        }
        let now = chrono::Utc::now().timestamp();
        let ts = if q.t > 0 { q.t } else { now };
        {
            let mut m = app.market.lock().unwrap();
            m.apply_quote(&sym, q.c, q.pc, q.o, q.h, q.l, ts);
        }
        let mut l = app.live.lock().unwrap();
        l.ok += 1;
        l.last_ok_ts = now;
        l.last_error = None;
    }
}
