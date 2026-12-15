mod listing;
mod live;
mod ml;
mod market;
mod trading;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path, State,
    },
    http::StatusCode,
    response::{Html, IntoResponse},
    routing::{delete, get, post},
    Json, Router,
};
use market::{Market, Stock};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering as AtOrd};
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;
use trading::{Account, OrderReq};

struct App {
    market: Mutex<Market>,
    account: Mutex<Account>,
    tx: broadcast::Sender<String>,
    last: Mutex<String>,
    data_dir: String,
    speed: AtomicU32,
    live: Mutex<live::LiveState>,
    focus: Mutex<String>,
    ml: Arc<Mutex<ml::MlState>>,
}
type S = Arc<App>;
type Res = Result<Json<Value>, (StatusCode, Json<Value>)>;

fn err(code: StatusCode, msg: impl Into<String>) -> (StatusCode, Json<Value>) {
    (code, Json(json!({ "error": msg.into() })))
}

fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn persist(app: &App, acct: &Account) {
    let path = format!("{}/account.json", app.data_dir);
    if let Ok(s) = serde_json::to_string(acct) {
        let _ = std::fs::write(path, s);
    }
}

fn stock_row(s: &Stock) -> Value {
    let d = s.day();
    json!({
        "s": s.symbol, "n": s.name, "sec": s.sector, "ind": s.industry,
        "p": s.price, "pc": s.prev_close, "o": d.o, "h": d.h, "l": d.l, "v": d.v,
        "mc": s.mcap(), "pe": s.pe, "dy": s.dy, "b": s.beta,
        "w52h": s.hi52, "w52l": s.lo52, "av": s.avg_vol, "sim": s.simulated, "x": s.exch, "lv": s.live_ts
    })
}

// ---------- indicators ----------
fn sma(c: &[f64], n: usize) -> Option<f64> {
    (c.len() >= n).then(|| c[c.len() - n..].iter().sum::<f64>() / n as f64)
}
fn rsi(c: &[f64], n: usize) -> Option<f64> {
    if c.len() <= n {
        return None;
    }
    let (mut g, mut l) = (0.0, 0.0);
    for i in 1..=n {
        let d = c[i] - c[i - 1];
        if d > 0.0 { g += d } else { l -= d }
    }
    g /= n as f64;
    l /= n as f64;
    for i in n + 1..c.len() {
        let d = c[i] - c[i - 1];
        g = (g * (n - 1) as f64 + d.max(0.0)) / n as f64;
        l = (l * (n - 1) as f64 + (-d).max(0.0)) / n as f64;
    }
    Some(if l == 0.0 { 100.0 } else { 100.0 - 100.0 / (1.0 + g / l) })
}

// ---------- handlers ----------
async fn index() -> Html<&'static str> {
    Html(include_str!("../static/index.html"))
}

async fn api_stocks(State(a): State<S>) -> Json<Value> {
    let m = a.market.lock().unwrap();
    Json(Value::Array(m.stocks.iter().map(stock_row).collect()))
}

async fn api_stock(State(a): State<S>, Path(sym): Path<String>) -> Res {
    let mut m = a.market.lock().unwrap();
    let sym = sym.to_uppercase();
    *a.focus.lock().unwrap() = sym.clone();
    let i = *m.index.get(&sym).ok_or_else(|| err(StatusCode::NOT_FOUND, "unknown symbol"))?;
    let (bids, asks) = m.book(i);
    let (bid, ask, _) = m.quote(i);
    let s = &m.stocks[i];
    let closes: Vec<f64> = s.candles.iter().map(|c| c.c).collect();
    let peers: Vec<Value> = {
        let mut v: Vec<&Stock> = m.stocks.iter().filter(|x| x.sector_idx == s.sector_idx && x.symbol != s.symbol).collect();
        v.sort_by(|a, b| b.mcap().partial_cmp(&a.mcap()).unwrap());
        v.into_iter().take(8).map(stock_row).collect()
    };
    let mut row = stock_row(s);
    let o = row.as_object_mut().unwrap();
    o.insert("bid".into(), json!(bid));
    o.insert("ask".into(), json!(ask));
    o.insert("candles".into(), json!(s.candles));
    o.insert("ticks".into(), json!(s.ticks));
    o.insert("tpd".into(), json!(m.ticks_per_day));
    o.insert("bids".into(), json!(bids));
    o.insert("asks".into(), json!(asks));
    o.insert("peers".into(), Value::Array(peers));
    o.insert("sma20".into(), json!(sma(&closes, 20)));
    o.insert("sma50".into(), json!(sma(&closes, 50)));
    o.insert("sma200".into(), json!(sma(&closes, 200)));
    o.insert("rsi".into(), json!(rsi(&closes, 14)));
    o.insert("news".into(), json!(m.news.iter().filter(|n| n.symbol.as_deref() == Some(&sym)).take(10).collect::<Vec<_>>()));
    Ok(Json(row))
}

async fn api_market(State(a): State<S>) -> Json<Value> {
    let m = a.market.lock().unwrap();
    let idx = m.index_value();
    let prev = m.index_prev_close();
    let (mut adv, mut dec, mut unch) = (0, 0, 0);
    let mut sec: Vec<(f64, f64, f64, usize)> = vec![(0.0, 0.0, 0.0, 0); m.sectors.len()];
    for s in &m.stocks {
        let ch = s.change_pct();
        if ch > 0.005 { adv += 1 } else if ch < -0.005 { dec += 1 } else { unch += 1 }
        let e = &mut sec[s.sector_idx];
        e.0 += s.mcap();
        e.1 += s.prev_close * s.shares;
        e.2 += s.day().v * s.price;
        e.3 += 1;
    }
    let sectors: Vec<Value> = m.sectors.iter().zip(sec.iter()).map(|(n, e)| {
        json!({"name": n, "mcap": e.0, "chg": (e.0 / e.1 - 1.0) * 100.0, "dollar_vol": e.2, "count": e.3})
    }).collect();
    let mut order: Vec<usize> = (0..m.stocks.len()).collect();
    order.sort_by(|&x, &y| m.stocks[y].change_pct().partial_cmp(&m.stocks[x].change_pct()).unwrap());
    let top = |v: &[usize]| -> Vec<Value> { v.iter().map(|&i| stock_row(&m.stocks[i])).collect() };
    let gainers = top(&order[..order.len().min(10)]);
    let losers = top(&order[order.len().saturating_sub(10)..].iter().rev().cloned().collect::<Vec<_>>());
    let mut by_vol: Vec<usize> = (0..m.stocks.len()).collect();
    by_vol.sort_by(|&x, &y| (m.stocks[y].day().v * m.stocks[y].price).partial_cmp(&(m.stocks[x].day().v * m.stocks[x].price)).unwrap());
    let active = top(&by_vol[..by_vol.len().min(10)]);
    let daily: Vec<Value> = m.index_daily().into_iter().map(|(t, v)| json!([t, r2(v)])).collect();
    Json(json!({
        "index": idx, "index_prev": prev, "index_ticks": m.idx_ticks, "index_daily": daily,
        "adv": adv, "dec": dec, "unch": unch, "count": m.stocks.len(),
        "sectors": sectors, "gainers": gainers, "losers": losers, "active": active,
        "news": m.news.iter().take(40).collect::<Vec<_>>(),
        "regime": m.regime, "day": m.day, "date": m.sim_date.to_string(),
        "progress": m.session_progress(), "tpd": m.ticks_per_day,
        "total_cap": m.total_cap(),
    }))
}

async fn api_account(State(a): State<S>) -> Json<Value> {
    let m = a.market.lock().unwrap();
    let acct = a.account.lock().unwrap();
    Json(acct.snapshot(&m))
}

async fn api_order(State(a): State<S>, Json(req): Json<OrderReq>) -> Res {
    let m = a.market.lock().unwrap();
    let mut acct = a.account.lock().unwrap();
    let o = acct.place_order(&m, req).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    persist(&a, &acct);
    Ok(Json(json!({ "order": o, "account": acct.snapshot(&m) })))
}

async fn api_cancel(State(a): State<S>, Path(id): Path<u64>) -> Res {
    let m = a.market.lock().unwrap();
    let mut acct = a.account.lock().unwrap();
    if !acct.cancel(id) {
        return Err(err(StatusCode::NOT_FOUND, "no such open order"));
    }
    persist(&a, &acct);
    Ok(Json(acct.snapshot(&m)))
}

async fn api_watch(State(a): State<S>, Path(sym): Path<String>) -> Res {
    let m = a.market.lock().unwrap();
    let mut acct = a.account.lock().unwrap();
    let sym = sym.to_uppercase();
    if !m.index.contains_key(&sym) {
        return Err(err(StatusCode::NOT_FOUND, "unknown symbol"));
    }
    let on = acct.toggle_watch(&sym);
    persist(&a, &acct);
    Ok(Json(json!({ "watching": on, "watchlist": acct.watchlist })))
}

async fn api_reset(State(a): State<S>, body: Option<Json<Value>>) -> Res {
    let m = a.market.lock().unwrap();
    let mut acct = a.account.lock().unwrap();
    let cash = body
        .and_then(|b| b.get("cash").and_then(|c| c.as_f64()))
        .filter(|c| *c >= 1000.0 && *c <= 1e10)
        .unwrap_or(100_000.0);
    *acct = Account::new(cash);
    persist(&a, &acct);
    Ok(Json(acct.snapshot(&m)))
}

async fn api_alert_add(State(a): State<S>, Json(b): Json<Value>) -> Res {
    let sym = b.get("symbol").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let price = b.get("price").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let m = a.market.lock().unwrap();
    let mut acct = a.account.lock().unwrap();
    acct.add_alert(&m, &sym, price).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    persist(&a, &acct);
    Ok(Json(acct.snapshot(&m)))
}

async fn api_alert_del(State(a): State<S>, Path(id): Path<u64>) -> Res {
    let m = a.market.lock().unwrap();
    let mut acct = a.account.lock().unwrap();
    if !acct.remove_alert(id) {
        return Err(err(StatusCode::NOT_FOUND, "no such alert"));
    }
    persist(&a, &acct);
    Ok(Json(acct.snapshot(&m)))
}

async fn api_speed(State(a): State<S>, Json(b): Json<Value>) -> Res {
    let sp = b.get("speed").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
    if ![0u32, 1, 2, 5, 10, 25].contains(&sp) {
        return Err(err(StatusCode::BAD_REQUEST, "speed must be one of 0,1,2,5,10,25"));
    }
    a.speed.store(sp, AtOrd::Relaxed);
    Ok(Json(json!({ "speed": sp })))
}

fn live_status(a: &App) -> Value {
    let l = a.live.lock().unwrap();
    let m = a.market.lock().unwrap();
    let now = chrono::Utc::now().timestamp();
    let n = m.stocks.iter().filter(|s| s.live_ts > 0).count();
    let fresh = m.stocks.iter().filter(|s| s.live_ts > 0 && now - s.live_ts < 1200).count();
    json!({
        "enabled": l.key.is_some() && !l.paused, "has_key": l.key.is_some(),
        "key_hint": l.key.as_ref().map(|k| format!("…{}", &k[k.len().saturating_sub(4)..])),
        "paused": l.paused, "last_error": l.last_error, "calls": l.calls, "ok": l.ok,
        "last_ok_ts": l.last_ok_ts, "live_count": n, "fresh_count": fresh, "total": m.stocks.len(),
    })
}

async fn api_live_get(State(a): State<S>) -> Json<Value> {
    Json(live_status(&a))
}

async fn api_live_set(State(a): State<S>, Json(b): Json<Value>) -> Res {
    let raw = b.get("key").and_then(|v| v.as_str()).unwrap_or("");
    // tolerate pasted quotes, spaces and a "token=" prefix
    let key: String = raw
        .trim()
        .trim_start_matches("token=")
        .trim_matches(|c: char| c == '"' || c == '\'' || c.is_whitespace())
        .to_string();
    if key.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "Paste your Finnhub API key first"));
    }
    if key.len() < 8 || key.len() > 200 || key.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(err(StatusCode::BAD_REQUEST, "That does not look like a Finnhub API key (it is usually about 20 letters and digits with no spaces)"));
    }
    live::save_key(&a.data_dir, Some(&key));
    {
        let mut l = a.live.lock().unwrap();
        l.key = Some(key);
        l.paused = false;
        l.last_error = None;
    }
    Ok(Json(live_status(&a)))
}

async fn api_live_del(State(a): State<S>) -> Json<Value> {
    live::save_key(&a.data_dir, None);
    for st in a.market.lock().unwrap().stocks.iter_mut() {
        st.live_ts = 0; // back to simulation
    }
    {
        let mut l = a.live.lock().unwrap();
        l.key = None;
        l.paused = false;
        l.last_error = None;
    }
    Json(live_status(&a))
}

fn stock_series(st: &Stock, drop_last: bool) -> ml::Series {
    let n = st.candles.len() - if drop_last { 1 } else { 0 };
    let mut c: Vec<f64> = st.candles[..n].iter().map(|x| x.c).collect();
    if !drop_last {
        if let Some(l) = c.last_mut() {
            *l = st.price;
        }
    }
    ml::Series { sym: st.symbol.clone(), t: st.candles[..n].iter().map(|x| x.t).collect(), c, v: st.candles[..n].iter().map(|x| x.v.max(1.0)).collect() }
}

async fn api_ml_train(State(a): State<S>, Json(b): Json<Value>) -> Res {
    if a.ml.lock().unwrap().status == "training" {
        return Err(err(StatusCode::CONFLICT, "A model is already training"));
    }
    let model = b.get("model").and_then(|v| v.as_str()).unwrap_or("mlp");
    let source = b.get("source").and_then(|v| v.as_str()).unwrap_or("sim");
    if !["logit", "mlp"].contains(&model) || !["sim", "csv"].contains(&source) {
        return Err(err(StatusCode::BAD_REQUEST, "Unknown model or data source"));
    }
    let horizon = b.get("horizon").and_then(|v| v.as_u64()).unwrap_or(5).clamp(1, 20) as usize;
    let epochs = b.get("epochs").and_then(|v| v.as_u64()).unwrap_or(40).clamp(1, 200) as usize;
    let max_stocks = b.get("max_stocks").and_then(|v| v.as_u64()).unwrap_or(600).clamp(50, 3000) as usize;
    let series = if source == "csv" {
        let s = ml::load_csvs(&a.data_dir);
        if s.len() < 5 {
            return Err(err(StatusCode::BAD_REQUEST, format!("Found {} usable CSV files in {}/history (need at least 5 with 150+ rows). See the README.", s.len(), a.data_dir)));
        }
        s
    } else {
        let m = a.market.lock().unwrap();
        let mut idx: Vec<usize> = (0..m.stocks.len()).collect();
        idx.sort_by(|&x, &y| (m.stocks[y].price * m.stocks[y].shares).partial_cmp(&(m.stocks[x].price * m.stocks[x].shares)).unwrap());
        idx.truncate(max_stocks);
        idx.into_iter().map(|i| stock_series(&m.stocks[i], true)).collect()
    };
    let params = ml::Params { model: model.into(), horizon, epochs, source: source.into(), max_stocks };
    let state = a.ml.clone();
    let dir = a.data_dir.clone();
    {
        let mut s = state.lock().unwrap();
        s.status = "training".into();
        s.msg = "Starting…".into();
        s.log.clear();
        s.epoch = 0;
        s.epochs = epochs;
        s.result = None;
        s.error = None;
    }
    tokio::task::spawn_blocking(move || {
        let st2 = state.clone();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ml::run_training(series, params, state, dir))).is_err() {
            let mut s = st2.lock().unwrap();
            s.status = "error".into();
            s.error = Some("Training crashed unexpectedly".into());
        }
    });
    Ok(Json(json!({"ok": true})))
}

async fn api_ml_status(State(a): State<S>) -> Json<Value> {
    let s = a.ml.lock().unwrap();
    Json(json!({
        "status": s.status, "msg": s.msg, "epoch": s.epoch, "epochs": s.epochs, "error": s.error,
        "log": s.log, "result": s.result,
        "model": s.model.as_ref().map(|t| json!({"kind": t.kind, "horizon": t.horizon, "source": t.source, "trained_at": t.trained_at, "auc": t.test_auc, "acc": t.test_acc})),
    }))
}

async fn api_ml_predictions(State(a): State<S>) -> Res {
    let Some(model) = a.ml.lock().unwrap().model.clone() else {
        return Err(err(StatusCode::BAD_REQUEST, "Train a model first"));
    };
    let m = a.market.lock().unwrap();
    let mut rows: Vec<(String, f32)> = vec![];
    for st in m.stocks.iter() {
        if st.candles.len() < 60 {
            continue;
        }
        let s = stock_series(st, false);
        if let Some(f) = ml::latest_features(&s) {
            rows.push((st.symbol.clone(), ml::predict_raw(&model, &f)));
        }
    }
    rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let n = rows.len();
    let fmt = |r: &[(String, f32)]| -> Vec<Value> {
        r.iter().map(|(s, p)| { let st = &m.stocks[m.index[s]]; json!({"s": s, "n": st.name, "x": st.exch, "p": p, "px": st.price}) }).collect()
    };
    let up = rows.iter().filter(|r| r.1 >= 0.5).count();
    Ok(Json(json!({"top": fmt(&rows[..rows.len().min(15)]), "bottom": fmt(&rows[n.saturating_sub(15)..]), "count": n, "bullish": up, "horizon": model.horizon})))
}

async fn api_ml_predict_one(State(a): State<S>, Path(sym): Path<String>) -> Res {
    let Some(model) = a.ml.lock().unwrap().model.clone() else {
        return Err(err(StatusCode::NOT_FOUND, "no model"));
    };
    let m = a.market.lock().unwrap();
    let Some(&i) = m.index.get(&sym.to_uppercase()) else { return Err(err(StatusCode::NOT_FOUND, "unknown symbol")) };
    let s = stock_series(&m.stocks[i], false);
    let Some(f) = ml::latest_features(&s) else { return Err(err(StatusCode::NOT_FOUND, "not enough history")) };
    let (p, d) = ml::explain(&model, &f);
    Ok(Json(json!({"p": p, "horizon": model.horizon, "auc": model.test_auc, "source": model.source, "drivers": d})))
}

async fn ws_handler(ws: WebSocketUpgrade, State(a): State<S>) -> impl IntoResponse {
    ws.on_upgrade(move |sock| ws_loop(sock, a))
}

async fn ws_loop(mut sock: WebSocket, a: S) {
    let mut rx = a.tx.subscribe();
    let first = a.last.lock().unwrap().clone();
    if !first.is_empty() && sock.send(Message::Text(first)).await.is_err() {
        return;
    }
    loop {
        match rx.recv().await {
            Ok(msg) => {
                if sock.send(Message::Text(msg)).await.is_err() {
                    break;
                }
            }
            Err(broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => break,
        }
    }
}

fn env_or<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Starts the market simulator and web server. If `ready` is given, the bound port is sent on it
/// once the server is listening (used by the desktop wrapper). Never returns while serving.
pub async fn run_server(ready: Option<std::sync::mpsc::Sender<u16>>) {
    let tick_ms: u64 = env_or("TICK_MS", 1000);
    let day_secs: u64 = env_or("SIM_DAY_SECS", 900);
    let port: u16 = env_or("PORT", 8080);
    let host: String = env_or("HOST", "127.0.0.1".to_string());
    let data_dir: String = env_or("NYSE_DATA_DIR", "data".to_string());
    let sync: bool = env_or("NYSE_SYNC", 1u8) != 0;
    let _ = std::fs::create_dir_all(&data_dir);

    let mut seed = market::parse_seed(include_str!("../data/nyse_seed.txt"), "NYSE");
    for (code, text) in [
        ("NASDAQ", include_str!("../data/exch/NASDAQ.txt")),
        ("LSE", include_str!("../data/exch/LSE.txt")),
        ("JSE", include_str!("../data/exch/JSE.txt")),
        ("ZSE", include_str!("../data/exch/ZSE.txt")),
        ("TSX", include_str!("../data/exch/TSX.txt")),
        ("XETRA", include_str!("../data/exch/XETRA.txt")),
        ("EURONEXT", include_str!("../data/exch/EURONEXT.txt")),
        ("TSE", include_str!("../data/exch/TSE.txt")),
        ("HKEX", include_str!("../data/exch/HKEX.txt")),
        ("SSE/SZSE", include_str!("../data/exch/CHINA.txt")),
        ("NSE India", include_str!("../data/exch/NSE.txt")),
        ("ASX", include_str!("../data/exch/ASX.txt")),
    ] {
        seed.extend(market::parse_seed(text, code));
    }
    let ticks_per_day = (day_secs * 1000 / tick_ms).max(60);
    let mut mk = Market::new(seed, ticks_per_day);
    println!("Loaded {} curated companies across {} sectors", mk.stocks.len(), mk.sectors.len());

    // Cached full listing (from a previous sync, or dropped in by the user).
    let cache = format!("{}/nyse_listing.txt", data_dir);
    let cache_nq = format!("{}/nasdaq_listing.txt", data_dir);
    if let Ok(text) = std::fs::read_to_string(&cache) {
        let known: HashSet<String> = mk.index.keys().cloned().collect();
        let n = mk.add_listing(&listing::parse_listing(&text, &known));
        println!("Added {} more NYSE / NYSE American companies from cached listing", n);
    }
    if let Ok(text) = std::fs::read_to_string(&cache_nq) {
        let known: HashSet<String> = mk.index.keys().cloned().collect();
        let n = mk.add_listing(&listing::parse_nasdaq(&text, &known));
        println!("Added {} more Nasdaq companies from cached listing", n);
    }

    let acct: Account = std::fs::read_to_string(format!("{}/account.json", data_dir))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| Account::new(100_000.0));

    let (tx, _) = broadcast::channel::<String>(16);
    let app: S = Arc::new(App {
        market: Mutex::new(mk),
        account: Mutex::new(acct),
        tx,
        last: Mutex::new(String::new()),
        data_dir,
        speed: AtomicU32::new(1),
        live: Mutex::new(live::LiveState::default()),
        focus: Mutex::new(String::new()),
        ml: Arc::new(Mutex::new(ml::MlState { status: "idle".into(), ..Default::default() })),
    });
    if let Ok(j) = std::fs::read_to_string(format!("{}/ml_model.json", app.data_dir)) {
        if let Ok(t) = serde_json::from_str::<ml::Trained>(&j) {
            app.ml.lock().unwrap().model = Some(t);
        }
    }
    {
        let k = live::load_key(&app.data_dir);
        if k.is_some() {
            println!("Live quotes: API key found, live mode on");
        }
        app.live.lock().unwrap().key = k;
        tokio::spawn(live::run(app.clone()));
    }

    // Background: refresh the US listings (NYSE, NYSE American, Nasdaq) from the public directory.
    if sync {
        for (nasdaq, path, url) in [(false, cache.clone(), listing::URL_OTHER), (true, cache_nq.clone(), listing::URL_NASDAQ)] {
            let a = app.clone();
            tokio::spawn(async move {
                let stale = std::fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .map(|t| t.elapsed().map(|e| e.as_secs() > 7 * 86400).unwrap_or(true))
                    .unwrap_or(true);
                if !stale {
                    return;
                }
                match listing::download(url).await {
                    Ok(text) => {
                        let _ = std::fs::write(&path, &text);
                        let mut m = a.market.lock().unwrap();
                        let known: HashSet<String> = m.index.keys().cloned().collect();
                        let rows = if nasdaq { listing::parse_nasdaq(&text, &known) } else { listing::parse_listing(&text, &known) };
                        let n = m.add_listing(&rows);
                        println!("Listing sync: added {} companies (total {})", n, m.stocks.len());
                    }
                    Err(e) => println!("Listing sync skipped ({}). Running with the curated lists only.", e),
                }
            });
        }
    }

    // Simulation loop.
    {
        let a = app.clone();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(std::time::Duration::from_millis(tick_ms));
            let mut n: u64 = 0;
            loop {
                iv.tick().await;
                n += 1;
                let sp = a.speed.load(AtOrd::Relaxed);
                let msg = {
                    let mut m = a.market.lock().unwrap();
                    let mut acct = a.account.lock().unwrap();
                    let mut news = Vec::new();
                    let mut fills: Vec<Value> = Vec::new();
                    let mut idxs: Vec<f64> = Vec::new();
                    for _ in 0..sp {
                        news.extend(m.step());
                        fills.extend(acct.process(&m));
                        idxs.push(r2(m.index_value()));
                    }
                    if n % 5 == 0 {
                        acct.record_equity(&m);
                    }
                    if !fills.is_empty() || n % 20 == 0 {
                        persist(&a, &acct);
                    }
                    let (mut p, mut h, mut l, mut v) = (vec![], vec![], vec![], vec![]);
                    let (mut pcs, mut lvs) = (vec![], vec![]);
                    for s in &m.stocks {
                        let d = s.day();
                        p.push(r2(s.price));
                        h.push(r2(d.h));
                        l.push(r2(d.l));
                        v.push(d.v.round());
                        pcs.push(r2(s.prev_close));
                        lvs.push(s.live_ts);
                    }
                    json!({
                        "type": "tick", "n": m.stocks.len(), "idx": r2(m.index_value()),
                        "idxPrev": r2(m.index_prev_close()), "progress": m.session_progress(),
                        "day": m.day, "date": m.sim_date.to_string(), "regime": m.regime,
                        "tick": m.tick, "pc": pcs, "lv": lvs, "p": p, "h": h, "l": l, "v": v,
                        "news": news, "fills": fills,
                        "equity": r2(acct.equity(&m)), "cash": r2(acct.cash),
                        "speed": sp, "idxs": idxs,
                    })
                    .to_string()
                };
                *a.last.lock().unwrap() = msg.clone();
                let _ = a.tx.send(msg);
            }
        });
    }

    let router = Router::new()
        .route("/", get(index))
        .route("/api/stocks", get(api_stocks))
        .route("/api/stock/:sym", get(api_stock))
        .route("/api/market", get(api_market))
        .route("/api/account", get(api_account))
        .route("/api/order", post(api_order))
        .route("/api/order/:id", delete(api_cancel))
        .route("/api/watchlist/:sym", post(api_watch))
        .route("/api/reset", post(api_reset))
        .route("/api/alert", post(api_alert_add))
        .route("/api/alert/:id", delete(api_alert_del))
        .route("/api/speed", post(api_speed))
        .route("/api/ml/train", post(api_ml_train))
        .route("/api/ml/status", get(api_ml_status))
        .route("/api/ml/predictions", get(api_ml_predictions))
        .route("/api/ml/predict/:sym", get(api_ml_predict_one))
        .route("/api/live", get(api_live_get).post(api_live_set).delete(api_live_del))
        .route("/ws", get(ws_handler))
        .with_state(app);

    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap_or_else(|e| {
        eprintln!("Cannot bind {}: {} (try PORT=8081)", addr, e);
        std::process::exit(1);
    });
    let bound = listener.local_addr().map(|a| a.port()).unwrap_or(port);
    println!("\n  NYSE Terminal running ->  http://{}:{}\n", host, bound);
    if let Some(tx) = ready {
        let _ = tx.send(bound);
    }
    axum::serve(listener, router).await.unwrap();
}
