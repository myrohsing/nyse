//! Paper-trading engine: market / limit / stop orders, long & short positions, P&L.

use crate::market::Market;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Buy,
    Sell,
    Short,
    Cover,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum OType {
    Market,
    Limit,
    Stop,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Position {
    pub symbol: String,
    pub shares: i64, // negative = short
    pub avg_cost: f64,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Order {
    pub id: u64,
    pub symbol: String,
    pub side: Side,
    #[serde(rename = "type")]
    pub otype: OType,
    pub qty: i64,
    pub limit: Option<f64>,
    pub stop: Option<f64>,
    pub status: String, // open | filled | cancelled | rejected
    pub created: i64,
    pub fill_price: Option<f64>,
    pub note: String,
    #[serde(default)]
    pub group: Option<u64>,
    #[serde(default)]
    pub tp: Option<f64>,
    #[serde(default)]
    pub sl: Option<f64>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Fill {
    pub id: u64,
    pub order_id: u64,
    pub ts: i64,
    pub symbol: String,
    pub side: Side,
    pub qty: i64,
    pub price: f64,
    pub realized: f64,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Alert {
    pub id: u64,
    pub symbol: String,
    pub above: bool,
    pub price: f64,
    pub created: i64,
}

#[derive(Deserialize)]
pub struct OrderReq {
    pub symbol: String,
    pub side: Side,
    #[serde(rename = "type")]
    pub otype: OType,
    pub qty: i64,
    pub limit: Option<f64>,
    pub stop: Option<f64>,
    #[serde(default)]
    pub take_profit: Option<f64>,
    #[serde(default)]
    pub stop_loss: Option<f64>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Account {
    pub cash: f64,
    pub start_cash: f64,
    pub positions: Vec<Position>,
    pub orders: Vec<Order>,
    pub fills: Vec<Fill>,
    pub watchlist: Vec<String>,
    pub realized: f64,
    pub next_id: u64,
    pub equity_curve: Vec<(i64, f64)>,
    #[serde(default)]
    pub alerts: Vec<Alert>,
}

impl Account {
    pub fn new(cash: f64) -> Self {
        Account {
            cash,
            start_cash: cash,
            positions: vec![],
            orders: vec![],
            fills: vec![],
            watchlist: ["JPM", "XOM", "LLY", "V", "DIS", "ORCL"].iter().map(|s| s.to_string()).collect(),
            realized: 0.0,
            next_id: 1,
            equity_curve: vec![],
            alerts: vec![],
        }
    }

    fn price(m: &Market, sym: &str) -> Option<f64> {
        m.index.get(sym).map(|i| m.stocks[*i].price)
    }

    pub fn short_exposure(&self, m: &Market) -> f64 {
        self.positions
            .iter()
            .filter(|p| p.shares < 0)
            .map(|p| (-p.shares) as f64 * Self::price(m, &p.symbol).unwrap_or(p.avg_cost))
            .sum()
    }

    pub fn equity(&self, m: &Market) -> f64 {
        self.cash
            + self
                .positions
                .iter()
                .map(|p| p.shares as f64 * Self::price(m, &p.symbol).unwrap_or(p.avg_cost))
                .sum::<f64>()
    }

    pub fn buying_power(&self, m: &Market) -> f64 {
        (self.cash - self.short_exposure(m)).max(0.0)
    }

    fn pos_idx(&self, sym: &str) -> Option<usize> {
        self.positions.iter().position(|p| p.symbol == sym)
    }

    fn fill_price(m: &Market, o: &Order) -> Option<f64> {
        let i = *m.index.get(&o.symbol)?;
        let (bid, ask, last) = m.quote(i);
        let buyish = matches!(o.side, Side::Buy | Side::Cover);
        match o.otype {
            OType::Market => Some(if buyish { ask } else { bid }),
            OType::Limit => {
                let l = o.limit?;
                if buyish {
                    (ask <= l).then(|| ask)
                } else {
                    (bid >= l).then(|| bid)
                }
            }
            OType::Stop => {
                let s = o.stop?;
                if buyish {
                    (last >= s).then(|| ask)
                } else {
                    (last <= s).then(|| bid)
                }
            }
        }
    }

    fn execute(&mut self, m: &Market, o: &Order, px: f64) -> Result<Fill, String> {
        let qty = o.qty;
        let q = qty as f64;
        let sym = &o.symbol;
        let idx = self.pos_idx(sym);
        let held = idx.map(|i| self.positions[i].shares).unwrap_or(0);
        let mut realized = 0.0;
        match o.side {
            Side::Buy => {
                if held < 0 {
                    return Err("You hold a short position; use Cover".into());
                }
                let cost = q * px;
                if cost > self.buying_power(m) + 1e-6 {
                    return Err(format!("Insufficient buying power (${:.2} needed)", cost));
                }
                self.cash -= cost;
                match idx {
                    Some(i) => {
                        let p = &mut self.positions[i];
                        p.avg_cost = (p.avg_cost * p.shares as f64 + cost) / (p.shares + qty) as f64;
                        p.shares += qty;
                    }
                    None => self.positions.push(Position { symbol: sym.clone(), shares: qty, avg_cost: px }),
                }
            }
            Side::Sell => {
                if held < qty {
                    return Err(format!("You only hold {} shares", held.max(0)));
                }
                let i = idx.unwrap();
                realized = (px - self.positions[i].avg_cost) * q;
                self.cash += q * px;
                self.positions[i].shares -= qty;
                if self.positions[i].shares == 0 {
                    self.positions.remove(i);
                }
            }
            Side::Short => {
                if held > 0 {
                    return Err("You hold a long position; use Sell".into());
                }
                let eq = self.equity(m);
                if self.short_exposure(m) + q * px > eq + 1e-6 {
                    return Err("Short rejected: exposure would exceed account equity".into());
                }
                self.cash += q * px;
                match idx {
                    Some(i) => {
                        let p = &mut self.positions[i];
                        let old = (-p.shares) as f64;
                        p.avg_cost = (p.avg_cost * old + px * q) / (old + q);
                        p.shares -= qty;
                    }
                    None => self.positions.push(Position { symbol: sym.clone(), shares: -qty, avg_cost: px }),
                }
            }
            Side::Cover => {
                if -held < qty {
                    return Err(format!("You are only short {} shares", (-held).max(0)));
                }
                let cost = q * px;
                if cost > self.cash + 1e-6 {
                    return Err("Insufficient cash to cover".into());
                }
                let i = idx.unwrap();
                realized = (self.positions[i].avg_cost - px) * q;
                self.cash -= cost;
                self.positions[i].shares += qty;
                if self.positions[i].shares == 0 {
                    self.positions.remove(i);
                }
            }
        }
        self.realized += realized;
        let f = Fill {
            id: self.next_id,
            order_id: o.id,
            ts: chrono::Utc::now().timestamp(),
            symbol: sym.clone(),
            side: o.side,
            qty,
            price: px,
            realized,
        };
        self.next_id += 1;
        self.fills.push(f.clone());
        if self.fills.len() > 500 {
            self.fills.remove(0);
        }
        Ok(f)
    }

    pub fn place_order(&mut self, m: &Market, r: OrderReq) -> Result<Order, String> {
        let sym = r.symbol.trim().to_uppercase();
        if !m.index.contains_key(&sym) {
            return Err(format!("Unknown symbol {}", sym));
        }
        if r.qty <= 0 || r.qty > 5_000_000 {
            return Err("Quantity must be between 1 and 5,000,000".into());
        }
        match r.otype {
            OType::Limit if r.limit.map_or(true, |l| !(l > 0.0)) => return Err("Limit price required".into()),
            OType::Stop if r.stop.map_or(true, |l| !(l > 0.0)) => return Err("Stop price required".into()),
            _ => {}
        }
        if r.take_profit.is_some() || r.stop_loss.is_some() {
            if !matches!(r.side, Side::Buy | Side::Short) {
                return Err("Take-profit / stop-loss only apply to Buy and Short orders".into());
            }
            let i = m.index[&sym];
            let refp = match r.otype {
                OType::Limit => r.limit.unwrap_or(m.stocks[i].price),
                OType::Stop => r.stop.unwrap_or(m.stocks[i].price),
                OType::Market => m.stocks[i].price,
            };
            let long = r.side == Side::Buy;
            if let Some(tp) = r.take_profit {
                if !(tp > 0.0) || (long && tp <= refp) || (!long && tp >= refp) {
                    return Err(format!("Take-profit must be {} the entry price", if long { "above" } else { "below" }));
                }
            }
            if let Some(sl) = r.stop_loss {
                if !(sl > 0.0) || (long && sl >= refp) || (!long && sl <= refp) {
                    return Err(format!("Stop-loss must be {} the entry price", if long { "below" } else { "above" }));
                }
            }
        }
        let mut o = Order {
            id: self.next_id,
            symbol: sym,
            side: r.side,
            otype: r.otype,
            qty: r.qty,
            limit: r.limit,
            stop: r.stop,
            status: "open".into(),
            created: chrono::Utc::now().timestamp(),
            fill_price: None,
            note: String::new(),
            group: None,
            tp: r.take_profit,
            sl: r.stop_loss,
        };
        self.next_id += 1;
        if let Some(px) = Self::fill_price(m, &o) {
            match self.execute(m, &o, px) {
                Ok(_) => {
                    o.status = "filled".into();
                    o.fill_price = Some(px);
                }
                Err(e) => return Err(e),
            }
        }
        self.orders.push(o.clone());
        if o.status == "filled" {
            self.attach_exits(&o);
        }
        self.trim_orders();
        Ok(o)
    }

    fn attach_exits(&mut self, o: &Order) {
        if o.tp.is_none() && o.sl.is_none() {
            return;
        }
        let exit = if o.side == Side::Buy { Side::Sell } else { Side::Cover };
        for (t, px) in [(OType::Limit, o.tp), (OType::Stop, o.sl)] {
            if let Some(p) = px {
                let id = self.next_id;
                self.next_id += 1;
                self.orders.push(Order {
                    id,
                    symbol: o.symbol.clone(),
                    side: exit,
                    otype: t,
                    qty: o.qty,
                    limit: if t == OType::Limit { Some(p) } else { None },
                    stop: if t == OType::Stop { Some(p) } else { None },
                    status: "open".into(),
                    created: chrono::Utc::now().timestamp(),
                    fill_price: None,
                    note: "bracket".into(),
                    group: Some(o.id),
                    tp: None,
                    sl: None,
                });
            }
        }
    }

    fn cancel_group(&mut self, g: u64, except: u64, why: &str) {
        for other in self.orders.iter_mut() {
            if other.group == Some(g) && other.id != except && other.status == "open" {
                other.status = "cancelled".into();
                other.note = why.into();
            }
        }
    }

    pub fn add_alert(&mut self, m: &Market, sym: &str, price: f64) -> Result<Alert, String> {
        let sym = sym.trim().to_uppercase();
        let i = *m.index.get(&sym).ok_or_else(|| "Unknown symbol".to_string())?;
        let cur = m.stocks[i].price;
        if !(price > 0.0) {
            return Err("Enter a valid alert price".into());
        }
        if (price / cur - 1.0).abs() < 1e-4 {
            return Err("Alert price equals the current price".into());
        }
        if self.alerts.len() >= 100 {
            return Err("Alert limit reached (100)".into());
        }
        let a = Alert { id: self.next_id, symbol: sym, above: price > cur, price, created: chrono::Utc::now().timestamp() };
        self.next_id += 1;
        self.alerts.push(a.clone());
        Ok(a)
    }

    pub fn remove_alert(&mut self, id: u64) -> bool {
        let n = self.alerts.len();
        self.alerts.retain(|a| a.id != id);
        self.alerts.len() != n
    }

    fn trim_orders(&mut self) {
        let closed = self.orders.iter().filter(|o| o.status != "open").count();
        if closed > 200 {
            let mut drop = closed - 200;
            self.orders.retain(|o| {
                if o.status != "open" && drop > 0 {
                    drop -= 1;
                    false
                } else {
                    true
                }
            });
        }
    }

    pub fn cancel(&mut self, id: u64) -> bool {
        for o in self.orders.iter_mut() {
            if o.id == id && o.status == "open" {
                o.status = "cancelled".into();
                return true;
            }
        }
        false
    }

    pub fn toggle_watch(&mut self, sym: &str) -> bool {
        if let Some(i) = self.watchlist.iter().position(|s| s == sym) {
            self.watchlist.remove(i);
            false
        } else {
            self.watchlist.push(sym.to_string());
            true
        }
    }

    /// Evaluate resting orders against the latest prices. Returns notifications for the UI.
    pub fn process(&mut self, m: &Market) -> Vec<Value> {
        let mut notes = Vec::new();
        let open: Vec<usize> = self
            .orders
            .iter()
            .enumerate()
            .filter(|(_, o)| o.status == "open")
            .map(|(i, _)| i)
            .collect();
        for i in open {
            if self.orders[i].status != "open" {
                continue;
            }
            let o = self.orders[i].clone();
            if let Some(px) = Self::fill_price(m, &o) {
                match self.execute(m, &o, px) {
                    Ok(f) => {
                        self.orders[i].status = "filled".into();
                        self.orders[i].fill_price = Some(px);
                        notes.push(json!({"ok": true, "symbol": f.symbol, "side": f.side, "qty": f.qty, "price": f.price, "type": o.otype}));
                        if let Some(g) = o.group {
                            self.cancel_group(g, o.id, "OCO");
                        }
                        self.attach_exits(&o);
                    }
                    Err(e) => {
                        self.orders[i].status = "rejected".into();
                        self.orders[i].note = e.clone();
                        notes.push(json!({"ok": false, "symbol": o.symbol, "msg": e}));
                        if let Some(g) = o.group {
                            self.cancel_group(g, o.id, "OCO");
                        }
                    }
                }
            }
        }
        let mut hit = Vec::new();
        self.alerts.retain(|a| {
            let Some(&i) = m.index.get(&a.symbol) else { return true };
            let p = m.stocks[i].price;
            let trig = if a.above { p >= a.price } else { p <= a.price };
            if trig {
                hit.push(json!({"alert": true, "symbol": a.symbol, "price": a.price, "above": a.above, "last": p}));
            }
            !trig
        });
        notes.extend(hit);
        notes
    }

    pub fn record_equity(&mut self, m: &Market) {
        let e = self.equity(m);
        self.equity_curve.push((chrono::Utc::now().timestamp(), e));
        if self.equity_curve.len() > 4000 {
            let keep: Vec<_> = self.equity_curve.iter().step_by(2).cloned().collect();
            self.equity_curve = keep;
        }
    }

    pub fn snapshot(&self, m: &Market) -> Value {
        let mut pos = Vec::new();
        let mut longs = 0.0;
        let mut day_pnl = 0.0;
        for p in &self.positions {
            let Some(&i) = m.index.get(&p.symbol) else { continue };
            let s = &m.stocks[i];
            let value = p.shares as f64 * s.price;
            let pnl = (s.price - p.avg_cost) * p.shares as f64;
            let basis = p.avg_cost * (p.shares.abs() as f64);
            let dp = (s.price - s.prev_close) * p.shares as f64;
            day_pnl += dp;
            if p.shares > 0 {
                longs += value;
            }
            pos.push(json!({
                "symbol": p.symbol, "name": s.name, "sector": s.sector, "shares": p.shares,
                "avg_cost": p.avg_cost, "price": s.price, "value": value, "pnl": pnl,
                "pnl_pct": if basis > 0.0 { pnl / basis * 100.0 } else { 0.0 },
                "day_pnl": dp
            }));
        }
        let eq = self.equity(m);
        json!({
            "cash": self.cash, "equity": eq, "start_cash": self.start_cash,
            "return_pct": (eq / self.start_cash - 1.0) * 100.0,
            "buying_power": self.buying_power(m),
            "long_value": longs, "short_exposure": self.short_exposure(m),
            "realized": self.realized, "day_pnl": day_pnl,
            "positions": pos,
            "orders": self.orders.iter().rev().take(60).collect::<Vec<_>>(),
            "fills": self.fills.iter().rev().take(100).collect::<Vec<_>>(),
            "watchlist": self.watchlist,
            "alerts": self.alerts,
            "curve": self.equity_curve,
        })
    }
}
