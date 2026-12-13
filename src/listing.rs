//! Optional sync of the complete NYSE listing (every common-stock issue on the NYSE).
//!
//! Source: the public NASDAQ Trader "otherlisted" symbol directory, which lists every
//! non-NASDAQ-listed security. Exchange code `N` = NYSE. The file only has symbols and
//! names, so companies that are not in the curated seed get a *synthetic* starting
//! profile (clearly flagged as simulated in the UI).

use crate::market::{hash_of, SeedRow};
use std::collections::HashSet;

pub const URL_OTHER: &str = "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt";
pub const URL_NASDAQ: &str = "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt";

const KEEP: &[&str] = &[
    "Common Stock",
    "Ordinary Shares",
    "Common Shares",
    "American Depositary Shares",
    "Class A",
    "Class B",
    "Shares of Beneficial Interest",
];
const DROP: &[&str] = &[
    "Warrant", "Preferred", "Notes", "Rights", "Units", "Subordinated", "Senior", "Debenture",
    "% ", "Trust Preferred", "Depositary Shares, each", "Depositary Shares each",
    "Contingent", "Due 20", "Due 21",
];

fn clean_name(n: &str) -> String {
    let mut s = n.to_string();
    for suffix in [
        " - Common Stock",
        " Common Stock",
        " - Ordinary Shares",
        " Ordinary Shares",
        " - American Depositary Shares",
        " American Depositary Shares",
        " Common Shares",
        " - Class A Common Stock",
        " - Class B Common Stock",
    ] {
        if let Some(i) = s.find(suffix) {
            s.truncate(i);
        }
    }
    s.trim().trim_end_matches('-').trim().to_string()
}

fn row(sym: String, name: &str, exch: &str) -> SeedRow {
    let h = hash_of(&sym);
    let u = |shift: u32| ((h >> shift) & 0xFFFF) as f64 / 65535.0;
    let price = (3.0f64.ln() + u(0) * (180.0f64.ln() - 3.0f64.ln())).exp();
    let shares = 40e6 + u(16) * 1.2e9;
    let mcap_bn = (price * shares / 1e9).max(0.15);
    SeedRow {
        symbol: sym,
        name: clean_name(name),
        sector: "Other".into(),
        industry: "Listing only (simulated profile)".into(),
        price: (price * 100.0).round() / 100.0,
        mcap_bn,
        pe: if u(32) < 0.25 { 0.0 } else { 8.0 + u(40) * 30.0 },
        dy: if u(48) < 0.5 { 0.0 } else { u(8) * 4.0 },
        beta: 0.6 + u(24) * 1.3,
        exch: exch.to_string(),
        simulated: true,
    }
}

fn name_ok(name: &str) -> bool {
    KEEP.iter().any(|k| name.contains(k)) && !DROP.iter().any(|d| name.contains(d))
}

/// `otherlisted.txt`: NYSE (N) and NYSE American (A).
pub fn parse_listing(text: &str, known: &HashSet<String>) -> Vec<SeedRow> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 || line.starts_with("File Creation") {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        if f.len() < 7 {
            continue;
        }
        let (sym, name, ex, etf, test) = (f[0].trim(), f[1].trim(), f[2].trim(), f[4].trim(), f[6].trim());
        let label = match ex {
            "N" => "NYSE",
            "A" => "NYSE American",
            _ => continue,
        };
        if etf == "Y" || test == "Y" || sym.contains('$') || !name_ok(name) {
            continue;
        }
        let sym = sym.replace('-', ".");
        if known.contains(&sym) {
            continue;
        }
        out.push(row(sym, name, label));
    }
    out
}

/// `nasdaqlisted.txt`: Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot|ETF|NextShares
pub fn parse_nasdaq(text: &str, known: &HashSet<String>) -> Vec<SeedRow> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 || line.starts_with("File Creation") {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        if f.len() < 7 {
            continue;
        }
        let (sym, name, test, etf) = (f[0].trim(), f[1].trim(), f[3].trim(), f[6].trim());
        if etf == "Y" || test == "Y" || sym.contains('$') || sym.contains('^') || !name_ok(name) {
            continue;
        }
        let sym = sym.replace('-', ".");
        if known.contains(&sym) {
            continue;
        }
        out.push(row(sym, name, "NASDAQ"));
    }
    out
}

pub async fn download(url: &str) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .user_agent("nyse-terminal/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client.get(url).send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    resp.text().await.map_err(|e| e.to_string())
}
