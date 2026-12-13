// Hide the console window in release builds on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpListener;
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            // Keep the account and settings in the per-user app-data folder
            // (e.g. %APPDATA%\dev.mufaro.nyseterminal) instead of the install folder.
            let dir = app.path().app_data_dir()?;
            std::fs::create_dir_all(&dir)?;
            std::env::set_var("NYSE_DATA_DIR", &dir);
            std::env::set_var("HOST", "127.0.0.1");
            // Prefer a fixed port so the browser-side settings (theme) persist between runs;
            // fall back to any free port if it is taken.
            let port = if TcpListener::bind(("127.0.0.1", 47321)).is_ok() { 47321 } else { 0 };
            std::env::set_var("PORT", port.to_string());

            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
                rt.block_on(nyse_terminal::run_server(Some(tx)));
            });
            let bound = rx.recv().map_err(|_| "the market server failed to start")?;
            let url = format!("http://127.0.0.1:{}/", bound).parse().unwrap();

            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("NYSE Terminal")
                .inner_size(1500.0, 950.0)
                .min_inner_size(1000.0, 700.0)
                .center()
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running NYSE Terminal");
}
