#[tokio::main]
async fn main() {
    nyse_terminal::run_server(None).await;
}
