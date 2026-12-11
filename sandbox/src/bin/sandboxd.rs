//! sandboxd --listen 0.0.0.0:7070 --root /sandboxes --max 512 --warm 8
//! (LOTUS_TOKEN must be set; clients send it first)

#[cfg(not(unix))]
fn main() {
    eprintln!("sandboxd needs Linux");
}

#[cfg(unix)]
fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    use sandbox::daemon::{Config, Daemon};

    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, default: &str| -> String {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned()).unwrap_or_else(|| default.to_string())
    };
    let cfg = Config {
        root: arg("--root", "/tmp/lotus-sandboxes").into(),
        max: arg("--max", "512").parse()?,
        warm: arg("--warm", "8").parse()?,
        token: std::env::var("LOTUS_TOKEN").context("set LOTUS_TOKEN")?,
    };
    let listen = arg("--listen", "127.0.0.1:7070");
    let d = Daemon::new(cfg)?;
    eprintln!("sandboxd listening on {listen}");
    d.serve(std::net::TcpListener::bind(&listen)?)
}