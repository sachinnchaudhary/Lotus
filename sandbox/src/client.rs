//! The orchestrator's side. RemoteSandbox implements env's Sandbox trait over
//! a connection to a sandboxd. Cluster spreads sandboxes over nodes, listed in
//! order of preference: tier 1 (the GPU node's spare CPUs) first, then tier-2
//! CPU containers. Tier 2 only gets sandboxes once tier 1 is full.

use std::collections::HashSet;
use std::net::TcpStream;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use env::episode::{Env, Limits};
use env::tools::Sandbox;

use crate::proto::{pack, recv, send, Files, NodeStats, Request, Response};

pub struct Node {
    pub addr: String,
    pub capacity: usize,
    live: AtomicUsize,
    /// templates this node already has
    templates: Mutex<HashSet<String>>,
}

pub struct Cluster {
    nodes: Vec<Arc<Node>>,
    token: String,
}

impl Cluster {
    /// `nodes`: (address, capacity), tier 1 first
    pub fn new(nodes: &[(&str, usize)], token: &str) -> Cluster {
        let nodes = nodes
            .iter()
            .map(|(addr, capacity)| {
                Arc::new(Node { addr: addr.to_string(), capacity: *capacity, live: AtomicUsize::new(0), templates: Mutex::default() })
            })
            .collect();
        Cluster { nodes, token: token.to_string() }
    }

    /// A sandbox with `env`'s task in it.
    pub fn create(&self, env: &dyn Env, limits: &Limits) -> Result<RemoteSandbox> {
        self.make(env, &env.overlay(limits)?)
    }

    /// A sandbox with only `env`'s template in it, for grading.
    pub fn fresh(&self, env: &dyn Env) -> Result<RemoteSandbox> {
        self.make(env, &vec![])
    }

    pub fn stats(&self) -> Result<Vec<(String, NodeStats)>> {
        self.nodes
            .iter()
            .map(|n| {
                let (r, _) = Conn::open(&n.addr, &self.token)?.call(&Request::Stats, &[])?;
                Ok((n.addr.clone(), r.stats.unwrap_or_default()))
            })
            .collect()
    }

    fn reserve(&self) -> Result<Arc<Node>> {
        for node in &self.nodes {
            if node.live.fetch_add(1, SeqCst) < node.capacity {
                return Ok(node.clone());
            }
            node.live.fetch_sub(1, SeqCst);
        }
        bail!("every sandbox node is full")
    }

    fn make(&self, env: &dyn Env, overlay: &Files) -> Result<RemoteSandbox> {
        let node = self.reserve()?;
        let made = (|| -> Result<(Conn, u64)> {
            let mut conn = Conn::open(&node.addr, &self.token)?;
            let key = env.template_key();
            if !node.templates.lock().unwrap().contains(&key) {
                conn.call(&Request::Template { key: key.clone() }, &pack(&env.template_files()?))?;
                node.templates.lock().unwrap().insert(key.clone());
            }
            let (resp, _) = conn.call(&Request::Create { key }, &pack(overlay))?;
            Ok((conn, *resp.ids.first().context("create returned no sandbox")?))
        })();
        match made {
            Ok((conn, id)) => Ok(RemoteSandbox { node, conn: Mutex::new(conn), id, token: self.token.clone() }),
            Err(e) => {
                node.live.fetch_sub(1, SeqCst);
                Err(e)
            }
        }
    }
}

struct Conn(TcpStream);

impl Conn {
    fn open(addr: &str, token: &str) -> Result<Conn> {
        let s = TcpStream::connect(addr).with_context(|| format!("connect to sandboxd at {addr}"))?;
        s.set_nodelay(true)?;
        let mut c = Conn(s);
        c.call(&Request::Hello { token: token.to_string() }, &[])?;
        Ok(c)
    }

    fn call(&mut self, req: &Request, body: &[u8]) -> Result<(Response, Vec<u8>)> {
        send(&mut self.0, req, body)?;
        let (resp, out): (Response, Vec<u8>) = recv(&mut self.0)?;
        if let Some(e) = resp.error {
            bail!("{e}");
        }
        Ok((resp, out))
    }
}

pub struct RemoteSandbox {
    node: Arc<Node>,
    conn: Mutex<Conn>,
    id: u64,
    token: String,
}

impl RemoteSandbox {
    pub fn node(&self) -> &str {
        &self.node.addr
    }

    /// `n` copies on the same node (copying stays local), each with its own
    /// connection.
    pub fn fork(&self, n: usize) -> Result<Vec<RemoteSandbox>> {
        if self.node.live.fetch_add(n, SeqCst) + n > self.node.capacity {
            self.node.live.fetch_sub(n, SeqCst);
            bail!("node {} has no room for {n} forks", self.node.addr);
        }
        let ids = match self.conn.lock().unwrap().call(&Request::Fork { id: self.id, n }, &[]) {
            Ok((r, _)) => r.ids,
            Err(e) => {
                self.node.live.fetch_sub(n, SeqCst);
                return Err(e);
            }
        };
        ids.into_iter()
            .map(|id| {
                let conn = Conn::open(&self.node.addr, &self.token)?;
                Ok(RemoteSandbox { node: self.node.clone(), conn: Mutex::new(conn), id, token: self.token.clone() })
            })
            .collect()
    }
}

impl Sandbox for RemoteSandbox {
    fn exec(&mut self, command: &str, timeout: Duration) -> Result<(Option<i32>, String)> {
        let req = Request::Exec { id: self.id, command: command.to_string(), timeout_ms: timeout.as_millis() as u64 };
        let (r, _) = self.conn.get_mut().unwrap().call(&req, &[])?;
        Ok((r.code, r.output))
    }

    fn read(&self, path: &str) -> Result<String> {
        let (_, body) = self.conn.lock().unwrap().call(&Request::Read { id: self.id, path: path.to_string() }, &[])?;
        Ok(String::from_utf8_lossy(&body).into_owned())
    }

    fn write(&mut self, path: &str, content: &[u8]) -> Result<()> {
        self.conn.get_mut().unwrap().call(&Request::Write { id: self.id, path: path.to_string() }, content)?;
        Ok(())
    }
}

impl Drop for RemoteSandbox {
    fn drop(&mut self) {
        if let Ok(c) = self.conn.get_mut() {
            let _ = c.call(&Request::Destroy { id: self.id }, &[]);
        }
        self.node.live.fetch_sub(1, SeqCst);
    }
}