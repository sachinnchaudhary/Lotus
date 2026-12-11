//! sandboxd: serves one node's Pool over TCP. Templates are held in memory,
//! and a warm pool keeps a few clean copies of each one ready, so Create only
//! writes the task's overlay. There is one thread per connection, and the
//! orchestrator opens one connection per sandbox, so commands in different
//! sandboxes run in parallel. Sandboxes live as long as the daemon, which
//! lives as long as the RL job.

use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use env::tools::Sandbox;

use crate::jail::Rlimits;
use crate::pool::{BwrapSandbox, Pool, FIRST_UID};
use crate::proto::{recv, send, unpack, Files, NodeStats, Request, Response};

/// uids kept free for Create when the warm pool would take them
const RESERVE: usize = 16;

/// Commands that may run at once, per core. More wait in a FIFO queue: with
/// everything running at once, the 400-sandbox test on 32 cores gave
/// p50 29 s but p99 162 s, because some commands starved.
const EXECS_PER_CORE: f64 = 1.5;

/// A FIFO counting semaphore: commands start in the order they arrived.
struct Gate {
    /// (next ticket to hand out, ticket allowed in next, commands running)
    state: Mutex<(u64, u64, usize)>,
    cv: Condvar,
    limit: usize,
}

impl Gate {
    fn new(limit: usize) -> Gate {
        Gate { state: Mutex::new((0, 0, 0)), cv: Condvar::new(), limit }
    }

    fn enter(&self) -> GatePass<'_> {
        let mut s = self.state.lock().unwrap();
        let ticket = s.0;
        s.0 += 1;
        while ticket != s.1 || s.2 >= self.limit {
            s = self.cv.wait(s).unwrap();
        }
        s.1 += 1;
        s.2 += 1;
        self.cv.notify_all();
        GatePass(self)
    }
}

struct GatePass<'a>(&'a Gate);

impl Drop for GatePass<'_> {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().2 -= 1;
        self.0.cv.notify_all();
    }
}

pub struct Config {
    pub root: PathBuf,
    /// sandboxes at once, warm ones included
    pub max: u32,
    /// warm copies kept per template
    pub warm: usize,
    pub token: String,
}

pub struct Daemon {
    cfg: Config,
    pool: Arc<Pool>,
    templates: Mutex<HashMap<String, Arc<Files>>>,
    warm: Mutex<HashMap<String, Vec<BwrapSandbox>>>,
    live: Mutex<HashMap<u64, Arc<Mutex<BwrapSandbox>>>>,
    next_id: AtomicU64,
    stats: Mutex<NodeStats>,
    gate: Gate,
}

impl Daemon {
    pub fn new(cfg: Config) -> Result<Arc<Daemon>> {
        let pool = Pool::new(&cfg.root, FIRST_UID, cfg.max, Rlimits::default())?;
        let d = Arc::new(Daemon {
            cfg,
            pool,
            templates: Mutex::default(),
            warm: Mutex::default(),
            live: Mutex::default(),
            next_id: AtomicU64::new(1),
            stats: Mutex::default(),
            gate: Gate::new(
                (std::thread::available_parallelism().map_or(8, |n| n.get()) as f64 * EXECS_PER_CORE) as usize,
            ),
        });
        let w = d.clone();
        std::thread::spawn(move || loop {
            w.refill();
            std::thread::sleep(Duration::from_millis(20));
        });
        Ok(d)
    }

    pub fn serve(self: &Arc<Self>, listener: TcpListener) -> Result<()> {
        for conn in listener.incoming() {
            let Ok(conn) = conn else { continue };
            let d = self.clone();
            std::thread::spawn(move || {
                if let Err(e) = d.connection(conn) {
                    eprintln!("sandboxd: connection ended: {e:#}");
                }
            });
        }
        Ok(())
    }

    fn connection(&self, mut conn: TcpStream) -> Result<()> {
        conn.set_nodelay(true)?;
        let (hello, _): (Request, _) = recv(&mut conn)?;
        if !matches!(&hello, Request::Hello { token } if *token == self.cfg.token) {
            send(&mut conn, &Response { error: Some("bad token".into()), ..Default::default() }, &[])?;
            bail!("bad token");
        }
        send(&mut conn, &Response::default(), &[])?;
        loop {
            let Ok((req, body)) = recv::<Request>(&mut conn) else { return Ok(()) }; // closed
            let (resp, out) = self
                .handle(req, body)
                .unwrap_or_else(|e| (Response { error: Some(format!("{e:#}")), ..Default::default() }, Vec::new()));
            send(&mut conn, &resp, &out)?;
        }
    }

    fn handle(&self, req: Request, body: Vec<u8>) -> Result<(Response, Vec<u8>)> {
        let ok = Response::default();
        match req {
            Request::Hello { .. } => Ok((ok, vec![])),
            Request::Template { key } => {
                self.templates.lock().unwrap().insert(key, Arc::new(unpack(&body)?));
                Ok((ok, vec![]))
            }
            Request::Create { key } => {
                let mut sb = self.new_sandbox(&key)?;
                for (f, data) in unpack(&body)? {
                    sb.write(&f, &data)?;
                }
                self.stats.lock().unwrap().created += 1;
                Ok((Response { ids: vec![self.add(sb)], ..ok }, vec![]))
            }
            Request::Fork { id, n } => {
                let src = self.get(id)?;
                let forks = self.pool.fork(&src.lock().unwrap(), n)?;
                self.stats.lock().unwrap().created += n as u64;
                Ok((Response { ids: forks.into_iter().map(|sb| self.add(sb)).collect(), ..ok }, vec![]))
            }
            Request::Exec { id, command, timeout_ms } => {
                let sb = self.get(id)?;
                let mut sb = sb.lock().unwrap();
                let stragglers = sb.stats.stragglers;
                let queued = Instant::now();
                let pass = self.gate.enter();
                // the timeout counts from the start of the run, not from joining the queue
                let t = Instant::now();
                let queued_secs = (t - queued).as_secs_f64();
                let (code, output) = sb.exec(&command, Duration::from_millis(timeout_ms))?;
                drop(pass);
                let secs = t.elapsed().as_secs_f64();
                let mut st = self.stats.lock().unwrap();
                st.execs += 1;
                st.exec_secs += secs;
                st.queued_secs += queued_secs;
                st.timeouts += code.is_none() as u64;
                st.stragglers += (sb.stats.stragglers - stragglers) as u64;
                Ok((Response { code, output, secs, ..ok }, vec![]))
            }
            Request::Read { id, path } => {
                let content = self.get(id)?.lock().unwrap().read(&path)?;
                Ok((ok, content.into_bytes()))
            }
            Request::Write { id, path } => {
                self.get(id)?.lock().unwrap().write(&path, &body)?;
                Ok((ok, vec![]))
            }
            Request::Destroy { id } => {
                let sb = self.live.lock().unwrap().remove(&id);
                drop(sb); // kills its processes and deletes its files, outside the lock
                Ok((ok, vec![]))
            }
            Request::Stats => {
                let mut st = self.stats.lock().unwrap().clone();
                st.capacity = self.cfg.max as usize;
                st.live = self.live.lock().unwrap().len();
                st.warm = self.warm.lock().unwrap().values().map(Vec::len).sum();
                Ok((Response { stats: Some(st), ..ok }, vec![]))
            }
        }
    }

    fn template(&self, key: &str) -> Result<Arc<Files>> {
        self.templates.lock().unwrap().get(key).cloned().with_context(|| format!("unknown template {key:?}; send it first"))
    }

    /// A clean copy of the template: a warm one if there is one. When every
    /// uid is in use, a warm copy of another template is given up.
    fn new_sandbox(&self, key: &str) -> Result<BwrapSandbox> {
        let warm = self.warm.lock().unwrap().get_mut(key).and_then(Vec::pop);
        if let Some(sb) = warm {
            self.stats.lock().unwrap().warm_hits += 1;
            return Ok(sb);
        }
        let t = self.template(key)?;
        match self.pool.create(&t, &vec![]) {
            Ok(sb) => Ok(sb),
            Err(_) if self.drop_one_warm() => self.pool.create(&t, &vec![]),
            Err(e) => Err(e),
        }
    }

    fn drop_one_warm(&self) -> bool {
        let sb = self.warm.lock().unwrap().values_mut().find_map(Vec::pop);
        sb.is_some() // dropped here, freeing its uid
    }

    fn add(&self, sb: BwrapSandbox) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.live.lock().unwrap().insert(id, Arc::new(Mutex::new(sb)));
        id
    }

    fn get(&self, id: u64) -> Result<Arc<Mutex<BwrapSandbox>>> {
        self.live.lock().unwrap().get(&id).cloned().with_context(|| format!("no sandbox {id}"))
    }

    /// Top up each template's warm copies, leaving RESERVE uids for Create.
    fn refill(&self) {
        let templates: Vec<(String, Arc<Files>)> =
            self.templates.lock().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        for (key, t) in templates {
            loop {
                let have = self.warm.lock().unwrap().get(&key).map_or(0, Vec::len);
                let used = self.live.lock().unwrap().len() + self.warm.lock().unwrap().values().map(Vec::len).sum::<usize>();
                if have >= self.cfg.warm || used + 1 + RESERVE > self.cfg.max as usize {
                    break;
                }
                match self.pool.create(&t, &vec![]) {
                    Ok(sb) => self.warm.lock().unwrap().entry(key.clone()).or_default().push(sb),
                    Err(_) => break,
                }
            }
        }
    }
}