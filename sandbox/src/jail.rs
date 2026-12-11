//! Run one command jailed. bubblewrap gives it its own user, pid, network,
//! mount, ipc and uts namespaces. Only the system dirs are visible, read-only;
//! the sandbox dir is mounted at /work and /tmp is private. It runs as the
//! sandbox's own uid with rlimits. When the command ends or times out, every
//! process of that uid is killed, so nothing runs between tool calls.


use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

/// Per-command limits. RLIMIT_NPROC counts per uid, and each sandbox has its own.
#[derive(Debug, Clone)]
pub struct Rlimits {
    pub address_space: u64,
    pub processes: u64,
    pub file_size: u64,
    pub cpu_secs: u64,
}

impl Default for Rlimits {
    fn default() -> Self {
        Rlimits { address_space: 2 << 30, processes: 64, file_size: 100 << 20, cpu_secs: 120 }
    }
}

pub struct Output {
    /// exit code (128 + signal if killed by one); None = killed at the timeout
    pub code: Option<i32>,
    /// stdout and stderr interleaved; head and tail kept if very long
    pub output: String,
    pub secs: f64,
    /// processes still alive after the command ended, killed by the sweep
    pub stragglers: usize,
}

/// bytes of output kept from the start and from the end
const KEEP: usize = 32 * 1024;
const SYSTEM_DIRS: [&str; 6] = ["/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64"];
const ENV: [(&str, &str); 6] = [
    ("PATH", "/usr/local/bin:/usr/bin:/bin"),
    ("HOME", "/work"),
    ("LANG", "C.UTF-8"),
    ("PYTHONDONTWRITEBYTECODE", "1"),
    ("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1"),
    // no terminal: without this every command prints "Cannot read termcap database"
    ("TERM", "dumb"),
];

pub fn exec(dir: &Path, uid: u32, command: &str, timeout: Duration, limits: &Rlimits) -> Result<Output> {
    let start = Instant::now();
    let mut cmd = Command::new("bwrap");
    cmd.args(["--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]);
    for d in SYSTEM_DIRS {
        cmd.args(["--ro-bind-try", d, d]);
    }
    cmd.args(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]);
    cmd.arg("--bind").arg(dir).arg("/work").args(["--chdir", "/work"]);
    for (k, v) in ENV {
        cmd.args(["--setenv", k, v]);
    }
    // stderr joins stdout from the first line on, so the model sees them in order
    cmd.args(["bash", "-c"]).arg(format!("exec 2>&1\n{command}"));
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let limits = limits.clone();
    // SAFETY: drop_privileges only makes async-signal-safe libc calls
    unsafe {
        cmd.pre_exec(move || drop_privileges(uid, &limits));
    }

    let mut child = cmd.spawn().context("cannot start bwrap")?;
    let out = drain(child.stdout.take().unwrap());
    let err = drain(child.stderr.take().unwrap());
    let pid = child.id() as i32;
    let code = loop {
        if let Some(s) = child.try_wait()? {
            break Some(s.code().or_else(|| s.signal().map(|g| 128 + g)).unwrap_or(-1));
        }
        if start.elapsed() > timeout {
            // bwrap leads its own session (setsid), so this hits the whole group
            unsafe { libc::kill(-pid, libc::SIGKILL) };
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    // anything that escaped the group (setsid, double fork) still has our uid
    let stragglers = kill_uid(uid);
    let mut output = out.join().unwrap_or_default();
    output += &err.join().unwrap_or_default(); // bwrap's own errors, if any
    Ok(Output { code, output, secs: start.elapsed().as_secs_f64(), stragglers })
}

/// In the child between fork and exec: new session, rlimits, then the
/// sandbox's uid with no supplementary groups.
fn drop_privileges(uid: u32, l: &Rlimits) -> std::io::Result<()> {
    let fail = || -> std::io::Result<()> { Err(std::io::Error::last_os_error()) };
    unsafe {
        if libc::setsid() < 0 {
            return fail();
        }
        for (resource, v) in [
            (libc::RLIMIT_AS, l.address_space),
            (libc::RLIMIT_NPROC, l.processes),
            (libc::RLIMIT_FSIZE, l.file_size),
            (libc::RLIMIT_CPU, l.cpu_secs),
            (libc::RLIMIT_CORE, 0),
        ] {
            if libc::setrlimit(resource, &libc::rlimit { rlim_cur: v, rlim_max: v }) < 0 {
                return fail();
            }
        }
        if libc::setgroups(0, std::ptr::null()) < 0 || libc::setgid(uid) < 0 || libc::setuid(uid) < 0 {
            return fail();
        }
    }
    Ok(())
}

/// Kill every process owned by `uid`. Sweeps until none are left (a fork can
/// race a sweep). Returns how many it killed.
pub fn kill_uid(uid: u32) -> usize {
    let mut killed = 0;
    for _ in 0..10 {
        let mut found = 0;
        for e in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
            let Ok(pid) = e.file_name().to_string_lossy().parse::<i32>() else { continue };
            let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) else { continue };
            let owner = status.lines().find_map(|l| l.strip_prefix("Uid:")).and_then(|l| l.split_whitespace().next());
            if owner == Some(uid.to_string().as_str()) {
                unsafe { libc::kill(pid, libc::SIGKILL) };
                found += 1;
            }
        }
        killed += found;
        if found == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    killed
}

/// Read a pipe to the end, keeping KEEP bytes from the start and KEEP from
/// the end, so `yes` for a minute can't fill the daemon's memory.
fn drain(mut r: impl Read + Send + 'static) -> JoinHandle<String> {
    std::thread::spawn(move || {
        let (mut head, mut tail) = (Vec::new(), std::collections::VecDeque::new());
        let mut dropped = 0u64;
        let mut buf = [0u8; 8192];
        while let Ok(n) = r.read(&mut buf) {
            if n == 0 {
                break;
            }
            for &b in &buf[..n] {
                if head.len() < KEEP {
                    head.push(b);
                } else {
                    tail.push_back(b);
                    if tail.len() > KEEP {
                        tail.pop_front();
                        dropped += 1;
                    }
                }
            }
        }
        let mut s = String::from_utf8_lossy(&head).into_owned();
        if dropped > 0 {
            s += &format!("\n... [{dropped} bytes dropped] ...\n");
        }
        s + &String::from_utf8_lossy(tail.make_contiguous())
    })
}