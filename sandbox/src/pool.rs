//! The sandboxes on one node. Templates (a task kind's clean files) are held
//! in memory, built once per key. A sandbox is a directory with its template
//! and its task's overlay written into it. A fork is a copy of a sandbox
//! (G=8 per task). Copying stands in for overlay snapshots, which gVisor
//! blocks; it takes 7-58 ms per repo.
//!
//! The daemon only reads and writes a sandbox's files between commands, when
//! none of its processes are alive (jail::exec kills them all). So a symlink
//! check can't race the model.

use std::collections::HashMap;
use std::os::unix::fs::{chown, lchown, symlink, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use env::tools::Sandbox;

use crate::jail::{self, Rlimits};

pub type Files = Vec<(String, Vec<u8>)>;

/// Sandbox uids start here, well clear of system users.
pub const FIRST_UID: u32 = 100_000;

pub struct Pool {
    root: PathBuf,
    rlimits: Rlimits,
    templates: Mutex<HashMap<String, Arc<Files>>>,
    free_uids: Mutex<Vec<u32>>,
}

impl Pool {
    /// Up to `max` sandboxes at once, in directories under `root`, using
    /// uids first_uid..first_uid+max.
    pub fn new(root: &Path, first_uid: u32, max: u32, rlimits: Rlimits) -> Result<Arc<Pool>> {
        std::fs::create_dir_all(root)?;
        // sandboxes can't list each other's directories
        std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o711))?;
        let free_uids = (first_uid..first_uid + max).rev().collect();
        Ok(Arc::new(Pool { root: root.to_path_buf(), rlimits, templates: Mutex::default(), free_uids: Mutex::new(free_uids) }))
    }

    /// The template for `key`, built by `build` the first time.
    pub fn template(&self, key: &str, build: impl FnOnce() -> Result<Files>) -> Result<Arc<Files>> {
        if let Some(t) = self.templates.lock().unwrap().get(key) {
            return Ok(t.clone());
        }
        let t = Arc::new(build()?);
        Ok(self.templates.lock().unwrap().entry(key.to_string()).or_insert(t).clone())
    }

    pub fn create(self: &Arc<Self>, template: &Files, overlay: &Files) -> Result<BwrapSandbox> {
        let mut sb = self.empty()?;
        for (f, data) in template.iter().chain(overlay) {
            sb.write(f, data)?;
        }
        Ok(sb)
    }

    /// `n` copies of `from`, each with its own uid.
    pub fn fork(self: &Arc<Self>, from: &BwrapSandbox, n: usize) -> Result<Vec<BwrapSandbox>> {
        (0..n)
            .map(|_| {
                let sb = self.empty()?;
                copy_tree(&from.dir, &sb.dir, sb.uid)?;
                Ok(sb)
            })
            .collect()
    }

    fn empty(self: &Arc<Self>) -> Result<BwrapSandbox> {
        let uid = self.free_uids.lock().unwrap().pop().context("sandbox pool is full")?;
        // made before the directory, so an error below still frees the uid (Drop)
        let sb = BwrapSandbox { pool: self.clone(), dir: self.root.join(uid.to_string()), uid, stats: Stats::default() };
        let _ = std::fs::remove_dir_all(&sb.dir);
        std::fs::create_dir(&sb.dir)?;
        chown(&sb.dir, Some(uid), Some(uid))?;
        Ok(sb)
    }
}

/// Copy a directory tree, giving everything to `uid`. Symlinks are copied as
/// symlinks (never followed); sockets and fifos are skipped.
fn copy_tree(from: &Path, to: &Path, uid: u32) -> Result<()> {
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let (src, dst) = (e.path(), to.join(e.file_name()));
        let t = e.file_type()?;
        if t.is_symlink() {
            symlink(std::fs::read_link(&src)?, &dst)?;
            lchown(&dst, Some(uid), Some(uid))?;
        } else if t.is_dir() {
            std::fs::create_dir(&dst)?;
            chown(&dst, Some(uid), Some(uid))?;
            copy_tree(&src, &dst, uid)?;
        } else if t.is_file() {
            std::fs::copy(&src, &dst)?;
            chown(&dst, Some(uid), Some(uid))?;
        }
    }
    Ok(())
}

/// What a sandbox cost, for the benchmarks.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub execs: usize,
    pub exec_secs: f64,
    pub timeouts: usize,
    pub stragglers: usize,
}

pub struct BwrapSandbox {
    pool: Arc<Pool>,
    dir: PathBuf,
    uid: u32,
    pub stats: Stats,
}

impl BwrapSandbox {
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn uid(&self) -> u32 {
        self.uid
    }

    /// `path` inside the sandbox. Refuses absolute paths, `..` and anything
    /// through a symlink: the daemon runs as root, and the model could point a
    /// link at host files.
    fn path(&self, path: &str) -> Result<PathBuf> {
        let mut p = self.dir.clone();
        for c in Path::new(path).components() {
            match c {
                Component::Normal(c) => p.push(c),
                Component::CurDir => continue,
                _ => bail!("path {path:?} must be relative to the sandbox directory, without .."),
            }
            if std::fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_symlink()) {
                bail!("{path:?} goes through a symlink; use the real path");
            }
        }
        Ok(p)
    }
}

impl Sandbox for BwrapSandbox {
    fn exec(&mut self, command: &str, timeout: Duration) -> Result<(Option<i32>, String)> {
        let out = jail::exec(&self.dir, self.uid, command, timeout, &self.pool.rlimits)?;
        self.stats.execs += 1;
        self.stats.exec_secs += out.secs;
        self.stats.timeouts += out.code.is_none() as usize;
        self.stats.stragglers += out.stragglers;
        Ok((out.code, out.output))
    }

    fn read(&self, path: &str) -> Result<String> {
        std::fs::read_to_string(self.path(path)?).with_context(|| format!("cannot read {path}"))
    }

    fn write(&mut self, path: &str, content: &[u8]) -> Result<()> {
        let p = self.path(path)?;
        // create missing parent dirs one at a time, so each is the sandbox's
        let mut d = self.dir.clone();
        if let Some(parent) = p.parent().and_then(|x| x.strip_prefix(&self.dir).ok()) {
            for c in parent.components() {
                d.push(c);
                if !d.exists() {
                    std::fs::create_dir(&d)?;
                    chown(&d, Some(self.uid), Some(self.uid))?;
                }
            }
        }
        std::fs::write(&p, content).with_context(|| format!("cannot write {path}"))?;
        chown(&p, Some(self.uid), Some(self.uid))?;
        Ok(())
    }
}

impl Drop for BwrapSandbox {
    fn drop(&mut self) {
        jail::kill_uid(self.uid);
        let _ = std::fs::remove_dir_all(&self.dir);
        self.pool.free_uids.lock().unwrap().push(self.uid);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Needs Linux, root and bwrap (a Modal container); skipped elsewhere.
    /// Each test gets its own uid range, so parallel tests can't kill each
    /// other's processes.
    fn pool(first_uid: u32) -> Option<Arc<Pool>> {
        let ok = unsafe { libc::geteuid() } == 0 && std::process::Command::new("bwrap").arg("--version").output().is_ok();
        if !ok {
            eprintln!("skipped: needs root and bwrap");
            return None;
        }
        let root = std::env::temp_dir().join(format!("lotus-pool-test-{first_uid}"));
        Some(Pool::new(&root, first_uid, 8, Rlimits::default()).unwrap())
    }

    fn files(list: &[(&str, &str)]) -> Files {
        list.iter().map(|(f, d)| (f.to_string(), d.as_bytes().to_vec())).collect()
    }

    const T: Duration = Duration::from_secs(10);

    #[test]
    fn runs_isolated() {
        let Some(pool) = pool(200_000) else { return };
        let mut sb = pool.create(&files(&[("a/b.txt", "hi")]), &vec![]).unwrap();
        let (code, out) = sb.exec("cat a/b.txt && id -u && pwd", T).unwrap();
        assert_eq!(code, Some(0), "{out}");
        assert!(out.contains("hi") && out.contains(&sb.uid().to_string()) && out.contains("/work"), "{out}");
        // the host's files, other sandboxes and the network are out of reach
        assert_ne!(sb.exec("ls /root", T).unwrap().0, Some(0));
        assert_ne!(sb.exec(&format!("ls {}", pool.root.display()), T).unwrap().0, Some(0));
        let net = "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\"";
        assert_ne!(sb.exec(net, T).unwrap().0, Some(0));
    }

    #[test]
    fn nothing_survives_a_command() {
        let Some(pool) = pool(200_100) else { return };
        let mut sb = pool.create(&vec![], &vec![]).unwrap();
        let t = Instant::now();
        let (code, _) = sb.exec("sleep 100 & sleep 100", Duration::from_secs(1)).unwrap();
        assert_eq!(code, None);
        assert!(t.elapsed() < Duration::from_secs(5));
        // a daemonized process doesn't outlive its command either
        let (code, out) = sb.exec("setsid sleep 100 > /dev/null 2>&1 & echo started", T).unwrap();
        assert_eq!(code, Some(0), "{out}");
        assert_eq!(jail::kill_uid(sb.uid()), 0);
    }

    #[test]
    fn bombs_are_contained() {
        let Some(pool) = pool(200_200) else { return };
        let mut sb = pool.create(&vec![], &vec![]).unwrap();
        let (code, out) = sb.exec("python3 -c \"x=[]\nwhile True: x.append(bytearray(10**7))\"", T).unwrap();
        assert!(code != Some(0) && out.contains("MemoryError"), "{out}");
        let (code, _) = sb.exec("head -c 200000000 /dev/zero > big", T).unwrap();
        assert_ne!(code, Some(0));
        sb.exec("bomb() { bomb | bomb & }; bomb", Duration::from_secs(3)).unwrap();
        assert_eq!(jail::kill_uid(sb.uid()), 0);
        // the sandbox, and others, still work afterwards
        let mut other = pool.create(&vec![], &vec![]).unwrap();
        assert_eq!(other.exec("true", T).unwrap().0, Some(0));
        assert_eq!(sb.exec("true", T).unwrap().0, Some(0));
    }

    #[test]
    fn forks_are_independent() {
        let Some(pool) = pool(200_300) else { return };
        let sb = pool.create(&files(&[("f.py", "x = 1\n")]), &files(&[("g.py", "y = 2\n")])).unwrap();
        let mut forks = pool.fork(&sb, 3).unwrap();
        forks[0].write("f.py", b"x = 99\n").unwrap();
        assert_eq!(forks[0].read("f.py").unwrap(), "x = 99\n");
        assert_eq!(forks[1].read("f.py").unwrap(), "x = 1\n");
        assert_eq!(forks[2].read("g.py").unwrap(), "y = 2\n");
        assert_eq!(sb.read("f.py").unwrap(), "x = 1\n");
    }

    #[test]
    fn symlinks_are_refused() {
        let Some(pool) = pool(200_400) else { return };
        let mut sb = pool.create(&vec![], &vec![]).unwrap();
        sb.exec("ln -s /etc/shadow link && mkdir d && ln -s / d/up", T).unwrap();
        assert!(sb.read("link").is_err());
        assert!(sb.write("link", b"x").is_err());
        assert!(sb.read("d/up/etc/shadow").is_err());
    }
}