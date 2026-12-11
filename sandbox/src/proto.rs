//! Wire protocol between the orchestrator and sandboxd, over TCP. Every
//! message is a JSON header plus a raw byte body, so file contents travel as
//! bytes, not base64:
//!     u32 header length | header | u64 body length | body     (little endian)

use std::io::{Read, Write};

use anyhow::{bail, Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub type Files = Vec<(String, Vec<u8>)>;

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    /// first message on every connection
    Hello { token: String },
    /// store a template; body = packed files
    Template { key: String },
    /// a new sandbox from a template; body = packed overlay files
    Create { key: String },
    /// `n` copies of a sandbox
    Fork { id: u64, n: usize },
    Exec { id: u64, command: String, timeout_ms: u64 },
    /// response body = the file's content
    Read { id: u64, path: String },
    /// body = the file's content
    Write { id: u64, path: String },
    Destroy { id: u64 },
    Stats,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Response {
    pub error: Option<String>,
    /// Create, Fork: the new sandboxes
    pub ids: Vec<u64>,
    /// Exec: exit code; None = killed at the timeout
    pub code: Option<i32>,
    pub output: String,
    pub secs: f64,
    pub stats: Option<NodeStats>,
}

/// One node's counters, for the benchmarks.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeStats {
    pub capacity: usize,
    pub live: usize,
    pub warm: usize,
    pub created: u64,
    pub warm_hits: u64,
    pub execs: u64,
    pub exec_secs: f64,
    pub timeouts: u64,
    pub stragglers: u64,
    /// time commands spent waiting for a free slot (daemon's exec queue)
    pub queued_secs: f64,
}

const MAX_HEADER: usize = 1 << 20;
const MAX_BODY: u64 = 1 << 30;

pub fn send<T: Serialize>(w: &mut impl Write, header: &T, body: &[u8]) -> Result<()> {
    let h = serde_json::to_vec(header)?;
    w.write_all(&(h.len() as u32).to_le_bytes())?;
    w.write_all(&h)?;
    w.write_all(&(body.len() as u64).to_le_bytes())?;
    w.write_all(body)?;
    w.flush()?;
    Ok(())
}

pub fn recv<T: DeserializeOwned>(r: &mut impl Read) -> Result<(T, Vec<u8>)> {
    let mut n4 = [0u8; 4];
    r.read_exact(&mut n4)?;
    let n = u32::from_le_bytes(n4) as usize;
    if n > MAX_HEADER {
        bail!("message header too large ({n} bytes)");
    }
    let mut h = vec![0; n];
    r.read_exact(&mut h)?;
    let mut n8 = [0u8; 8];
    r.read_exact(&mut n8)?;
    let m = u64::from_le_bytes(n8);
    if m > MAX_BODY {
        bail!("message body too large ({m} bytes)");
    }
    let mut body = vec![0; m as usize];
    r.read_exact(&mut body)?;
    Ok((serde_json::from_slice(&h).context("bad message header")?, body))
}

/// Files as one body: per file, u32 path length | path | u64 length | data.
pub fn pack(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (path, data) in files {
        out.extend((path.len() as u32).to_le_bytes());
        out.extend(path.as_bytes());
        out.extend((data.len() as u64).to_le_bytes());
        out.extend(data);
    }
    out
}

pub fn unpack(mut b: &[u8]) -> Result<Files> {
    let mut out = Vec::new();
    while !b.is_empty() {
        let n = u32::from_le_bytes(take(&mut b, 4)?.try_into()?) as usize;
        let path = String::from_utf8(take(&mut b, n)?.to_vec())?;
        let m = u64::from_le_bytes(take(&mut b, 8)?.try_into()?) as usize;
        out.push((path, take(&mut b, m)?.to_vec()));
    }
    Ok(out)
}

fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    if b.len() < n {
        bail!("truncated file pack");
    }
    let (head, rest) = b.split_at(n);
    *b = rest;
    Ok(head)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let files = vec![("a/b.py".to_string(), b"x = 1\n".to_vec()), ("empty".to_string(), vec![])];
        assert_eq!(unpack(&pack(&files)).unwrap(), files);
        let mut wire = Vec::new();
        send(&mut wire, &Request::Exec { id: 7, command: "ls".into(), timeout_ms: 5 }, b"body").unwrap();
        let (req, body): (Request, Vec<u8>) = recv(&mut wire.as_slice()).unwrap();
        assert!(matches!(req, Request::Exec { id: 7, .. }) && body == b"body");
    }
}