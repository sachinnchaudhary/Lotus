//! The policy behind a rusglang-server: implements episode::Model over the
//! server's protocol (TCP; JSON header + raw body; token ids as little-endian
//! u32s).
//!
//! One RemoteModel = one trajectory = one connection and one session on the
//! server. The first turn starts the session; later turns continue it with
//! just the new environment text, so the server's KV (parked in SunLight
//! between turns) is reused. RemoteModel records every token of the
//! trajectory with who produced it: what the trainer learns from.

use std::io::{Read, Write};
use std::net::TcpStream;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::episode::{Model, ModelTurn, Stop};

pub struct RemoteModel {
    conn: TcpStream,
    /// sampling parameters sent with every turn (temperature, top_p, top_k,
    /// max_tokens = the per-turn token limit, ...)
    params: Value,
    session: Option<u64>,
    max_seq_len: usize,
    /// every token of the trajectory so far
    pub tokens: Vec<u32>,
    /// per token: true = sampled by the policy (trained on), false = prompt or
    /// environment text (context only)
    pub sampled: Vec<bool>,
    /// per token: its log-probability under the policy that sampled it (0 for
    /// tokens that weren't sampled)
    pub logprobs: Vec<f32>,
    /// per token: the weight version that sampled it (0 for tokens that
    /// weren't sampled): how far off-policy each token is when training
    pub versions: Vec<u64>,
    /// a group member's first turn, already generated (see join)
    first_turn: Option<GroupStart>,
}

/// One member of a GRPO group started with RemoteModel::start_group: its
/// session and its first turn (the server prefilled the shared prompt once).
#[derive(Debug, Clone)]
pub struct GroupStart {
    pub session: u64,
    pub prompt: Vec<u32>,
    pub out: Vec<u32>,
    pub logprobs: Vec<f32>,
    pub versions: Vec<u64>,
    pub finish: String,
    pub ttft_secs: f64,
}

impl RemoteModel {
    /// `params`, e.g. json!({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 8192})
    pub fn connect(addr: &str, params: Value) -> Result<RemoteModel> {
        let conn = TcpStream::connect(addr).with_context(|| format!("connect to rusglang-server at {addr}"))?;
        conn.set_nodelay(true)?;
        let mut m = RemoteModel { conn, params, session: None, max_seq_len: 0, tokens: Vec::new(), sampled: Vec::new(), logprobs: Vec::new(), versions: Vec::new(), first_turn: None };
        let (info, _) = m.call(json!({"op": "info"}), &[])?;
        m.max_seq_len = info["info"]["max_seq_len"].as_u64().context("server info has no max_seq_len")? as usize;
        Ok(m)
    }

    /// GRPO: `n` trajectories on one prompt. The server prefills the prompt
    /// once and runs every member's first turn; each trajectory then `join`s
    /// its member on its own connection.
    pub fn start_group(addr: &str, params: Value, prompt: &str, n: usize) -> Result<Vec<GroupStart>> {
        let mut m = RemoteModel::connect(addr, params)?;
        let ids = m.encode(prompt)?;
        let header = json!({"op": "start_group", "n": n, "params": m.params, "keep": true});
        let (resp, body) = m.call(header, &to_bytes(&ids))?;
        let sessions = resp["sessions"].as_array().context("start_group: no sessions")?;
        let mut rest = &body[..];
        let mut out = Vec::with_capacity(n);
        for (i, s) in sessions.iter().enumerate() {
            let k = u32::from_le_bytes(rest.get(..4).context("start_group: short body")?.try_into()?) as usize;
            let toks = from_bytes(rest.get(4..4 + 4 * k).context("start_group: short body")?)?;
            rest = &rest[4 + 4 * k..];
            out.push(GroupStart {
                session: s.as_u64().context("start_group: bad session")?,
                prompt: ids.clone(),
                out: toks,
                logprobs: f32s(&resp["group_logprobs"][i]),
                versions: u64s(&resp["group_versions"][i]),
                finish: resp["finishes"][i].as_str().unwrap_or("").to_string(),
                ttft_secs: resp["ttfts"][i].as_f64().unwrap_or(0.0),
            });
        }
        Ok(out)
    }

    /// A trajectory whose first turn ran in a group (start_group): its
    /// connection adopts the session, and the episode's first turn() returns
    /// that turn instead of generating one.
    pub fn join(addr: &str, params: Value, g: GroupStart) -> Result<RemoteModel> {
        let mut m = RemoteModel::connect(addr, params)?;
        m.call(json!({"op": "adopt", "session": g.session}), &[])?;
        m.session = Some(g.session);
        m.first_turn = Some(g);
        Ok(m)
    }

    /// Record a turn's tokens and turn its output into a ModelTurn.
    fn finish_turn(&mut self, ids: &[u32], out: Vec<u32>, logprobs: Vec<f32>, versions: Vec<u64>, finish: &str, ttft_secs: f64) -> Result<ModelTurn> {
        self.tokens.extend(ids);
        self.sampled.extend(std::iter::repeat(false).take(ids.len()));
        self.logprobs.extend(std::iter::repeat(0.0).take(ids.len()));
        self.tokens.extend(&out);
        self.sampled.extend(std::iter::repeat(true).take(out.len()));
        // one per sampled token (a missing one, from an older server, is 0)
        self.logprobs.extend((0..out.len()).map(|i| logprobs.get(i).copied().unwrap_or(0.0)));
        self.versions.extend(std::iter::repeat(0).take(ids.len()));
        self.versions.extend((0..out.len()).map(|i| versions.get(i).copied().unwrap_or(0)));
        // the turn's text without its closing <|im_end|> (the token stays in
        // `tokens`: the model sampled it)
        let text_ids = if finish == "eos" { &out[..out.len().saturating_sub(1)] } else { &out[..] };
        let text = self.decode(text_ids)?;
        let stop = if finish == "length" { Stop::Length } else { Stop::Eos };
        Ok(ModelTurn { text, stop, context_tokens: self.tokens.len(), ttft_secs })
    }

    /// The server's engine counters since startup (prefill / decode tokens,
    /// resumes, recomputed KV).
    pub fn server_stats(&mut self) -> Result<Value> {
        let (resp, _) = self.call(json!({"op": "stats"}), &[])?;
        Ok(resp["stats"].clone())
    }

    pub fn encode(&mut self, text: &str) -> Result<Vec<u32>> {
        let (_, body) = self.call(json!({"op": "encode"}), text.as_bytes())?;
        from_bytes(&body)
    }

    pub fn decode(&mut self, ids: &[u32]) -> Result<String> {
        let (_, body) = self.call(json!({"op": "decode"}), &to_bytes(ids))?;
        Ok(String::from_utf8_lossy(&body).into_owned())
    }

    fn call(&mut self, header: Value, body: &[u8]) -> Result<(Value, Vec<u8>)> {
        let h = serde_json::to_vec(&header)?;
        self.conn.write_all(&(h.len() as u32).to_le_bytes())?;
        self.conn.write_all(&h)?;
        self.conn.write_all(&(body.len() as u64).to_le_bytes())?;
        self.conn.write_all(body)?;
        let mut n4 = [0u8; 4];
        self.conn.read_exact(&mut n4)?;
        let mut h = vec![0; u32::from_le_bytes(n4) as usize];
        self.conn.read_exact(&mut h)?;
        let mut n8 = [0u8; 8];
        self.conn.read_exact(&mut n8)?;
        let mut out = vec![0; u64::from_le_bytes(n8) as usize];
        self.conn.read_exact(&mut out)?;
        let resp: Value = serde_json::from_slice(&h)?;
        if let Some(e) = resp["error"].as_str() {
            bail!("rusglang-server: {e}");
        }
        Ok((resp, out))
    }
}

impl Model for RemoteModel {
    fn turn(&mut self, append: &str) -> Result<ModelTurn> {
        if let Some(g) = self.first_turn.take() {
            // generated by the group start; `append` is the same prompt
            return self.finish_turn(&g.prompt, g.out, g.logprobs, g.versions, &g.finish, g.ttft_secs);
        }
        let ids = self.encode(append)?;
        // no room for even a token more: report the context as full, so the
        // episode ends (ContextFull) instead of the server refusing the turn
        if self.tokens.len() + ids.len() + 1 >= self.max_seq_len {
            return Ok(ModelTurn { text: String::new(), stop: Stop::Length, context_tokens: self.max_seq_len, ttft_secs: 0.0 });
        }
        let header = match self.session {
            None => json!({"op": "start", "params": self.params, "keep": true}),
            Some(s) => json!({"op": "continue", "session": s, "params": self.params, "keep": true}),
        };
        let (resp, body) = self.call(header, &to_bytes(&ids))?;
        self.session = resp["session"].as_u64();
        let out = from_bytes(&body)?;
        let finish = resp["finish"].as_str().unwrap_or("").to_string();
        let ttft_secs = resp["ttft_secs"].as_f64().unwrap_or(0.0);
        let logprobs = f32s(&resp["logprobs"]);
        let versions = u64s(&resp["versions"]);
        self.finish_turn(&ids, out, logprobs, versions, &finish, ttft_secs)
    }
}

impl Drop for RemoteModel {
    /// the episode is over: free the session's KV on the server
    fn drop(&mut self) {
        if let Some(s) = self.session {
            let _ = self.call(json!({"op": "close", "session": s}), &[]);
        }
    }
}

fn u64s(v: &Value) -> Vec<u64> {
    v.as_array().into_iter().flatten().map(|x| x.as_u64().unwrap_or(0)).collect()
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().into_iter().flatten().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()
}

fn to_bytes(ids: &[u32]) -> Vec<u8> {
    ids.iter().flat_map(|t| t.to_le_bytes()).collect()
}

fn from_bytes(b: &[u8]) -> Result<Vec<u32>> {
    if b.len() % 4 != 0 {
        bail!("token body of {} bytes is not a whole number of u32s", b.len());
    }
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}