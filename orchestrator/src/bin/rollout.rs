//! rollout: GRPO-style groups of real episodes through the whole stack:
//! rusglang-server (the policy), sandboxd (sandboxes, jailed grading). Every
//! trajectory goes to a JSONL file; a JSON summary (solve rate, learning
//! signal, turn and tool timings) goes to stdout.
//!
//!   LOTUS_TOKEN=... rollout --server 127.0.0.1:7000 --sandboxd 127.0.0.1:7070 \
//!       --tasks data/repo_train.jsonl --groups 8 --g 8 --max-tokens 8192 \
//!       --max-turns 30 --max-secs 1500 --out rollouts.jsonl
//!
//! Run from the Lotus root (tasks read their repos from data/repos).

use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use env::episode::{run_episode, Env, Limits};
use env::remote::{GroupStart, RemoteModel};
use env::repo::RepoTask;
use env::task::load;
use env::tools::Sandbox;
use sandbox::Cluster;
use serde_json::{json, Value};

/// What every group needs, shared by all of their threads.
struct Run<'a> {
    server: &'a str,
    cluster: &'a Cluster,
    limits: &'a Limits,
    params: &'a Value,
    g: usize,
    /// GRPO groups start with the prompt prefilled once (start_group)
    group_prefill: bool,
    out: &'a Mutex<std::fs::File>,
    rows: &'a Mutex<Vec<Value>>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str, default: &str| {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.to_string())
    };
    let server = flag("--server", "127.0.0.1:7000");
    let sandboxd = flag("--sandboxd", "127.0.0.1:7070");
    let groups: usize = flag("--groups", "8").parse()?;
    let g: usize = flag("--g", "8").parse()?;
    let max_tokens: usize = flag("--max-tokens", "8192").parse()?;
    let max_turns: usize = flag("--max-turns", "30").parse()?;
    let max_secs: u64 = flag("--max-secs", "1500").parse()?;
    let out_path = flag("--out", "rollouts.jsonl");
    // thinking (Qwen3-*-Thinking-2507) or instruct (Qwen3-*-Instruct-2507) chat format
    env::tools::set_thinking(flag("--thinking", "true") == "true");
    // --tool-output-chars: tool output kept per call (default 8000, ~2K tokens)
    env::tools::set_output_chars(flag("--tool-output-chars", "8000").parse()?);
    let token = std::env::var("LOTUS_TOKEN").context("set LOTUS_TOKEN (sandboxd's token)")?;

    let tasks: Vec<RepoTask> = load(flag("--tasks", "data/repo_train.jsonl"))?;
    // --task ID: every group is that one task (one-task RL); default: `groups`
    // tasks spread over the repos
    let only = flag("--task", "");
    let picked: Vec<&RepoTask> = if only.is_empty() {
        spread(&tasks, groups)
    } else {
        let t = tasks.iter().find(|t| t.id == only).with_context(|| format!("no task {only}"))?;
        vec![t; groups]
    };
    // --tool-latency 15-30: every turn's tool results take 15-30 s (simulated
    // builds / CI); --max-context: tokens before an episode ends ContextFull
    let latency = flag("--tool-latency", "0");
    let (lo, hi) = latency.split_once('-').unwrap_or((&latency, &latency));
    let tool_latency: (f64, f64) = (lo.parse()?, hi.parse()?);
    let max_context_tokens: usize = flag("--max-context", "49152").parse()?;
    let limits = Limits { max_turns, max_time: Duration::from_secs(max_secs), tool_latency, max_context_tokens, ..Limits::repo() };
    // Qwen3-4B-Thinking-2507's recommended sampling (generation_config.json)
    let params = json!({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": max_tokens});
    let cluster = Cluster::new(&[(sandboxd.as_str(), 2000)], &token);
    let out = Mutex::new(std::fs::File::create(&out_path)?);
    let rows = Mutex::new(Vec::new());
    let group_prefill = flag("--group-prefill", "false") == "true";
    let run = Run { server: &server, cluster: &cluster, limits: &limits, params: &params, g, group_prefill, out: &out, rows: &rows };

    eprintln!("{} groups x {g} samples, {} turns max, {max_tokens} tokens per turn, {} context, tool latency {:?} s", picked.len(), limits.max_turns, limits.max_context_tokens, limits.tool_latency);
    // --concurrent-groups C: keep C groups in flight, starting the next task
    // as each finishes (the async RL loop's steady stream); default: all at once
    let concurrent: usize = flag("--concurrent-groups", "0").parse()?;
    let concurrent = if concurrent == 0 { picked.len() } else { concurrent.min(picked.len()) };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..concurrent {
            let (run, next, picked) = (&run, &next, &picked);
            s.spawn(move || loop {
                let gi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(task) = picked.get(gi) else { break };
                if let Err(e) = group(run, gi, task) {
                    eprintln!("group {gi} ({}): {e:#}", task.id);
                }
            });
        }
    });
    let wall = t0.elapsed().as_secs_f64();
    let rows = rows.into_inner().unwrap();
    let mut out = summary(&rows, groups * g, g, wall);
    // what the engine and the sandboxes did over the run
    out["engine"] = RemoteModel::connect(&server, json!({}))
        .and_then(|mut m| m.server_stats())
        .unwrap_or_else(|e| json!({"error": format!("{e:#}")}));
    out["sandboxes"] = match cluster.stats() {
        Ok(nodes) => json!(nodes.into_iter().map(|(addr, s)| json!({"addr": addr, "stats": format!("{s:?}")})).collect::<Vec<_>>()),
        Err(e) => json!({"error": format!("{e:#}")}),
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

/// `n` tasks spread over the repos (round robin), the same every run.
fn spread(tasks: &[RepoTask], n: usize) -> Vec<&RepoTask> {
    let mut by_repo: BTreeMap<&str, Vec<&RepoTask>> = BTreeMap::new();
    for t in tasks {
        by_repo.entry(&t.repo).or_default().push(t);
    }
    (0..).flat_map(|i| by_repo.values().filter_map(move |v| v.get(i).copied())).take(n).collect()
}

/// One task, G samples: one sandbox forked G-1 times, G episodes at once.
fn group(run: &Run, gi: usize, task: &RepoTask) -> Result<()> {
    let t = Instant::now();
    let parent = run.cluster.create(task, run.limits)?;
    let create_secs = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut sandboxes = parent.fork(run.g - 1)?;
    let fork_secs = t.elapsed().as_secs_f64();
    sandboxes.push(parent);
    run.rows.lock().unwrap().push(json!({"kind": "group", "group": gi, "create_secs": create_secs, "fork_secs": fork_secs}));
    // --group-prefill: the G samples' shared prompt is prefilled once
    let mut starts: Vec<Option<GroupStart>> = if run.group_prefill {
        let prompt = env::tools::render_prompt(&task.prompt());
        RemoteModel::start_group(run.server, run.params.clone(), &prompt, run.g)?.into_iter().map(Some).collect()
    } else {
        vec![None; run.g]
    };
    std::thread::scope(|s| {
        for ((i, mut sb), start) in sandboxes.into_iter().enumerate().zip(starts.drain(..)) {
            s.spawn(move || {
                let t = Instant::now();
                let t_start = unix_secs();
                let result = (|| -> Result<()> {
                    let mut model = match start {
                        Some(g) => RemoteModel::join(run.server, run.params.clone(), g)?,
                        None => RemoteModel::connect(run.server, run.params.clone())?,
                    };
                    let mut fresh = || -> Result<Box<dyn Sandbox>> { Ok(Box::new(run.cluster.fresh(task)?)) };
                    let ep = run_episode(task, &mut model, &mut sb, &mut fresh, run.limits)?;
                    // wall-clock start and end: the trainer measures experience -> weights from them
                    let line = json!({"group": gi, "sample": i, "g": run.g, "t_start": t_start, "t_end": unix_secs(),
                                      "episode": ep, "tokens": model.tokens, "sampled": model.sampled,
                                      "logprobs": model.logprobs, "versions": model.versions});
                    writeln!(run.out.lock().unwrap(), "{line}")?;
                    run.rows.lock().unwrap().push(json!({
                        "group": gi, "reward": ep.reward, "end": ep.end, "turns": ep.turns,
                        "tool_calls": ep.tool_calls, "wall_secs": ep.wall_secs, "grade_secs": ep.grade_secs,
                        "tokens": model.tokens.len(), "sampled": model.sampled.iter().filter(|&&x| x).count(),
                        "turn_log": ep.turn_log,
                    }));
                    eprintln!("  [{:7.1}s] {} sample {i}: reward {} after {} turns ({:?})",
                              t.elapsed().as_secs_f64(), task.id, ep.reward, ep.turns, ep.end);
                    Ok(())
                })();
                if let Err(e) = result {
                    eprintln!("  {} sample {i}: {e:#}", task.id);
                }
            });
        }
    });
    Ok(())
}

fn unix_secs() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn pct(mut v: Vec<f64>) -> Value {
    if v.is_empty() {
        return json!(null);
    }
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    json!({"n": v.len(), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": q(1.0)})
}

fn summary(all: &[Value], expected: usize, g: usize, wall: f64) -> Value {
    let f = |r: &Value, k: &str| r[k].as_f64().unwrap_or(0.0);
    let groups: Vec<&Value> = all.iter().filter(|r| r["kind"] == "group").collect();
    let rows: Vec<Value> = all.iter().filter(|r| r["kind"] != "group").cloned().collect();
    let rows = &rows[..];
    // time to first token: a session's first turn (queue + prompt prefill),
    // and every later turn (the resume latency)
    let (mut first_ttft, mut resume_ttft) = (Vec::new(), Vec::new());
    for r in rows {
        for (i, t) in r["turn_log"].as_array().into_iter().flatten().enumerate() {
            let v = t["ttft_secs"].as_f64().unwrap_or(0.0);
            if i == 0 { first_ttft.push(v) } else { resume_ttft.push(v) }
        }
    }
    // per group: its rewards. Solved = reward 1 (partial credit is below 1).
    // Learning signal = groups whose G rewards are not all equal.
    let mut per_group: BTreeMap<u64, Vec<f64>> = BTreeMap::new();
    for r in rows {
        per_group.entry(r["group"].as_u64().unwrap_or(0)).or_default().push(f(r, "reward"));
    }
    let full: Vec<&Vec<f64>> = per_group.values().filter(|v| v.len() == g).collect();
    let solved = |v: &Vec<f64>| v.iter().filter(|&&x| x >= 1.0).count();
    let mut ends: BTreeMap<String, usize> = BTreeMap::new();
    for r in rows {
        *ends.entry(r["end"].as_str().unwrap_or("?").to_string()).or_default() += 1;
    }
    let (mut model_turn, mut tool_call, mut run_tests) = (Vec::new(), Vec::new(), Vec::new());
    let mut by_tool: BTreeMap<String, usize> = BTreeMap::new();
    for r in rows {
        for t in r["turn_log"].as_array().into_iter().flatten() {
            model_turn.push(t["model_secs"].as_f64().unwrap_or(0.0));
            for call in t["tools"].as_array().into_iter().flatten() {
                let (name, secs) = (call[0].as_str().unwrap_or("?"), call[1].as_f64().unwrap_or(0.0));
                *by_tool.entry(name.to_string()).or_default() += 1;
                tool_call.push(secs);
                if name == "bash" && secs > 0.2 {
                    run_tests.push(secs); // bash calls that did real work (tests, scripts)
                }
            }
        }
    }
    let n = rows.len().max(1) as f64;
    json!({
        "episodes": rows.len(),
        "episodes_failed": expected - rows.len(),
        "wall_secs": wall,
        "solve_rate": rows.iter().filter(|r| f(r, "reward") >= 1.0).count() as f64 / n,
        "mean_reward": rows.iter().map(|r| f(r, "reward")).sum::<f64>() / n,
        "partial_credit_episodes": rows.iter().filter(|r| f(r, "reward") > 0.0 && f(r, "reward") < 1.0).count(),
        "groups": {
            "complete": full.len(),
            "with_signal": full.iter().filter(|v| v.iter().any(|&x| x != v[0])).count(),
            "none_solved": full.iter().filter(|v| solved(v) == 0).count(),
            "all_solved": full.iter().filter(|v| solved(v) == g).count(),
        },
        "ends": ends,
        "turns_per_episode": pct(rows.iter().map(|r| f(r, "turns")).collect()),
        "tokens_per_episode": pct(rows.iter().map(|r| f(r, "tokens")).collect()),
        "sampled_tokens_per_episode": pct(rows.iter().map(|r| f(r, "sampled")).collect()),
        "episode_secs": pct(rows.iter().map(|r| f(r, "wall_secs")).collect()),
        "model_turn_secs": pct(model_turn),
        "tool_call_secs": pct(tool_call),
        "bash_over_200ms_secs": pct(run_tests),
        "grade_secs": pct(rows.iter().map(|r| f(r, "grade_secs")).collect()),
        "tool_calls_by_name": by_tool,
        "first_turn_ttft_secs": pct(first_ttft),
        "resume_ttft_secs": pct(resume_ttft),
        "sandbox_create_secs": pct(groups.iter().map(|r| f(r, "create_secs")).collect()),
        "sandbox_fork_secs": pct(groups.iter().map(|r| f(r, "fork_secs")).collect()),
        "trajectories_per_hour": rows.len() as f64 / wall * 3600.0,
    })
}