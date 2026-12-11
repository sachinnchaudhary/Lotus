//! One episode: task -> sandbox -> turns of (model, tools) -> reward.

use std::time::{Duration, Instant};

use anyhow::Result;
use serde::Serialize;

use crate::tools::{self, render_prompt, run_tool, LocalSandbox, Sandbox};

/// Why a model turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// the model ended its turn (<|im_end|>, part of `text`'s turn)
    Eos,
    /// cut off at the per-turn token limit
    Length,
}

pub struct ModelTurn {
    /// generated text, without the closing <|im_end|>
    pub text: String,
    pub stop: Stop,
    /// tokens in the whole conversation after this turn
    pub context_tokens: usize,
    /// request sent -> first token, as the server measured it (0 if the
    /// model doesn't report it). For a resumed turn: the resume latency.
    pub ttft_secs: f64,
}

/// The policy. `append` is environment text (the prompt, then tool results)
/// added to the session before the model generates its next turn.
pub trait Model {
    fn turn(&mut self, append: &str) -> Result<ModelTurn>;
}

/// A kind of task: what the model is told, what its sandbox starts with, and
/// how the result is scored. Coding problems (task::Task) and repo bug fixes
/// (repo::RepoTask) implement it.
pub trait Env {
    fn id(&self) -> &str;
    fn prompt(&self) -> String;
   
    fn template_key(&self) -> String;
   
    fn template_files(&self) -> Result<Vec<(String, Vec<u8>)>>;
  
    fn overlay(&self, limits: &Limits) -> Result<Vec<(String, Vec<u8>)>>;
   
    fn setup(&self, sandbox: &mut dyn Sandbox, limits: &Limits) -> Result<()> {
        for (f, data) in self.template_files()?.iter().chain(&self.overlay(limits)?) {
            sandbox.write(f, data)?;
        }
        Ok(())
    }
    /// Score the episode's final state: (tests passed, tests graded). `work` is
    /// the model's sandbox, which grading only reads. `fresh` is a new sandbox
    /// holding just the template: the model's files are copied into it and the
    /// hidden tests run there, jailed.
    fn grade(&self, work: &dyn Sandbox, fresh: &mut dyn Sandbox, limits: &Limits) -> Result<Grade>;
}

/// The result of grading an episode's final state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grade {
    pub tests_passed: usize,
    pub tests_total: usize,
    /// 1 = solved; each task kind defines any partial credit below that
    pub reward: f64,
}

impl Grade {
    /// all or nothing: 1 if every graded test passed
    pub fn binary(tests_passed: usize, tests_total: usize) -> Grade {
        let reward = if tests_total > 0 && tests_passed == tests_total { 1.0 } else { 0.0 };
        Grade { tests_passed, tests_total, reward }
    }
}

#[derive(Debug, Clone)]
pub struct Limits {
    pub max_turns: usize,
    pub max_context_tokens: usize,
    pub max_time: Duration,
    /// coding tasks: tests copied into the sandbox for run_tests.py; the rest are hidden
    pub visible_tests: usize,
    /// every turn's tool results take at least this long, sampled uniformly
    /// per turn (secs): stands in for builds, CI runs or simulations, so the
    /// session sits parked between turns. (0, 0): tools return when done.
    pub tool_latency: (f64, f64),
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_turns: 12, max_context_tokens: 48 * 1024, max_time: Duration::from_secs(600), visible_tests: 2, tool_latency: (0.0, 0.0) }
    }
}

impl Limits {
    /// repo tasks need turns to explore the code before fixing it
    pub fn repo() -> Self {
        Limits { max_turns: 30, ..Limits::default() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    Submitted,
    MaxTurns,
    ContextFull,
    TimeUp,
    /// two turns in a row without a tool call
    NoAction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// prompt, tool results: context only, no loss
    Env,
    /// sampled by the model: trained on
    Policy,
}

#[derive(Debug, Clone, Serialize)]
pub struct Segment {
    pub role: Role,
    pub text: String,
}

/// Timing of one turn: the model's generation, then each tool call it made
/// (what the trajectory engine's park / prefetch decisions are about).
#[derive(Debug, Clone, Serialize)]
pub struct TurnLog {
    /// wall clock (unix seconds) when the model's turn was requested: puts
    /// every process's timings on one clock (the RL loop's time breakdown)
    pub t_unix: f64,
    pub model_secs: f64,
    /// request -> first token (turn 1: queue + prompt prefill; later turns:
    /// the resume latency, KV restore or recompute included)
    pub ttft_secs: f64,
    /// conversation length after the model's turn
    pub context_tokens: usize,
    /// (tool name, seconds) per call, in order
    pub tools: Vec<(String, f64)>,
}

/// Everything about one episode: the trajectory for the trainer and the
/// numbers for the benchmarks.
#[derive(Debug, Clone, Serialize)]
pub struct Episode {
    pub task_id: String,
    pub segments: Vec<Segment>,
    pub end: End,
    pub turns: usize,
    pub tool_calls: usize,
    /// 1 = solved (every graded test passed); below 1, the task kind's
    /// partial credit (Grade::reward)
    pub reward: f64,
    pub tests_passed: usize,
    pub tests_total: usize,
    pub model_secs: f64,
    pub tool_secs: f64,
    pub grade_secs: f64,
    pub wall_secs: f64,
    pub turn_log: Vec<TurnLog>,
}

/// Run one episode in local sandboxes (no isolation: development only).
pub fn run_local(env: &dyn Env, model: &mut dyn Model, limits: &Limits, python: &str) -> Result<Episode> {
    let mut sandbox = LocalSandbox::new(python)?;
    env.setup(&mut sandbox, limits)?;
    run_episode(env, model, &mut sandbox, &mut || Ok(Box::new(local_fresh(env, python)?)), limits)
}

/// A local sandbox holding only `env`'s template, for grading.
pub fn local_fresh(env: &dyn Env, python: &str) -> Result<LocalSandbox> {
    let mut sb = LocalSandbox::new(python)?;
    for (f, data) in env.template_files()? {
        sb.write(&f, &data)?;
    }
    Ok(sb)
}

/// `fresh` makes a new sandbox with only the template in it, for grading.
pub fn run_episode(
    env: &dyn Env,
    model: &mut dyn Model,
    sandbox: &mut dyn Sandbox,
    fresh: &mut dyn FnMut() -> Result<Box<dyn Sandbox>>,
    limits: &Limits,
) -> Result<Episode> {
    let start = Instant::now();
    let mut segments = Vec::new();
    let (mut model_secs, mut tool_secs) = (0.0, 0.0);
    let (mut turns, mut tool_calls, mut idle) = (0, 0, 0);
    let mut append = render_prompt(&env.prompt());
    let mut turn_log = Vec::new();

    let end = loop {
        if turns == limits.max_turns {
            break End::MaxTurns;
        }
        if start.elapsed() > limits.max_time {
            break End::TimeUp;
        }
        let t = Instant::now();
        let t_unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let out = model.turn(&append)?;
        let secs = t.elapsed().as_secs_f64();
        model_secs += secs;
        turn_log.push(TurnLog { t_unix, model_secs: secs, ttft_secs: out.ttft_secs, context_tokens: out.context_tokens, tools: Vec::new() });
        turns += 1;
        segments.push(Segment { role: Role::Env, text: std::mem::take(&mut append) });
        segments.push(Segment { role: Role::Policy, text: out.text.clone() });
        if out.context_tokens >= limits.max_context_tokens {
            break End::ContextFull;
        }
        if out.stop == Stop::Length {
            // the model never closed its turn: close it for it (env text)
            append = format!("<|im_end|>{}", tools::user_turn(tools::CUT_OFF));
            continue;
        }

        let calls = tools::parse_tool_calls(tools::answer(&out.text));
        if calls.is_empty() {
            idle += 1;
            if idle == 2 {
                break End::NoAction;
            }
            append = tools::user_turn(tools::NUDGE);
            continue;
        }
        idle = 0;
        let t = Instant::now();
        let mut outputs = Vec::new();
        let mut submitted = false;
        for call in calls {
            tool_calls += 1;
            match call {
                Ok(c) if c.name == "submit" => {
                    submitted = true;
                    break;
                }
                Ok(c) => {
                    let t = Instant::now();
                    outputs.push(run_tool(sandbox, &c));
                    if let Some(log) = turn_log.last_mut() {
                        log.tools.push((c.name.clone(), t.elapsed().as_secs_f64()));
                    }
                }
                Err(msg) => {
                    // a call that couldn't be parsed: logged too, so the stats
                    // show what the model tried, not just what ran
                    if let Some(log) = turn_log.last_mut() {
                        log.tools.push(("<invalid>".to_string(), 0.0));
                    }
                    outputs.push(msg)
                }
            }
        }
        if submitted {
            tool_secs += t.elapsed().as_secs_f64();
            break End::Submitted;
        }
        // simulated tool latency: pad this turn's tool time up to a sampled
        // floor (real tool time counts toward it)
        let (lo, hi) = limits.tool_latency;
        if hi > 0.0 {
            let want = lo + (hi - lo) * unit_random(start, turns);
            let left = want - t.elapsed().as_secs_f64();
            if left > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(left));
            }
        }
        tool_secs += t.elapsed().as_secs_f64();
        append = tools::tool_response_turn(&outputs);
    };

    // grade the final state, submitted or not
    let t = Instant::now();
    let mut grader = fresh()?;
    let grade = env.grade(&*sandbox, grader.as_mut(), limits)?;
    Ok(Episode {
        task_id: env.id().to_string(),
        segments,
        end,
        turns,
        tool_calls,
        reward: grade.reward,
        tests_passed: grade.tests_passed,
        tests_total: grade.tests_total,
        model_secs,
        tool_secs,
        grade_secs: t.elapsed().as_secs_f64(),
        wall_secs: start.elapsed().as_secs_f64(),
        turn_log,
    })
}

/// A number in [0, 1) that differs per episode and turn (no rand dependency).
fn unit_random(start: Instant, turn: usize) -> f64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(start.elapsed().as_nanos() as u64);
    h.write_usize(turn);
    (h.finish() >> 11) as f64 / (1u64 << 53) as f64
}
