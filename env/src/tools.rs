//! What the model sees and can do: the system prompt, the tool schemas, Qwen's
//! chat format around them (Hermes-style <tool_call> / <tool_response>), and
//! the sandbox the tools act on.
//!
//! Turns are appended as text, never re-rendered: the conversation only grows,
//! so the KV of a parked session stays valid (SunLight extends it in place),
//! and the trainer sees exactly the tokens the model was conditioned on.

use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::task::run_process;

pub const SYSTEM_PROMPT: &str = "You are a coding agent working in a sandbox directory. You can only learn about the code by using the tools: never guess what a file contains or where it is.
- Work in small steps: make one or two tool calls, then look at their results before deciding what to do next. Keep your reasoning short; you can think again after every tool result.
- Explore first: run the failing tests to see the real error, then find and read the source code involved.
- To find where a function or class is, search: bash `grep -n 'def name' -r .` gives its file and line; then read_file just those lines. Never page through a big file looking for something.
- Fix with small, targeted edits (the edit tool) to existing files. Never rewrite a file you have not read, and never create new library files.
- Rerun the tests after every change. Hidden tests decide your score.
- Call submit only once the failing tests pass.";

/// Whether the policy is a thinking model (Qwen3-*-Thinking-2507) or an
/// instruct model (Qwen3-*-Instruct-2507); set once at startup.
static THINKING: AtomicBool = AtomicBool::new(true);

pub fn set_thinking(on: bool) {
    THINKING.store(on, Ordering::Relaxed);
}

/// The next assistant turn, as the model's chat template opens it
/// (add_generation_prompt). A thinking model starts inside its <think> block,
/// closes it with </think>, then answers / calls tools.
pub fn assistant_start() -> &'static str {
    if THINKING.load(Ordering::Relaxed) {
        "<|im_start|>assistant\n<think>\n"
    } else {
        "<|im_start|>assistant\n"
    }
}

/// sent when a turn has no tool call; two in a row end the episode
pub const NUDGE: &str = "No tool call found. Use a tool, or call submit if you are done.";
/// sent when a turn hits the per-turn token limit (its tool calls are not run)
pub const CUT_OFF: &str = "Your reply was cut off at the per-turn token limit, so nothing in it was run. Write long files in smaller parts, or use edit.";

const BASH_TIMEOUT: u64 = 60;
const BASH_MAX_TIMEOUT: u64 = 120;
/// tool output kept: head + tail, ~2K tokens in total by default
/// (set_output_chars: bigger tool results, so more prefill per turn)
static OUTPUT_CHARS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(8000);

pub fn set_output_chars(n: usize) {
    OUTPUT_CHARS.store(n.max(200), std::sync::atomic::Ordering::Relaxed);
}

fn output_chars() -> usize {
    OUTPUT_CHARS.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn tool_schemas() -> Vec<Value> {
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
        json!({"type": "function", "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }})
    };
    vec![
        tool(
            "bash",
            "Run a shell command in the sandbox directory. Returns the exit code and output.",
            json!({"command": {"type": "string"}, "timeout": {"type": "integer", "description": "seconds (default 60, max 120)"}}),
            &["command"],
        ),
        tool(
            "read_file",
            "Read a file, with line numbers. Optionally only lines start_line..end_line (1-based, inclusive).",
            json!({"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}),
            &["path"],
        ),
        tool(
            "write_file",
            "Create or overwrite a file with the given content.",
            json!({"path": {"type": "string"}, "content": {"type": "string"}}),
            &["path", "content"],
        ),
        tool(
            "edit",
            "Replace the exact text old with new in a file. old must appear exactly once.",
            json!({"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}),
            &["path", "old", "new"],
        ),
        tool("submit", "Finish: your work is graded on the hidden tests.", json!({}), &[]),
    ]
}

/// The first prompt, as Qwen's chat template renders [system, user] with the
/// tools and add_generation_prompt=True. `user` states the task.
pub fn render_prompt(user: &str) -> String {
    let mut s = format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
    );
    for t in tool_schemas() {
        s.push('\n');
        s.push_str(&py_json(&t));
    }
    s.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n");
    s.push_str(&format!("<|im_start|>user\n{user}<|im_end|>\n{}", assistant_start()));
    s
}

/// Environment text after a model turn that ran tools: the tool results as one
/// user turn (Qwen's template turns consecutive tool messages into a single
/// user message), then the next assistant header. Starts with "\n" because the
/// model's turn ended with <|im_end|>.
pub fn tool_response_turn(outputs: &[String]) -> String {
    let mut s = String::from("\n<|im_start|>user");
    for o in outputs {
        s.push_str("\n<tool_response>\n");
        s.push_str(o);
        s.push_str("\n</tool_response>");
    }
    s.push_str("<|im_end|>\n");
    s.push_str(assistant_start());
    s
}

/// Environment text for a plain user message (nudges, cut-off notices).
pub fn user_turn(msg: &str) -> String {
    format!("\n<|im_start|>user\n{msg}<|im_end|>\n{}", assistant_start())
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub args: Value,
}

/// The part of a turn after its reasoning: everything after the last </think>
/// (the whole turn if there is none). Tool calls only count here, so a
/// <tool_call> the model writes while thinking is never run.
pub fn answer(text: &str) -> &str {
    text.rfind("</think>").map_or(text, |i| &text[i + "</think>".len()..])
}

/// Every <tool_call>...</tool_call> block in a turn, in order. A block that
/// isn't valid becomes an Err with the message the model gets back.
pub fn parse_tool_calls(text: &str) -> Vec<std::result::Result<ToolCall, String>> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find(OPEN) {
        let after = &rest[i + OPEN.len()..];
        let Some(j) = after.find(CLOSE) else {
            calls.push(Err("error: <tool_call> without </tool_call>".to_string()));
            break;
        };
        calls.push(parse_call(after[..j].trim()));
        rest = &after[j + CLOSE.len()..];
    }
    calls
}

fn parse_call(body: &str) -> std::result::Result<ToolCall, String> {
    let v: Value = serde_json::from_str(body)
        .or_else(|e| serde_json::from_str(&unescape_quotes(body)).map_err(|_| e))
        .map_err(|e| format!("error: tool call is not valid JSON ({e}). Inside JSON strings, write ' as is (no backslash) and \\\" for a double quote."))?;
    let name = v["name"].as_str().ok_or("error: tool call has no \"name\"")?.to_string();
    let args = match &v["arguments"] {
        Value::Null => json!({}),
        // some models put the arguments in as a JSON string
        Value::String(s) => serde_json::from_str(s).map_err(|e| format!("error: arguments are not valid JSON ({e})"))?,
        a => a.clone(),
    };
    Ok(ToolCall { name, args })
}

/// Python-style \' escapes, which Qwen models write inside JSON strings
/// ("raise ValueError(\'...\')"): \' is never valid JSON, so turning it
/// into ' can't change the meaning of a valid call. Escaped backslashes (\\)
/// are kept as they are.
fn unescape_quotes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('\'') => out.push('\''),
            Some(n) => {
                out.push('\\');
                out.push(n);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// Where the tools act. Local (a temp directory + subprocesses) for now; the
/// sandbox daemon implements the same trait later.
pub trait Sandbox {
    /// Run a shell command in the sandbox directory. Returns the exit code
    /// (None = killed at the timeout) and stdout + stderr.
    fn exec(&mut self, command: &str, timeout: Duration) -> Result<(Option<i32>, String)>;
    fn read(&self, path: &str) -> Result<String>;
    fn write(&mut self, path: &str, content: &[u8]) -> Result<()>;
}

/// Run one tool call; returns the text the model gets back.
pub fn run_tool(sandbox: &mut dyn Sandbox, call: &ToolCall) -> String {
    let out = match tool(sandbox, call) {
        Ok(s) => s,
        Err(e) => format!("error: {e:#}"),
    };
    truncate(out.trim_end())
}

fn tool(sb: &mut dyn Sandbox, call: &ToolCall) -> Result<String> {
    let a = &call.args;
    let s = |k: &str| a[k].as_str().with_context(|| format!("{} needs a string argument \"{k}\"", call.name));
    match call.name.as_str() {
        "bash" => {
            let secs = a["timeout"].as_u64().unwrap_or(BASH_TIMEOUT).clamp(1, BASH_MAX_TIMEOUT);
            Ok(match sb.exec(s("command")?, Duration::from_secs(secs))? {
                (Some(code), out) => format!("exit code {code}\n{out}"),
                (None, out) => format!("timed out after {secs}s\n{out}"),
            })
        }
        "read_file" => {
            let path = s("path")?;
            let text = sb.read(path)?;
            let total = text.lines().count();
            let start = a["start_line"].as_u64().unwrap_or(1).max(1) as usize;
            let end = a["end_line"].as_u64().map_or(usize::MAX, |e| e as usize).min(total);
            // Whole lines, from `start`, until the output limit. A big file is
            // read in pages, never with its middle cut out: the model has to
            // see the code it is going to edit.
            let (mut out, mut last) = (String::new(), start.saturating_sub(1));
            for (i, l) in text.lines().enumerate().skip(start - 1).take_while(|(i, _)| i + 1 <= end) {
                let line = format!("{:>5}  {l}\n", i + 1);
                if out.len() + line.len() > output_chars() - 300 && !out.is_empty() {
                    break;
                }
                out.push_str(&line);
                last = i + 1;
            }
            if out.is_empty() {
                return Ok(format!("(no lines in that range: {path} has {total} lines)"));
            }
            if last < end {
                out.push_str(&format!(
                    "[showing lines {start}-{last} of {total}. To see more: read_file with start_line={} \
                     (and end_line), or find what you need first with bash: grep -n 'name' {path}]",
                    last + 1
                ));
            }
            Ok(out)
        }
        "write_file" => {
            let content = s("content")?;
            sb.write(s("path")?, content.as_bytes())?;
            Ok(format!("wrote {} bytes to {}", content.len(), s("path")?))
        }
        "edit" => {
            let (path, old, new) = (s("path")?, s("old")?, s("new")?);
            let text = sb.read(path)?;
            // pasted from read_file's output: its line numbers are not code
            let (old, new) = (strip_line_numbers(old), strip_line_numbers(new));
            let (old, new) = (old.as_str(), new.as_str());
            match text.matches(old).count() {
                0 => match reindented(&text, old, new) {
                    // the right lines, the wrong indentation (the usual slip:
                    // a snippet copied from mid-line): one place matches with
                    // indentation ignored, so edit it, indented as the file is
                    Some(edited) => {
                        sb.write(path, edited.as_bytes())?;
                        Ok(format!("edited {path} (matched ignoring indentation; re-indented to fit)"))
                    }
                    None => bail!(
                        "old text not found in {path}. It must match the file exactly, including indentation, and \
                         without the line numbers read_file shows.\n{}",
                        near_matches(&text, old)
                    ),
                },
                1 => {
                    sb.write(path, text.replacen(old, new, 1).as_bytes())?;
                    Ok(format!("edited {path}"))
                }
                n => {
                    let at: Vec<String> = text.match_indices(old).take(8).map(|(i, _)| (text[..i].lines().count().max(1)).to_string()).collect();
                    bail!("old text appears {n} times in {path} (at lines {}); include more surrounding lines so it is unique", at.join(", "))
                }
            }
        }
        other => bail!("unknown tool {other:?}; the tools are bash, read_file, write_file, edit, submit"),
    }
}

/// Drop read_file's line-number prefix ("  123  code") -- but only when every
/// non-blank line has one: otherwise the text is code that just looks so.
fn strip_line_numbers(s: &str) -> String {
    let numbered = |l: &str| {
        let t = l.trim_start();
        let digits = t.len() - t.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        digits > 0 && t[digits..].starts_with("  ")
    };
    if s.lines().filter(|l| !l.trim().is_empty()).count() == 0 || !s.lines().filter(|l| !l.trim().is_empty()).all(numbered) {
        return s.to_string();
    }
    let out: Vec<&str> = s
        .lines()
        .map(|l| {
            let t = l.trim_start();
            let digits = t.len() - t.trim_start_matches(|c: char| c.is_ascii_digit()).len();
            if digits > 0 { &t[digits + 2..] } else { l }
        })
        .collect();
    let mut joined = out.join("\n");
    if s.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn indent(l: &str) -> usize {
    l.len() - l.trim_start_matches(' ').len()
}

/// `old` matched with each line's indentation ignored. Only if exactly one
/// place matches: the file with that place replaced by `new`, re-indented by
/// what `old` got wrong -- the first line's shift and the other lines' (a
/// snippet copied from mid-line loses only its first line's indentation).
fn reindented(text: &str, old: &str, new: &str) -> Option<String> {
    let want: Vec<&str> = old.lines().collect();
    let first = want.iter().position(|l| !l.trim().is_empty())?;
    let last = want.iter().rposition(|l| !l.trim().is_empty())?;
    let want = &want[first..=last];
    let lines: Vec<&str> = text.split('\n').collect();
    let mut at = None;
    for s in 0..lines.len().saturating_sub(want.len() - 1) {
        if want.iter().zip(&lines[s..]).all(|(w, l)| w.trim() == l.trim()) {
            if at.is_some() {
                return None; // more than one place: never guess
            }
            at = Some(s);
        }
    }
    let at = at?;
    let shift = |w: &str, l: &str| indent(l) as i64 - indent(w) as i64;
    let first_shift = shift(want[0], lines[at]);
    // the most common shift among the other non-blank lines
    let mut counts = std::collections::HashMap::new();
    for (w, l) in want.iter().zip(&lines[at..]).skip(1).filter(|(w, _)| !w.trim().is_empty()) {
        *counts.entry(shift(w, l)).or_insert(0) += 1;
    }
    let rest_shift = counts.into_iter().max_by_key(|&(_, n)| n).map_or(first_shift, |(d, _)| d);
    let re: Vec<String> = new
        .lines()
        .enumerate()
        .map(|(i, l)| {
            if l.trim().is_empty() {
                return String::new();
            }
            let d = if i == 0 { first_shift } else { rest_shift };
            let n = (indent(l) as i64 + d).max(0) as usize;
            format!("{}{}", " ".repeat(n), l.trim_start_matches(' '))
        })
        .collect();
    let mut out: Vec<String> = lines[..at].iter().map(|l| l.to_string()).collect();
    out.extend(re);
    out.extend(lines[at + want.len()..].iter().map(|l| l.to_string()));
    Some(out.join("\n"))
}

/// For an edit whose old text isn't in the file: where the file has text like
/// it, with line numbers, so the model can copy the real thing. Looks for the
/// old text's longest line; failing that, for lines sharing the most words.
fn near_matches(text: &str, old: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let Some(key) = old.lines().map(str::trim).filter(|l| !l.is_empty()).max_by_key(|l| l.len()) else {
        return "old is empty.".to_string();
    };
    let mut hits: Vec<usize> = lines.iter().enumerate().filter(|(_, l)| l.trim() == key).map(|(i, _)| i).collect();
    if hits.is_empty() {
        let words = |s: &str| -> std::collections::HashSet<String> {
            s.split(|c: char| !c.is_alphanumeric() && c != '_').filter(|w| w.len() > 2).map(str::to_string).collect()
        };
        let want = words(key);
        let mut scored: Vec<(usize, usize)> = lines
            .iter()
            .enumerate()
            .map(|(i, l)| (words(l).intersection(&want).count(), i))
            .filter(|(n, _)| *n * 2 >= want.len().max(1)) // shares at least half its words
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        hits = scored.into_iter().take(3).map(|(_, i)| i).collect();
    }
    if hits.is_empty() {
        return "Nothing in the file looks like it: read the file (or grep -n) to find the code you want to change.".to_string();
    }
    hits.truncate(3);
    hits.sort();
    let mut out = String::from("The closest lines in the file:");
    for h in hits {
        out.push_str("\n---");
        for i in h.saturating_sub(2)..(h + 3).min(lines.len()) {
            out.push_str(&format!("\n{:>5}  {}", i + 1, lines[i]));
        }
    }
    out
}

/// Keep the head and tail of long output.
fn truncate(s: &str) -> String {
    if s.len() <= output_chars() {
        return s.to_string();
    }
    let half = output_chars() / 2;
    let head = &s[..s.floor_char_boundary(half)];
    let tail = &s[s.ceil_char_boundary(s.len() - half)..];
    let omitted = s[head.len()..s.len() - tail.len()].lines().count();
    format!("{head}\n... [{omitted} lines omitted] ...\n{tail}")
}

/// A sandbox in a fresh temp directory, deleted on drop. No isolation: for
/// development and scripted tests only.
pub struct LocalSandbox {
    root: PathBuf,
    /// prepended to PATH, so `python` in commands is the task's python
    bin: Option<PathBuf>,
}

impl LocalSandbox {
    /// An empty sandbox; the task fills it (Env::setup). `python` is what
    /// `python` means inside it.
    pub fn new(python: &str) -> Result<Self> {
        let bin = Path::new(python).parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf);
        Ok(LocalSandbox { root: scratch_dir("sandbox")?, bin })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `path` inside the sandbox; absolute paths and `..` are refused.
    fn path(&self, path: &str) -> Result<PathBuf> {
        let p = Path::new(path);
        if p.components().any(|c| !matches!(c, Component::Normal(_) | Component::CurDir)) {
            bail!("path {path:?} must be relative to the sandbox directory, without ..");
        }
        Ok(self.root.join(p))
    }
}

impl Sandbox for LocalSandbox {
    fn exec(&mut self, command: &str, timeout: Duration) -> Result<(Option<i32>, String)> {
        // Windows has no bash by default: cmd runs simple commands like `python run_tests.py`
        let mut cmd = if cfg!(windows) { Command::new("cmd") } else { Command::new("bash") };
        cmd.arg(if cfg!(windows) { "/C" } else { "-c" }).arg(command).current_dir(&self.root);
        python_env(&mut cmd);
        if let Some(bin) = &self.bin {
            let path = std::env::var_os("PATH").unwrap_or_default();
            cmd.env("PATH", std::env::join_paths(std::iter::once(bin.clone()).chain(std::env::split_paths(&path)))?);
        }
        let out = run_process(cmd, "", timeout)?;
        Ok((out.status.map(|s| s.code().unwrap_or(-1)), out.stdout + &out.stderr))
    }

    fn read(&self, path: &str) -> Result<String> {
        std::fs::read_to_string(self.path(path)?).with_context(|| format!("cannot read {path}"))
    }

    fn write(&mut self, path: &str, content: &[u8]) -> Result<()> {
        let p = self.path(path)?;
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&p, content).with_context(|| format!("cannot write {path}"))
    }
}

impl Drop for LocalSandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Environment for every Python we start: no .pyc files (a mutant and the
/// original can share size and mtime, and a stale .pyc would run the wrong
/// code), and no auto-loaded pytest plugins from the host.
pub fn python_env(cmd: &mut Command) {
    cmd.env("PYTHONDONTWRITEBYTECODE", "1").env("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1");
}

/// A new empty directory under the system temp dir.
pub fn scratch_dir(tag: &str) -> Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join("lotus").join(format!("{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// JSON the way Python's json.dumps writes it (", " and ": "), which is what
/// the chat template's `tojson` produces. Needs serde_json's preserve_order so
/// keys keep the order we wrote them in.
fn py_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => {
            let items: Vec<String> = o.iter().map(|(k, v)| format!("{}: {}", Value::String(k.clone()), py_json(v))).collect();
            format!("{{{}}}", items.join(", "))
        }
        other => other.to_string(),
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_calls() {
        let text = "I'll write it.\n<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.py\", \"content\": \"x\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"submit\", \"arguments\": {}}\n</tool_call>";
        let calls = parse_tool_calls(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].as_ref().unwrap().name, "write_file");
        assert_eq!(calls[1].as_ref().unwrap().name, "submit");
        assert!(parse_tool_calls("<tool_call>{bad}</tool_call>")[0].is_err());
        assert!(parse_tool_calls("no calls here").is_empty());
        // a call inside the reasoning is not a call
        let turn = "maybe <tool_call>\n{\"name\": \"submit\", \"arguments\": {}}\n</tool_call>? no.\n</think>\n\nDone.";
        assert!(parse_tool_calls(answer(turn)).is_empty());
        assert_eq!(answer("no reasoning"), "no reasoning");
    }

    #[test]
    fn python_style_json() {
        assert_eq!(py_json(&json!({"b": 1, "a": [1, "x"]})), r#"{"b": 1, "a": [1, "x"]}"#);
    }

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall { name: name.into(), args }
    }

    #[test]
    fn python_style_quote_escapes_are_repaired() {
        // what the model wrote: \' (not JSON) in "old"; an escaped backslash
        // followed by a quote (valid JSON: \\') in "new"
        let body = r#"{"name": "edit", "arguments": {"path": "f.py", "old": "raise ValueError(\'x\')", "new": "a\\'b"}}"#;
        let c = parse_call(body).unwrap();
        assert_eq!(c.args["old"], "raise ValueError('x')");
        assert_eq!(c.args["new"], "a\\'b"); // the backslash stays: a\'b
    }

    #[test]
    fn big_files_are_read_in_pages() {
        let mut sb = LocalSandbox::new("python").unwrap();
        let text: String = (1..=5000).map(|i| format!("line number {i} of a long module
")).collect();
        sb.write("big.py", text.as_bytes()).unwrap();
        let out = run_tool(&mut sb, &call("read_file", json!({"path": "big.py"})));
        assert!(out.starts_with("    1  line number 1 of"), "{}", &out[..80]);
        assert!(out.contains("[showing lines 1-") && out.contains("of 5000. To see more: read_file with start_line="), "{}", &out[out.len() - 300..]);
        assert!(!out.contains("omitted"), "no middle cut out");
        let page = run_tool(&mut sb, &call("read_file", json!({"path": "big.py", "start_line": 2500, "end_line": 2502})));
        assert_eq!(page, " 2500  line number 2500 of a long module
 2501  line number 2501 of a long module
 2502  line number 2502 of a long module");
    }

    #[test]
    fn edits_forgive_indentation_and_line_numbers() {
        let mut sb = LocalSandbox::new("python").unwrap();
        let file = "def index(n, j):\n    for i in range(n):\n        if i <= j:\n            index += comb(j, i)\n    return index\n";
        // what the model did in the H100 run: the first line copied from
        // mid-line (no indentation), the next one indented wrong too
        sb.write("f.py", file.as_bytes()).unwrap();
        let out = run_tool(&mut sb, &call("edit", json!({"path": "f.py", "old": "if i <= j:\n          index += comb(j, i)", "new": "if i < j:\n          index += comb(j, i)"})));
        assert!(out.contains("matched ignoring indentation"), "{out}");
        assert_eq!(sb.read("f.py").unwrap(), file.replace("i <= j", "i < j"));
        // everything shifted alike (dedented snippet)
        sb.write("f.py", file.as_bytes()).unwrap();
        let out = run_tool(&mut sb, &call("edit", json!({"path": "f.py", "old": "if i <= j:\n    index += comb(j, i)", "new": "if i < j:\n    index += comb(j, i) + 1"})));
        assert!(out.contains("matched ignoring indentation"), "{out}");
        assert_eq!(sb.read("f.py").unwrap(), file.replace("i <= j", "i < j").replace("comb(j, i)", "comb(j, i) + 1"));
        // pasted with read_file's line numbers
        sb.write("f.py", file.as_bytes()).unwrap();
        let out = run_tool(&mut sb, &call("edit", json!({"path": "f.py", "old": "    3          if i <= j:", "new": "    3          if i < j:"})));
        assert_eq!(out, "edited f.py", "{out}");
        assert_eq!(sb.read("f.py").unwrap(), file.replace("i <= j", "i < j"));
        // ambiguous with indentation ignored: refused, never guessed
        sb.write("g.py", b"if a:\n    x = 1\n    y = 2\nif b:\n        x = 1\n        y = 2\n").unwrap();
        // not in the file as written, but in two places with indentation ignored
        let out = run_tool(&mut sb, &call("edit", json!({"path": "g.py", "old": "x = 1\n  y = 2", "new": "x = 3\n  y = 4"})));
        assert!(out.contains("not found"), "{out}");
        assert_eq!(sb.read("g.py").unwrap(), "if a:\n    x = 1\n    y = 2\nif b:\n        x = 1\n        y = 2\n");
    }

    #[test]
    fn failed_edits_show_the_closest_lines() {
        let mut sb = LocalSandbox::new("python").unwrap();
        sb.write("f.py", b"def wraps(func):
    def wrapper(*args, **kw):
        return func(*args, **kw)
    return wrapper
").unwrap();
        // a real mismatch (a word differs, not just indentation): not found,
        // and the closest lines are shown
        let out = run_tool(&mut sb, &call("edit", json!({"path": "f.py", "old": "return func(*args, **kwargs)
  return wrapper", "new": "x"})));
        assert!(out.contains("not found") && out.contains("    3          return func(*args, **kw)"), "{out}");
        // similar words, not the same line
        let out = run_tool(&mut sb, &call("edit", json!({"path": "f.py", "old": "def wrapper(*args, **kwargs):", "new": "x"})));
        assert!(out.contains("    2      def wrapper(*args, **kw):"), "{out}");
        // nothing like it
        let out = run_tool(&mut sb, &call("edit", json!({"path": "f.py", "old": "class Unrelated:", "new": "x"})));
        assert!(out.contains("Nothing in the file looks like it"), "{out}");
        // ambiguous: says where
        let out = run_tool(&mut sb, &call("edit", json!({"path": "f.py", "old": "args", "new": "x"})));
        assert!(out.contains("appears 2 times") && out.contains("at lines 2, 3"), "{out}");
    }

    #[test]
    fn truncates_middle() {
        let long = "line\n".repeat(5000);
        let t = truncate(&long);
        assert!(t.len() < output_chars() + 100 && t.contains("lines omitted"));
    }
}