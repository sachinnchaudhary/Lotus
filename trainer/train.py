"""Lotus trainer: GRPO on Lotus rollouts, publishing every new version of the
weights to rusglang-server in place (CUDA IPC, see rusglang's update_weights).

  python trainer/train.py --model /models/Qwen3-4B-Instruct-2507 \
      --rollouts rollouts.jsonl --server 127.0.0.1:7000 --device cuda:3 --steps 1

One step: a batch of whole GRPO groups -> clipped policy-gradient loss against
rusglang's own logprobs (the behavior policy) -> AdamW -> the new weights,
bf16, into the publish buffer -> rusglang copies them into every engine ->
version + 1.

Off-policy and staleness: every sampled token carries the version of the
weights that sampled it (rusglang tags it). A token more than --max-staleness
versions behind the trainer is not trained on (SunLight's max_staleness, the
same rule); a newer one is, with the importance ratio
exp(logp_new - logp_behavior) correcting for the lag.
"""
import argparse
import ctypes
import glob
import json
import math
import os
import random
import socket
import struct
import time

import torch
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM


# ---- rusglang-server's wire format: u32 header len | JSON | u64 body len | body
def call(sock, header, body=b""):
    h = json.dumps(header).encode()
    sock.sendall(struct.pack("<I", len(h)) + h + struct.pack("<Q", len(body)) + body)

    def read(n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("rusglang-server closed the connection")
            buf += chunk
        return buf

    (n,) = struct.unpack("<I", read(4))
    resp = json.loads(read(n))
    (m,) = struct.unpack("<Q", read(8))
    read(m)
    if resp.get("error"):
        raise RuntimeError(f"rusglang-server: {resp['error']}")
    return resp


class Publisher:
    """The weights, bf16, in one GPU buffer that rusglang maps over CUDA IPC.
    Laid out by the checkpoint's tensor names (what rusglang loaded), made
    once; every publish copies the current weights in and asks rusglang to
    copy them out."""

    def __init__(self, model, model_dir, device, server, fast=None):
        names, shapes = [], {}
        for f in sorted(glob.glob(f"{model_dir}/*.safetensors")):
            with safe_open(f, "pt") as st:
                for n in st.keys():
                    names.append(n)
                    shapes[n] = st.get_slice(n).get_shape()
        self.tensors = []  # (name, module, attribute, offset in elements, elements)
        self.fast = fast
        if fast is not None:
            return self._init_fast(fast, names, shapes, device, server)
        off = 0
        for n in sorted(names):
            path, attr = n.rsplit(".", 1)
            try:
                mod = model.get_submodule(path)
            except AttributeError:
                raise KeyError(f"checkpoint tensor {n} has no module in the model") from None
            k = math.prod(shapes[n])
            if current(mod, attr).numel() != k:
                raise ValueError(f"{n}: {current(mod, attr).numel()} elements in the model, {k} in the checkpoint")
            self.tensors.append((n, mod, attr, off, k))
            off += k
        self.flat = torch.empty(off, dtype=torch.bfloat16, device=device)
        self.manifest = [{"name": n, "offset": o * 2, "bytes": k * 2} for n, _, _, o, k in self.tensors]
        self._open_ipc(device, server)

    def _init_fast(self, fast, names, shapes, device, server):
        """FastQwen3: frozen tensors copied in once (they never change);
        LoRA'd ones merged on every publish, W + s * B @ A in fp32 exactly as
        `current` does, straight into the buffer (one reused fp32 scratch)."""
        frozen, lora = fast.publish_plan()
        lora = {n: rest for n, *rest in lora}
        off, self.manifest, self.merge = 0, [], []
        offsets = {}
        for n in sorted(names):
            k = math.prod(shapes[n])
            offsets[n] = (off, k)
            self.manifest.append({"name": n, "offset": off * 2, "bytes": k * 2})
            off += k
        self.flat = torch.empty(off, dtype=torch.bfloat16, device=device)
        biggest = 0
        for n, (o, k) in offsets.items():
            if n in lora:
                w, b, a, sc = lora[n]
                assert w.numel() == k, n
                self.merge.append((self.flat[o:o + k].view(w.shape), w, b, a, sc))
                biggest = max(biggest, k)
            elif n in frozen:
                assert frozen[n].numel() == k, n
                self.flat[o:o + k].copy_(frozen[n].reshape(-1))
            else:
                raise KeyError(f"checkpoint tensor {n} has no counterpart in the fast model")
        self.scratch = torch.empty(biggest, dtype=torch.float32, device=device)
        self._open_ipc(device, server)

    def _open_ipc(self, device, server):
        # CUDA IPC handle of the allocation holding `flat`, and where it starts in it
        cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
        libcuda = ctypes.CDLL("libcuda.so.1")
        assert cudart.cudaSetDevice(torch.device(device).index) == 0
        base, size = ctypes.c_uint64(), ctypes.c_size_t()
        assert libcuda.cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(self.flat.data_ptr())) == 0
        handle = (ctypes.c_ubyte * 64)()
        assert cudart.cudaIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(base.value)) == 0
        self.ipc = {"handle": bytes(handle).hex(), "offset": self.flat.data_ptr() - base.value, "manifest": self.manifest}
        host, port = server.rsplit(":", 1)
        self.sock = socket.create_connection((host, int(port)), timeout=300)

    @torch.no_grad()
    def publish(self, version):
        t = time.time()
        if self.fast is not None:
            for dst, w, b, a, sc in self.merge:
                p = self.scratch[:dst.numel()].view(dst.shape)
                torch.mm(b, a, out=p)  # fp32, as current()'s b.float() @ a.float()
                torch.add(w, p, alpha=sc, out=dst)  # fp32 W + s * BA, rounded to bf16 once
        for _, mod, attr, off, k in self.tensors:
            self.flat[off:off + k].copy_(current(mod, attr).reshape(-1))  # -> bf16
        torch.cuda.synchronize(self.flat.device)
        pack_secs = time.time() - t
        r = call(self.sock, {"op": "update_weights", "version": version, **self.ipc})["updated"]
        # rusglang with RUSGLANG_STALE_KV=drop: KV tokens dropped as stale
        stale = sum(g.get("stale_sessions", 0) for g in r.get("per_gpu", []))
        return {"version": version, "pack_secs": pack_secs, "server_secs": r["secs"], "stale_kv_dropped": stale,
                "gib": self.flat.numel() * 2 / 2**30}


@torch.no_grad()
def current(mod, attr):
    """A module's current `attr` tensor as rusglang should serve it: the plain
    parameter, or for a LoRA layer its weight with the adapter merged in,
    W + scale * B @ A (the base weight itself stays frozen and untouched)."""
    if attr == "weight" and hasattr(mod, "lora_A") and "default" in mod.lora_A:
        a, b = mod.lora_A["default"].weight, mod.lora_B["default"].weight
        return mod.base_layer.weight.float() + mod.scaling["default"] * (b.float() @ a.float())
    return getattr(mod, attr).detach()


def load_groups(path):
    """Lotus rollouts -> {group: [trajectory, ...]}"""
    groups = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            groups.setdefault(r["group"], []).append(r)
    return groups


def advantages(group):
    """GRPO: reward minus the group mean, over the group's std."""
    rs = [t["episode"]["reward"] for t in group]
    mean = sum(rs) / len(rs)
    std = (sum((r - mean) ** 2 for r in rs) / len(rs)) ** 0.5
    return [(r - mean) / (std + 1e-4) for r in rs], std


def token_logprobs(model, ids, targets, positions, temperature, chunk):
    """log softmax(logits / T)[target] at `positions` only, the lm_head and
    log-softmax done `chunk` positions at a time (a full 152K-vocab logit
    matrix for a long trajectory would not fit) and recomputed in backward."""
    hidden = model.model(input_ids=ids[None]).last_hidden_state[0]
    out = []
    for i in range(0, len(positions), chunk):
        pos, tgt = positions[i:i + chunk], targets[i:i + chunk]

        def piece(h, pos=pos, tgt=tgt):
            logits = model.lm_head(h[pos]).float() / temperature
            return logits.gather(1, tgt[:, None])[:, 0] - torch.logsumexp(logits, dim=-1)

        out.append(checkpoint(piece, hidden, use_reentrant=False))
    return torch.cat(out)


def train_step(model, opt, batch, args, version):
    """One optimizer step on `batch`: [(trajectory, advantage)]."""
    device = args.device
    work = []
    for traj, adv in batch:
        toks, sampled, lps, vers = traj["tokens"], traj["sampled"], traj["logprobs"], traj["versions"]
        if len(toks) > args.max_seq:
            # (full fine-tuning) its activations would not fit next to the fp32
            # weights, grads and AdamW state: skip it (said here, never silently)
            print(json.dumps({"skipped_trajectory": [traj["group"], traj["sample"]], "tokens": len(toks)}), flush=True)
            continue
        # train on token i+1 (predicted at position i) if the policy sampled
        # it, under weights at most max_staleness versions old
        pos = [i for i in range(len(toks) - 1) if sampled[i + 1] and version - vers[i + 1] <= args.max_staleness]
        if pos:
            work.append((traj, adv, pos))
    n_tok = sum(len(p) for _, _, p in work)
    if n_tok == 0:
        return None
    stats = {"trajectories": len(work), "tokens": n_tok, "loss": 0.0, "ratio": 0.0, "clipped": 0.0,
             # which (group, sample) were trained on: the others were all too stale
             "trained": [[traj["group"], traj["sample"]] for traj, _, _ in work],
             "dropped_stale": len(batch) - len(work)}
    # on_*: tokens sampled by exactly the weights the trainer has now: their
    # ratio should be 1, so any gap is rusglang vs. trainer numerics, not lag
    t = time.time()
    params = model.parameters() if args.fast else [q for q in model.parameters() if q.requires_grad]
    if args.fast and all(adv == 0 for _, adv, _ in work):
        # every advantage is 0, so the loss and its gradient are exactly 0:
        # skip the forward/backward but still take the (zero-gradient) AdamW
        # step -- its moments decay and the weights move just as the
        # baseline's would -- and publish a new version
        for q in params:
            q.grad = torch.zeros_like(q)
        stats.update({"zero_advantage_skipped": True, "ratio": None, "clipped": None})
        on_n, on_diff, on_clip = 0, 0.0, 0.0
        stats["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.refresh()
        torch.cuda.synchronize(device)
        stats["on_policy_tokens"] = 0
        stats["on_policy_mean_abs_logprob_diff"] = stats["on_policy_clipped"] = None
        stats["train_secs"] = time.time() - t
        return stats
    if not args.fast:
        model.train()
    oom = False
    try:
        acc = _accumulate_fast if args.fast else _accumulate
        on_n, on_diff, on_clip = acc(model, work, stats, args, version, n_tok, device)
    except torch.OutOfMemoryError:
        oom = True  # handled below: here the traceback still holds the activations
    if oom:
        # a trajectory too long for the memory left next to rusglang: a partial
        # backward may have added to some gradients, so the whole step is
        # dropped (no update) rather than trained on a corrupt gradient
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        print(json.dumps({"oom_skipped_step": stats["trained"], "max_tokens": max(len(tr["tokens"]) for tr, _, _ in work)}), flush=True)
        return None
    stats["on_policy_tokens"] = on_n
    stats["on_policy_mean_abs_logprob_diff"] = on_diff / on_n if on_n else None
    stats["on_policy_clipped"] = on_clip / on_n if on_n else None
    stats["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
    opt.step()
    opt.zero_grad(set_to_none=True)
    if args.fast:
        model.refresh()  # bf16 compute copies of the new adapters
    torch.cuda.synchronize(device)
    stats["train_secs"] = time.time() - t
    return stats


def _accumulate_fast(fast, work, stats, args, version, n_tok, device):
    """_accumulate on FastQwen3: trajectories packed into varlen batches of
    up to --max-pack-tokens tokens; the same per-token loss, the same
    normalization (token mean over the whole step), gradients add up."""
    on_n, on_diff, on_clip = 0, 0.0, 0.0
    for pack in fast.packs([(len(traj["tokens"]) - 1, w) for w in work for traj in [w[0]]]):
        ids, positions, spans, idx, tgt, beh, advs, on = [], [], [], [], [], [], [], []
        start = 0
        for traj, adv, pos in pack:
            toks = traj["tokens"]
            n = len(toks) - 1
            ids.extend(toks[:-1])
            positions.extend(range(n))
            spans.append((start, start + n))
            idx.extend(start + i for i in pos)
            tgt.extend(toks[i + 1] for i in pos)
            beh.extend(traj["logprobs"][i + 1] for i in pos)
            advs.extend([adv] * len(pos))
            on.extend(traj["versions"][i + 1] == version for i in pos)
            start += n
        t = lambda v, dt=None: torch.tensor(v, device=device, dtype=dt)
        new = fast.logprobs(t(ids), t(positions), spans, t(idx), t(tgt), args.temperature)
        behavior, adv, on = t(beh), t(advs, torch.float32), t(on)
        ratio = torch.exp(new - behavior)
        clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
        loss = -torch.min(ratio * adv, clipped * adv).sum() / n_tok
        loss.backward()
        stats["loss"] += loss.item()
        stats["ratio"] += ratio.detach().sum().item() / n_tok
        was_clipped = (ratio - clipped).abs() > 1e-6
        stats["clipped"] += was_clipped.float().sum().item() / n_tok
        on_n += int(on.sum().item())
        on_diff += (new - behavior).detach().abs()[on].sum().item()
        on_clip += was_clipped[on].float().sum().item()
    return on_n, on_diff, on_clip


def _accumulate(model, work, stats, args, version, n_tok, device):
    """forward + backward over every trajectory of a step (gradients add up)"""
    on_n, on_diff, on_clip = 0, 0.0, 0.0
    for traj, adv, pos in work:
        toks = torch.tensor(traj["tokens"], device=device)
        p = torch.tensor(pos, device=device)
        behavior = torch.tensor([traj["logprobs"][i + 1] for i in pos], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            new = token_logprobs(model, toks[:-1], toks[p + 1], p, args.temperature, args.chunk)
        ratio = torch.exp(new - behavior)
        clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
        loss = -torch.min(ratio * adv, clipped * adv).sum() / n_tok  # token mean over the batch
        loss.backward()
        stats["loss"] += loss.item()
        stats["ratio"] += ratio.detach().sum().item() / n_tok
        was_clipped = (ratio - clipped).abs() > 1e-6
        stats["clipped"] += was_clipped.float().sum().item() / n_tok
        on = torch.tensor([traj["versions"][i + 1] == version for i in pos], device=device)
        on_n += int(on.sum().item())
        on_diff += (new - behavior).detach().abs()[on].sum().item()
        on_clip += was_clipped[on].float().sum().item()
    return on_n, on_diff, on_clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--server", default="127.0.0.1:7000")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=1)
    # GRPO's smallest update: one whole group (its advantages need every
    # sample's reward). 1 = stream: a step per group, as soon as it completes
    ap.add_argument("--groups-per-step", type=int, default=1)
    ap.add_argument("--lr", type=float, help="default: 1e-5 with LoRA, 1e-6 full fine-tuning")
    ap.add_argument("--lora-rank", type=int, default=0,
                    help="> 0: train LoRA adapters of this rank on every attention and MLP projection (base weights "
                         "frozen in bf16); every publish merges them in, so rusglang just gets new weights")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--temperature", type=float, default=0.6, help="what the rollouts were sampled at")
    ap.add_argument("--max-staleness", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=2048, help="positions per lm_head chunk")
    ap.add_argument("--max-seq", type=int, default=None,
                    help="longer trajectories are skipped. Default: 32768 for full fine-tuning (fp32 weights + grads "
                         "+ AdamW, ~64 GB for 4B, leave an 80 GB GPU room for about this much), none with LoRA")
    ap.add_argument("--start-version", type=int, default=0, help="the version rusglang is serving now")
    ap.add_argument("--follow", action="store_true", help="async: train on the rollouts file as it grows")
    ap.add_argument("--done-file", help="--follow: stop once this exists and no whole batch is left")
    ap.add_argument("--fast", action="store_true",
                    help="LoRA only: FastQwen3 (model.py) -- packed varlen batches, fused kernels, selective "
                         "checkpointing, fused publish merge, zero-advantage steps skip the forward/backward")
    ap.add_argument("--save-attn-gib", type=float, default=4.0, help="--fast: attention outputs kept, not recomputed")
    ap.add_argument("--max-pack-tokens", type=int, default=65536, help="--fast: tokens per packed micro-batch")
    ap.add_argument("--group-size", type=int, default=8, help="G, for rollouts that don't say")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    if args.lr is None:
        args.lr = 1e-5 if args.lora_rank > 0 else 1e-6
    if args.max_seq is None:
        args.max_seq = 10**9 if args.lora_rank > 0 else 32768
    t = time.time()
    if args.lora_rank > 0:
        from peft import LoraConfig, get_peft_model

        # frozen base in bf16 (8 GB for 4B); adapters in fp32 so small updates
        # are not rounded away; compute in bf16 (autocast)
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        cfg = LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.0, target_modules=targets)
        model = get_peft_model(base, cfg).get_base_model()  # the same model, adapters inside
        for q in model.parameters():
            if q.requires_grad:
                q.data = q.data.float()
        model.enable_input_require_grads()  # checkpointing with a frozen embedding
    else:
        # fp32 master weights (bf16 rounding would swallow 1e-6 updates); compute in bf16
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(args.device)
    n_params = sum(q.numel() for q in model.parameters())
    if args.fast:
        assert args.lora_rank > 0, "--fast is LoRA only"
        from model import FastQwen3

        model = FastQwen3(model, args.save_attn_gib, args.max_pack_tokens)
        trainable = model.parameters()
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        trainable = [q for q in model.parameters() if q.requires_grad]
    # fused: one kernel per step, no per-parameter temporaries
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=True)
    pub = Publisher(model, args.model, args.device, args.server, fast=model if args.fast else None)
    print(json.dumps({"loaded_secs": time.time() - t, "params": n_params, "fast": args.fast,
                      "trainable": sum(q.numel() for q in trainable), "lora_rank": args.lora_rank,
                      "lr": args.lr, "publish_gib": pub.flat.numel() * 2 / 2**30}), flush=True)

    if args.follow:
        return follow(model, opt, pub, args)

    groups = load_groups(args.rollouts)
    useful = [(gi, g) for gi, g in groups.items() if advantages(g)[1] > 0]  # mixed rewards only
    print(json.dumps({"groups": len(groups), "with_signal": len(useful)}), flush=True)
    version = args.start_version
    for step in range(args.steps):
        random.shuffle(useful)
        picked = useful[: args.groups_per_step] or list(groups.items())[: args.groups_per_step]
        batch = [(traj, a) for _, g in picked for traj, a in zip(g, advantages(g)[0])]
        stats = train_step(model, opt, batch, args, version)
        if stats is None:
            print(json.dumps({"step": step, "skipped": "no trainable tokens"}), flush=True)
            continue
        version += 1
        stats.update(pub.publish(version))
        stats["step"] = step
        print(json.dumps(stats), flush=True)


def follow(model, opt, pub, args):
    """The async RL loop's trainer: tail the rollouts file while the rollout
    keeps writing it, train as soon as --groups-per-step whole groups are in,
    publish, repeat -- the rollout never waits for the trainer, its tokens
    say which version sampled them, and tokens more than --max-staleness
    versions behind are left out.

    Every trained trajectory's experience -> weights latency is logged: from
    its start (the rollout's first request) to the moment the version trained
    on it is live in rusglang, split into rollout (start -> end), queue
    (end -> training starts), train and publish."""
    version, step, offset = args.start_version, 0, 0
    pending, ready = {}, []  # group -> its trajectories so far; whole groups, oldest first
    rollouts_done = False
    while step < args.steps:
        # new complete lines only (the rollout may be mid-line)
        with open(args.rollouts, encoding="utf-8") as f:
            f.seek(offset)
            chunk = f.read()
        end = chunk.rfind("\n") + 1
        offset += len(chunk[:end].encode("utf-8"))
        for line in chunk[:end].splitlines():
            r = json.loads(line)
            g = pending.setdefault(r["group"], [])
            g.append(r)
            if len(g) == r.get("g", args.group_size):
                ready.append(pending.pop(r["group"]))
        if len(ready) < args.groups_per_step:
            if rollouts_done:
                break
            rollouts_done = args.done_file is not None and os.path.exists(args.done_file)  # one more read after it
            time.sleep(0.5)
            continue
        picked, ready = ready[: args.groups_per_step], ready[args.groups_per_step:]
        batch = [(traj, a) for g in picked for traj, a in zip(g, advantages(g)[0])]
        t_train = time.time()
        stats = train_step(model, opt, batch, args, version)
        if stats is None:
            print(json.dumps({"step": step, "skipped": "no trainable tokens (all too stale?)"}), flush=True)
            continue
        version += 1
        stats.update(pub.publish(version))
        live = time.time()
        stats["step"] = step
        # wall clock, for the benchmark's one-clock time breakdown and for
        # verifier done (t_end) -> first token sampled by these weights
        stats["t_train"], stats["t_live"] = t_train, live
        stats["signal_groups"] = sum(advantages(g)[1] > 0 for g in picked)
        stats["latency"] = [
            {"group": t["group"], "sample": t["sample"], "t_end": t["t_end"],
             "experience_to_weights": live - t["t_start"],
             "rollout": t["t_end"] - t["t_start"], "queue": t_train - t["t_end"],
             "train": stats["train_secs"], "publish": live - t_train - stats["train_secs"]}
            for g in picked for t in g if "t_start" in t and [t["group"], t["sample"]] in stats["trained"]
        ]
        print(json.dumps(stats), flush=True)
        step += 1


if __name__ == "__main__":
    main()