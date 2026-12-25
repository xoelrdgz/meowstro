"""Training pipeline for MusicTransformer on MAESTRO v3.0.0 tokens."""

from __future__ import annotations

import argparse
import contextlib
import csv
import inspect
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import MusicTransformer, TransformerConfig
from synth import render_notes_to_mp3
from tokenizer import (
    BOS_ID,
    MAX_PITCH,
    MIN_PITCH,
    NOTE_OFF_OFFSET,
    NOTE_ON_OFFSET,
    NUM_PITCHES,
    TIME_SHIFT_OFFSET,
    VOCAB_SIZE,
    midi_to_notes,
    notes_to_midi,
    notes_to_tokens,
    tokens_to_notes,
)


def find_piece_spans(arr: np.ndarray, ctx_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (starts, valid_start_counts, probs) for pieces with length >= ctx_len + 1."""
    bos_positions = np.flatnonzero(arr == BOS_ID)
    if bos_positions.size == 0:
        raise ValueError("No BOS_ID tokens found in token array")
    ends = np.empty_like(bos_positions)
    ends[:-1] = bos_positions[1:]
    ends[-1] = arr.size
    lengths = ends - bos_positions
    valid = np.maximum(0, lengths - ctx_len)
    keep = valid > 0
    if not np.any(keep):
        raise ValueError(f"No pieces long enough for ctx_len={ctx_len}")
    starts = bos_positions[keep]
    valid = valid[keep]
    probs = valid.astype(np.float64) / float(valid.sum())
    return starts, valid, probs


def transpose_window(
    seq: np.ndarray,
    rng: np.random.Generator,
    max_semitones: int = 5,
) -> np.ndarray:
    """Safely transpose all NOTE_ON/NOTE_OFF tokens in a window by a single shift in [-max, +max]."""
    if max_semitones <= 0:
        return seq
    mask = (seq >= NOTE_ON_OFFSET) & (seq < TIME_SHIFT_OFFSET)
    if not np.any(mask):
        return seq
    pitches = (seq[mask].astype(np.int32) - NOTE_ON_OFFSET) % NUM_PITCHES + MIN_PITCH
    lo = max(-max_semitones, MIN_PITCH - int(pitches.min()))
    hi = min(max_semitones, MAX_PITCH - int(pitches.max()))
    if lo > hi:
        return seq
    shift = int(rng.integers(lo, hi + 1))
    if shift == 0:
        return seq
    out = seq.copy()
    out[mask] = (out[mask].astype(np.int32) + shift).astype(seq.dtype)
    return out


class PieceSampler:
    """Samples fixed-length (ctx_len + 1) windows strictly inside individual pieces."""

    def __init__(
        self,
        arr: np.ndarray,
        ctx_len: int,
        bos_start_prob: float = 0.05,
        max_transpose: int = 0,
        seed: int = 42,
    ) -> None:
        self.arr = arr
        self.ctx_len = ctx_len
        self.bos_start_prob = bos_start_prob
        self.max_transpose = max_transpose
        self.rng = np.random.default_rng(seed)
        self.starts, self.valid_counts, self.probs = find_piece_spans(arr, ctx_len)
        self.cdf = np.cumsum(self.probs)
        self.cdf[-1] = 1.0

    def sample_window(self) -> np.ndarray:
        idx = int(np.searchsorted(self.cdf, self.rng.random(), side="right"))
        idx = min(idx, len(self.starts) - 1)
        start = int(self.starts[idx])
        valid = int(self.valid_counts[idx])
        if self.bos_start_prob > 0.0 and self.rng.random() < self.bos_start_prob:
            offset = 0
        else:
            offset = int(self.rng.integers(0, valid))
        pos = start + offset
        win = self.arr[pos : pos + self.ctx_len + 1]
        if self.max_transpose > 0:
            win = transpose_window(win, self.rng, max_semitones=self.max_transpose)
        return win

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        batch = np.stack([self.sample_window() for _ in range(batch_size)], axis=0).astype(np.int64)
        t = torch.from_numpy(batch).to(device)
        return t[:, :-1], t[:, 1:]


def build_fixed_val_batches(
    val_arr: np.ndarray,
    ctx_len: int,
    batch_size: int,
    num_batches: int,
    seed: int = 12345,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build a deterministic list of validation batches with no transposition."""
    sampler = PieceSampler(val_arr, ctx_len=ctx_len, bos_start_prob=0.05, max_transpose=0, seed=seed)
    cpu = torch.device("cpu")
    return [sampler.sample_batch(batch_size, cpu) for _ in range(num_batches)]


def configure_optimizer(
    model: MusicTransformer,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    device: torch.device | None = None,
) -> torch.optim.AdamW:
    """AdamW with weight decay only on 2D+ non-embedding/lm_head parameters."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() >= 2 and "tok_emb" not in name and "lm_head" not in name:
            decay.append(p)
        else:
            no_decay.append(p)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if device is None:
        device = next(model.parameters()).device
    use_fused = (
        device.type == "cuda"
        and "fused" in inspect.signature(torch.optim.AdamW).parameters
    )
    extra_kwargs = {"fused": True} if use_fused else {}
    return torch.optim.AdamW(groups, lr=lr, betas=betas, **extra_kwargs)


def get_lr(step: int, max_steps: int, max_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay down to min_lr_ratio * max_lr."""
    min_lr = max_lr * min_lr_ratio
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if max_steps <= warmup_steps:
        return max_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def resolve_device(device_arg: str) -> torch.device:
    """Resolve --device {auto,cuda,cpu} and enable TF32 when running on CUDA."""
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    elif device_arg == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device: {device_arg}")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def resolve_amp(amp_arg: str, device: torch.device) -> tuple[str, torch.dtype | None, bool]:
    """Return (amp_mode, autocast_dtype, use_grad_scaler)."""
    if device.type != "cuda":
        if amp_arg in ("bf16", "fp16"):
            print(f"[warn] --amp {amp_arg} ignored on CPU; using off.", flush=True)
        return "off", None, False
    if amp_arg == "off":
        return "off", None, False
    if amp_arg == "auto":
        if torch.cuda.is_bf16_supported():
            return "bf16", torch.bfloat16, False
        return "fp16", torch.float16, True
    if amp_arg == "bf16":
        return "bf16", torch.bfloat16, False
    if amp_arg == "fp16":
        return "fp16", torch.float16, True
    raise ValueError(f"Unsupported amp mode: {amp_arg}")


def autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None) -> contextlib.AbstractContextManager:
    if amp_dtype is not None:
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
    return contextlib.nullcontext()


def unwrap_model(model: torch.nn.Module) -> MusicTransformer:
    """Return the underlying MusicTransformer if wrapped by torch.compile."""
    return model._orig_mod if hasattr(model, "_orig_mod") else model  # type: ignore[return-value]


def strip_orig_mod_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip torch.compile's '_orig_mod.' prefix from state_dict keys if present."""
    prefix = "_orig_mod."
    return {
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


def format_eta(seconds: float) -> str:
    """Format remaining seconds as MM:SS or HH:MM:SS."""
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Evaluate exact mean cross-entropy, perplexity, and NOTE_ON-only cross-entropy."""
    was_training = model.training
    model.eval()
    try:
        total_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        total_tokens = 0
        note_on_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        note_on_tokens = torch.zeros((), device=device, dtype=torch.long)

        for x, y in val_batches:
            x = x.to(device)
            y = y.to(device)
            with autocast_ctx(device, amp_dtype):
                logits, _, _ = model(x)
            flat_logits = logits.reshape(-1, logits.size(-1)).float()
            flat_y = y.reshape(-1)
            per_tok = F.cross_entropy(flat_logits, flat_y, reduction="none")
            total_loss_sum = total_loss_sum + per_tok.sum().double()
            total_tokens += int(flat_y.numel())

            mask = (flat_y >= NOTE_ON_OFFSET) & (flat_y < NOTE_OFF_OFFSET)
            note_on_loss_sum = note_on_loss_sum + per_tok.masked_fill(~mask, 0.0).sum().double()
            note_on_tokens = note_on_tokens + mask.sum()

        total_loss_val, note_on_loss_val, note_on_tok_val = (
            torch.stack([total_loss_sum, note_on_loss_sum, note_on_tokens.double()]).cpu().tolist()
        )
        val_loss = total_loss_val / max(1, total_tokens)
        val_ppl = math.exp(min(val_loss, 20.0))
        val_note_on_loss = note_on_loss_val / note_on_tok_val if note_on_tok_val > 0 else float("nan")
        return {
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "val_note_on_loss": val_note_on_loss,
        }
    finally:
        model.train(was_training)


def save_sample_artifacts(tokens: list[int], stem_path: Path, render_mp3: bool = True) -> None:
    """Save generated tokens as .npy, .mid, and optionally .mp3."""
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(tokens, dtype=np.uint16)
    base = str(stem_path)
    np.save(f"{base}.npy", arr)
    notes = tokens_to_notes(tokens)
    notes_to_midi(notes, Path(f"{base}.mid"))
    if not render_mp3:
        return
    if not notes:
        print(f"[warn] Sample {stem_path.name} decoded to 0 notes; skipping MP3.", flush=True)
        return
    if shutil.which("ffmpeg") is None:
        print(
            f"[warn] ffmpeg not found; skipping MP3 for {stem_path.name} (kept .npy and .mid).",
            flush=True,
        )
        return
    try:
        render_notes_to_mp3(notes, Path(f"{base}.mp3"))
    except (FileNotFoundError, subprocess.CalledProcessError, OSError, ValueError) as exc:
        print(
            f"[warn] Failed to render MP3 for {stem_path.name} ({exc}); kept .npy and .mid.",
            flush=True,
        )


def load_continuation_prompt(
    maestro_dir: Path,
    val_arr: np.ndarray,
    prompt_len: int = 128,
    prompt_file: Path | None = None,
) -> tuple[list[int], dict[str, str | int]]:
    """Load prompt from --prompt-file, Chopin Etude Op. 10 No. 12 (test split), or validation fallback."""
    if prompt_file is not None:
        if not prompt_file.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
        arr = np.load(prompt_file)
        toks = [int(t) for t in arr[:prompt_len]]
        return toks, {
            "source": "prompt_file",
            "path": str(prompt_file),
            "prompt_len": len(toks),
        }

    csv_path = maestro_dir / "maestro-v3.0.0.csv"
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (
                    row.get("split") == "test"
                    and "Chopin" in row.get("canonical_composer", "")
                    and "10" in row.get("canonical_title", "")
                    and "12" in row.get("canonical_title", "")
                ):
                    midi_path = maestro_dir / row["midi_filename"]
                    if midi_path.exists():
                        notes = midi_to_notes(midi_path)
                        toks = notes_to_tokens(notes)[:prompt_len]
                        return toks, {
                            "source": "maestro_test",
                            "composer": row["canonical_composer"],
                            "title": row["canonical_title"],
                            "midi_filename": row["midi_filename"],
                            "prompt_len": len(toks),
                        }

    bos_positions = np.flatnonzero(val_arr == BOS_ID)
    start = int(bos_positions[0]) if bos_positions.size > 0 else 0
    toks = [int(t) for t in val_arr[start : start + prompt_len]]
    return toks, {
        "source": "validation_fallback",
        "start_index": start,
        "prompt_len": len(toks),
    }


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
    cfg: TransformerConfig,
    args: argparse.Namespace,
    scaler: torch.amp.GradScaler | None = None,
    include_optimizer: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model)
    payload: dict[str, object] = {
        "model": strip_orig_mod_prefix(raw_model.state_dict()),
        "step": step,
        "best_val_loss": best_val_loss,
        "cfg": asdict(cfg),
        "args": vars(args),
    }
    if include_optimizer:
        payload["optimizer"] = optimizer.state_dict()
        if scaler is not None and scaler.is_enabled():
            payload["scaler"] = scaler.state_dict()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def compute_milestones(max_steps: int, spec: str | None) -> dict[int, str]:
    """Return mapping step -> label for checkpoint snapshots and sample generation."""
    if spec:
        milestones: dict[int, str] = {}
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            s = int(part)
            if 0 <= s <= max_steps:
                if s == 0:
                    milestones[s] = "init"
                elif s == max_steps:
                    milestones[s] = "final"
                else:
                    milestones[s] = f"m{s}"
        milestones.setdefault(max_steps, "final")
        return milestones

    milestones = {0: "init"}
    early = max(1, int(round(0.10 * max_steps)))
    mid = max(1, int(round(0.50 * max_steps)))
    if early < max_steps:
        milestones.setdefault(early, "early")
    if mid < max_steps:
        milestones.setdefault(mid, "mid")
    milestones[max_steps] = "final"
    return milestones


def append_history(out_dir: Path, history: list[dict[str, object]], record: dict[str, object]) -> None:
    history.append(record)
    jsonl_path = out_dir / "history.jsonl"
    json_path = out_dir / "history.json"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    json_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def run_milestone(
    step: int,
    label: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_loss: float,
    cfg: TransformerConfig,
    args: argparse.Namespace,
    out_dir: Path,
    val_arr: np.ndarray,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    ckpt_dir = out_dir / "checkpoints"
    samples_dir = out_dir / "samples"
    save_checkpoint(
        ckpt_dir / f"step_{step}.pt",
        model,
        optimizer,
        step,
        best_val_loss,
        cfg,
        args,
        scaler=scaler,
        include_optimizer=False,
    )

    raw_model = unwrap_model(model)
    render_mp3 = not args.no_mp3
    prompt_file = Path(args.prompt_file) if args.prompt_file else None

    t0 = time.perf_counter()
    print(f"[milestone step={step} ({label})] generating samples...", flush=True)
    main_toks = raw_model.generate(
        [BOS_ID],
        max_new_tokens=args.sample_tokens,
        temperature=0.95,
        top_p=0.92,
        seed=args.sample_seed,
    )
    save_sample_artifacts(main_toks, samples_dir / f"step_{step}_{label}", render_mp3=render_mp3)

    if label == "final":
        for temp in (0.7, 0.95, 1.3):
            if abs(temp - 0.95) < 1e-9:
                toks = main_toks
            else:
                toks = raw_model.generate(
                    [BOS_ID],
                    max_new_tokens=args.sample_tokens,
                    temperature=temp,
                    top_p=0.92,
                    seed=args.sample_seed,
                )
            save_sample_artifacts(toks, samples_dir / f"final_T{temp:g}", render_mp3=render_mp3)

        prompt_toks, prompt_meta = load_continuation_prompt(
            Path(args.maestro_dir),
            val_arr,
            prompt_len=args.prompt_len,
            prompt_file=prompt_file,
        )
        cont_toks = raw_model.generate(
            prompt_toks,
            max_new_tokens=args.sample_tokens,
            temperature=0.95,
            top_p=0.92,
            seed=args.sample_seed,
        )
        save_sample_artifacts(cont_toks, samples_dir / "final_continuation", render_mp3=render_mp3)
        (samples_dir / "final_prompt_meta.json").write_text(
            json.dumps(prompt_meta, indent=2), encoding="utf-8"
        )
    print(f"[milestone step={step} ({label})] done in {time.perf_counter() - t0:.2f}s", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MusicTransformer on MAESTRO tokens")
    p.add_argument("--data-dir", type=str, default="data/tokens")
    p.add_argument("--maestro-dir", type=str, default="data/maestro-v3.0.0")
    p.add_argument("--out-dir", type=str, default="out/run")
    p.add_argument("--resume", type=str, default=None)

    # Model config
    p.add_argument("--ctx-len", type=int, default=256)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.08)

    # Training config
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--bos-start-prob", type=float, default=0.05)
    p.add_argument("--max-transpose", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--device", type=str, choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--amp", type=str, choices=("auto", "bf16", "fp16", "off"), default="auto")
    p.add_argument("--compile", action="store_true")

    # Eval / logging / sampling
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--milestones", type=str, default=None)
    p.add_argument("--sample-tokens", type=int, default=512)
    p.add_argument("--sample-seed", type=int, default=42)
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--prompt-file", type=str, default=None)
    p.add_argument("--no-mp3", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = resolve_device(args.device)
    amp_mode, amp_dtype, use_scaler = resolve_amp(args.amp, device)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if (device.type == "cuda" and use_scaler) else None

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_arr = np.load(data_dir / "train.npy")
    val_arr = np.load(data_dir / "validation.npy")

    history: list[dict[str, object]] = []
    history_json = out_dir / "history.json"
    if args.resume and history_json.exists():
        history = json.loads(history_json.read_text(encoding="utf-8"))

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        cfg = TransformerConfig(**ckpt["cfg"])
    else:
        cfg = TransformerConfig(
            vocab_size=VOCAB_SIZE,
            ctx_len=args.ctx_len,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
        )

    raw_model = MusicTransformer(cfg).to(device)
    optimizer = configure_optimizer(raw_model, lr=args.lr, weight_decay=args.weight_decay, device=device)

    start_step = 0
    best_val_loss = float("inf")
    if ckpt is not None:
        raw_model.load_state_dict(strip_orig_mod_prefix(ckpt["model"]))
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and scaler.is_enabled() and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(
            f"Resumed from {args.resume} at step {start_step} "
            f"(best_val_loss={best_val_loss:.4f})",
            flush=True,
        )

    model: torch.nn.Module = raw_model
    if args.compile:
        print("Compiling model with torch.compile()...", flush=True)
        model = torch.compile(raw_model)

    print(
        f"Model: {raw_model.num_parameters():,} params | cfg={asdict(cfg)} | "
        f"device={device} | amp={amp_mode} | compile={args.compile} | "
        f"scaler={scaler is not None} | threads={torch.get_num_threads()} | "
        f"batch={args.batch_size}x{args.grad_accum} | max_steps={args.max_steps}",
        flush=True,
    )

    train_sampler = PieceSampler(
        train_arr,
        ctx_len=cfg.ctx_len,
        bos_start_prob=args.bos_start_prob,
        max_transpose=args.max_transpose,
        seed=args.seed + start_step,
    )
    val_batches = build_fixed_val_batches(
        val_arr,
        ctx_len=cfg.ctx_len,
        batch_size=args.batch_size,
        num_batches=args.eval_batches,
        seed=12345,
    )

    warmup_steps = max(1, int(round(args.warmup_frac * args.max_steps)))
    milestones = compute_milestones(args.max_steps, args.milestones)
    t_start = time.perf_counter()

    # Step 0 evaluation and milestone on fresh runs
    if start_step == 0:
        metrics = evaluate(model, val_batches, device, amp_dtype=amp_dtype)
        best_val_loss = metrics["val_loss"]
        record: dict[str, object] = {
            "type": "eval",
            "step": 0,
            "lr": 0.0,
            "tokens_seen": 0,
            "elapsed_s": time.perf_counter() - t_start,
            **metrics,
        }
        append_history(out_dir, history, record)
        print(
            f"step    0 | val_loss={metrics['val_loss']:.4f} | "
            f"val_ppl={metrics['val_ppl']:.2f} | "
            f"val_note_on={metrics['val_note_on_loss']:.4f}",
            flush=True,
        )
        save_checkpoint(ckpt_dir / "best.pt", model, optimizer, 0, best_val_loss, cfg, args, scaler=scaler)
        save_checkpoint(ckpt_dir / "last.pt", model, optimizer, 0, best_val_loss, cfg, args, scaler=scaler)
        if 0 in milestones:
            run_milestone(0, milestones[0], model, optimizer, best_val_loss, cfg, args, out_dir, val_arr, scaler=scaler)

    model.train()
    tokens_per_step = args.batch_size * args.grad_accum * cfg.ctx_len
    win_t0 = time.perf_counter()
    win_steps = 0

    for step in range(start_step + 1, args.max_steps + 1):
        lr = get_lr(step - 1, args.max_steps, args.lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(args.grad_accum):
            x, y = train_sampler.sample_batch(args.batch_size, device)
            with autocast_ctx(device, amp_dtype):
                _, loss, _ = model(x, targets=y)
            assert loss is not None
            scaled = loss / float(args.grad_accum)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            loss_accum = loss_accum + scaled.detach().float()

        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            optimizer.step()

        win_steps += 1
        do_log = (step % args.log_every == 0) or (step == args.max_steps)
        do_eval = (step % args.eval_every == 0) or (step == args.max_steps) or (step in milestones)

        if do_log or do_eval:
            if device.type == "cuda":
                torch.cuda.synchronize()
            loss_val = float(loss_accum.item())
            sec_per_step = (time.perf_counter() - win_t0) / max(1, win_steps)
            tok_s = tokens_per_step / max(sec_per_step, 1e-9)
            tokens_seen = step * tokens_per_step
            tokens_seen_m = tokens_seen / 1e6
            eta_s = (args.max_steps - step) * sec_per_step

            if do_log and not do_eval:
                print(
                    f"step {step:4d} | train_loss={loss_val:.4f} | lr={lr:.2e} | "
                    f"{sec_per_step:.3f}s/step | {tok_s:,.0f} tok/s | "
                    f"tok={tokens_seen_m:.2f}M | eta={format_eta(eta_s)}",
                    flush=True,
                )

            if do_eval:
                metrics = evaluate(model, val_batches, device, amp_dtype=amp_dtype)
                is_best = metrics["val_loss"] < best_val_loss
                if is_best:
                    best_val_loss = metrics["val_loss"]
                    save_checkpoint(ckpt_dir / "best.pt", model, optimizer, step, best_val_loss, cfg, args, scaler=scaler)
                save_checkpoint(ckpt_dir / "last.pt", model, optimizer, step, best_val_loss, cfg, args, scaler=scaler)

                record = {
                    "type": "eval",
                    "step": step,
                    "train_loss": loss_val,
                    "lr": lr,
                    "sec_per_step": sec_per_step,
                    "tok_per_s": tok_s,
                    "tokens_seen": tokens_seen,
                    "eta_s": eta_s,
                    "elapsed_s": time.perf_counter() - t_start,
                    **metrics,
                }
                append_history(out_dir, history, record)
                best_tag = " *" if is_best else ""
                print(
                    f"step {step:4d} | train={loss_val:.4f} | val={metrics['val_loss']:.4f} | "
                    f"ppl={metrics['val_ppl']:.2f} | note_on={metrics['val_note_on_loss']:.4f} | "
                    f"lr={lr:.2e} | {sec_per_step:.3f}s/step | {tok_s:,.0f} tok/s | "
                    f"tok={tokens_seen_m:.2f}M | eta={format_eta(eta_s)}{best_tag}",
                    flush=True,
                )

            if step in milestones:
                run_milestone(
                    step,
                    milestones[step],
                    model,
                    optimizer,
                    best_val_loss,
                    cfg,
                    args,
                    out_dir,
                    val_arr,
                    scaler=scaler,
                )

            win_t0 = time.perf_counter()
            win_steps = 0

    print(f"Training complete at step {args.max_steps}. Best val_loss={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
