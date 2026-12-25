#!/usr/bin/env python3
"""Automate atomic MAESTRO Transformer training on Google Colab Pro GPU.

Steps:
  1. Bundle code and token files into /tmp/maestro_bundle.tar (uncompressed).
  2. Allocate a Colab GPU session with fallback (default: A100,L4,T4) and
     select AMP explicitly (bf16 for A100/L4, fp16 for T4).
  3. Upload bundle, extract in /content/maestro/, inspect GPU/PyTorch, ensure mido.
  4. Run train.py synchronously with live stdout streaming and remote train.log.
  5. Pack /content/maestro/out/run_gpu (excluding checkpoints/last.pt) into
     /content/run_gpu.tar, download to /tmp/run_gpu.tar, extract locally, and
     copy train.log to out/run_gpu.log.
  6. Always stop the Colab session in finally and print sessions + usage.
  7. After VM shutdown, decode samples/*.npy and render MP3s locally.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

from synth import render_notes_to_mp3
from tokenizer import tokens_to_notes

REPO_ROOT = Path(__file__).resolve().parent
LOCAL_BUNDLE_PATH = Path("/tmp/maestro_bundle.tar")
REMOTE_BUNDLE_PATH = "/content/maestro_bundle.tar"
REMOTE_WORKDIR = "/content/maestro"
REMOTE_OUT_DIR = f"{REMOTE_WORKDIR}/out/run_gpu"
REMOTE_RESULT_TAR = "/content/run_gpu.tar"
LOCAL_RESULT_TAR = Path("/tmp/run_gpu.tar")

BUNDLE_FILES = (
    "model.py",
    "tokenizer.py",
    "synth.py",
    "train.py",
    "data/tokens/train.npy",
    "data/tokens/validation.npy",
    "data/tokens/prompt_chopin.npy",
)

GPU_AMP_MAP = {
    "A100": "bf16",
    "L4": "bf16",
    "T4": "fp16",
}


def resolve_colab_bin() -> str:
    colab_bin = shutil.which("colab")
    if colab_bin is None:
        raise FileNotFoundError("Could not find 'colab' CLI in PATH.")
    return colab_bin


def build_bundle(repo_root: Path = REPO_ROOT, bundle_path: Path = LOCAL_BUNDLE_PATH) -> Path:
    """Create an uncompressed tar bundle containing scripts and token arrays."""
    missing = [rel for rel in BUNDLE_FILES if not (repo_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required files for bundle: {', '.join(missing)}")

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, mode="w") as tf:
        for rel in BUNDLE_FILES:
            tf.add(repo_root / rel, arcname=rel)

    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"[bundle] Created {bundle_path} ({size_mb:.2f} MiB, {len(BUNDLE_FILES)} files)", flush=True)
    return bundle_path


def parse_gpu_list(raw: str) -> list[str]:
    gpus = [item.strip().upper() for item in raw.split(",") if item.strip()]
    if not gpus:
        raise ValueError("--gpus must specify at least one GPU type.")
    unsupported = [g for g in gpus if g not in GPU_AMP_MAP]
    if unsupported:
        supported = ", ".join(GPU_AMP_MAP)
        raise ValueError(f"Unsupported GPU(s) in --gpus: {', '.join(unsupported)} (supported: {supported})")
    return gpus


def steps_for_gpu(gpu: str, args: argparse.Namespace) -> int:
    mapping = {
        "A100": args.steps_a100,
        "L4": args.steps_l4,
        "T4": args.steps_t4,
    }
    return int(mapping[gpu])


def allocate_gpu_session(colab_bin: str, session: str, gpus: list[str]) -> str:
    """Try creating a Colab session across candidate GPUs in order."""
    errors: list[str] = []
    for gpu in gpus:
        print(f"[colab] Requesting session '{session}' with GPU {gpu}...", flush=True)
        cmd = [colab_bin, "new", "-s", session, "--gpu", gpu]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0:
            print(f"[colab] Allocated {gpu} for session '{session}'.", flush=True)
            return gpu
        msg = f"{gpu}: exit code {res.returncode}"
        print(f"[colab] Failed to allocate {msg}; trying fallback...", flush=True)
        errors.append(msg)
    raise RuntimeError(f"Could not allocate any requested GPU ({', '.join(errors)}).")


def colab_exec(colab_bin: str, session: str, code: str, timeout: float = 0) -> None:
    """Execute Python code remotely via stdin with live stdout/stderr streaming."""
    cmd = [colab_bin, "exec", "-s", session, "--timeout", str(timeout)]
    res = subprocess.run(cmd, input=code, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Remote 'colab exec' failed with exit code {res.returncode}.")


def remote_prepare_snippet() -> str:
    return f"""
import importlib.util
import subprocess
import sys
import tarfile
from pathlib import Path

bundle = Path({REMOTE_BUNDLE_PATH!r})
dest = Path({REMOTE_WORKDIR!r})
dest.mkdir(parents=True, exist_ok=True)
with tarfile.open(bundle, "r") as tf:
    tf.extractall(dest)
print(f"[remote] Extracted {{bundle}} -> {{dest}}", flush=True)

subprocess.run(["nvidia-smi"], check=False)

import torch
print(
    f"[remote] PyTorch {{torch.__version__}} | CUDA runtime {{torch.version.cuda}} | "
    f"cuda_available={{torch.cuda.is_available()}}",
    flush=True,
)
if torch.cuda.is_available():
    print(f"[remote] Device 0: {{torch.cuda.get_device_name(0)}}", flush=True)

if importlib.util.find_spec("mido") is None:
    print("[remote] Installing mido...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mido"], check=True)
    print("[remote] mido installed.", flush=True)
else:
    print("[remote] mido already available.", flush=True)
""".lstrip()


def remote_train_snippet(amp: str, max_steps: int) -> str:
    train_cmd = [
        "train.py",
        "--data-dir", "data/tokens",
        "--out-dir", "out/run_gpu",
        "--device", "cuda",
        "--amp", amp,
        "--ctx-len", "1024",
        "--d-model", "384",
        "--n-heads", "6",
        "--n-layers", "8",
        "--d-ff", "1024",
        "--dropout", "0.08",
        "--batch-size", "16",
        "--grad-accum", "1",
        "--max-steps", str(max_steps),
        "--lr", "6e-4",
        "--weight-decay", "0.1",
        "--grad-clip", "1.0",
        "--warmup-frac", "0.05",
        "--bos-start-prob", "0.05",
        "--max-transpose", "5",
        "--eval-every", "500",
        "--eval-batches", "16",
        "--log-every", "50",
        "--sample-tokens", "1024",
        "--no-mp3",
        "--prompt-file", "data/tokens/prompt_chopin.npy",
        "--seed", "42",
    ]
    return f"""
import os
import subprocess
import sys
from pathlib import Path

workdir = Path({REMOTE_WORKDIR!r})
out_dir = Path({REMOTE_OUT_DIR!r})
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / "train.log"

cmd = [sys.executable, "-u", *{train_cmd!r}]
print("[remote] Starting:", " ".join(cmd), flush=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"

with open(log_path, "w", encoding="utf-8") as log_f:
    proc = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_f.write(line)
        log_f.flush()
    rc = proc.wait()

if rc != 0:
    raise RuntimeError(f"train.py failed with exit code {{rc}}")
print("[remote] Training finished cleanly.", flush=True)
""".lstrip()


def remote_pack_results_snippet() -> str:
    return f"""
import tarfile
from pathlib import Path

out_dir = Path({REMOTE_OUT_DIR!r})
archive = Path({REMOTE_RESULT_TAR!r})
if not out_dir.is_dir():
    raise FileNotFoundError(f"Remote output directory not found: {{out_dir}}")

excluded = {{Path("checkpoints/last.pt")}}
added = 0
with tarfile.open(archive, mode="w") as tf:
    for path in sorted(out_dir.rglob("*")):
        rel = path.relative_to(out_dir)
        if rel in excluded:
            continue
        if path.is_file():
            tf.add(path, arcname=rel.as_posix())
            added += 1

size_mb = archive.stat().st_size / (1024 * 1024)
print(f"[remote] Packed {{added}} files into {{archive}} ({{size_mb:.2f}} MiB)", flush=True)
""".lstrip()


def extract_results(archive_path: Path, out_dir: Path) -> None:
    """Extract downloaded run archive into out_dir and copy train.log next to it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r") as tf:
        try:
            tf.extractall(out_dir, filter="data")
        except TypeError:
            tf.extractall(out_dir)
    print(f"[local] Extracted {archive_path} -> {out_dir}", flush=True)

    train_log = out_dir / "train.log"
    if train_log.is_file():
        log_copy = out_dir.parent / f"{out_dir.name}.log"
        log_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(train_log, log_copy)
        print(f"[local] Copied train.log -> {log_copy}", flush=True)
    else:
        print(f"[warn] train.log not found in {out_dir}", flush=True)


def stop_and_report(colab_bin: str, session: str) -> None:
    """Always stop the session and display active sessions + compute unit usage."""
    for label, cmd in (
        (f"Stopping session '{session}'", [colab_bin, "stop", "-s", session]),
        ("Active sessions", [colab_bin, "sessions"]),
        ("Compute usage", [colab_bin, "usage"]),
    ):
        print(f"[cleanup] {label}...", flush=True)
        try:
            res = subprocess.run(cmd, check=False)
            if res.returncode != 0:
                print(f"[warn] Command exited with code {res.returncode}: {' '.join(cmd)}", flush=True)
        except Exception as exc:
            print(f"[warn] Cleanup command failed ({' '.join(cmd)}): {exc}", flush=True)


def render_samples_locally(out_dir: Path, max_seconds: float = 30.0) -> None:
    """Decode every .npy in out_dir/samples/ and render it to .mp3."""
    samples_dir = out_dir / "samples"
    if not samples_dir.is_dir():
        print(f"[warn] Samples directory not found: {samples_dir}; skipping MP3 rendering.", flush=True)
        return

    npy_files = sorted(samples_dir.glob("*.npy"))
    if not npy_files:
        print(f"[warn] No .npy samples found in {samples_dir}; skipping MP3 rendering.", flush=True)
        return

    print(f"[audio] Rendering {len(npy_files)} sample(s) to MP3 (max_seconds={max_seconds})...", flush=True)
    for npy_path in npy_files:
        mp3_path = npy_path.with_suffix(".mp3")
        try:
            arr = np.load(npy_path)
            notes = tokens_to_notes(int(t) for t in arr.reshape(-1))
            if not notes:
                print(f"[warn] {npy_path.name}: decoded 0 notes; skipping MP3.", flush=True)
                continue
            dur = render_notes_to_mp3(notes, mp3_path, max_seconds=max_seconds)
            print(f"[audio] Rendered {mp3_path.name} ({dur:.1f}s, {len(notes)} notes)", flush=True)
        except Exception as exc:
            print(f"[warn] Failed to render {npy_path.name}: {exc}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run atomic MAESTRO Transformer training on Google Colab Pro GPU."
    )
    p.add_argument("--session", type=str, default="maestro", help="Colab session name (default: maestro)")
    p.add_argument(
        "--gpus",
        type=str,
        default="A100,L4,T4",
        help="Comma-separated GPU fallback order (default: A100,L4,T4)",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="out/run_gpu",
        help="Local output directory relative to repo root or absolute (default: out/run_gpu)",
    )
    p.add_argument("--steps-a100", type=int, default=15000, help="Training steps on A100 (default: 15000)")
    p.add_argument("--steps-l4", type=int, default=12000, help="Training steps on L4 (default: 12000)")
    p.add_argument("--steps-t4", type=int, default=10000, help="Training steps on T4 (default: 10000)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gpus = parse_gpu_list(args.gpus)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    colab_bin = resolve_colab_bin()
    bundle_path = build_bundle(REPO_ROOT, LOCAL_BUNDLE_PATH)

    gpu = allocate_gpu_session(colab_bin, args.session, gpus)
    amp = GPU_AMP_MAP[gpu]
    max_steps = steps_for_gpu(gpu, args)
    print(f"[config] GPU={gpu} | AMP={amp} | max_steps={max_steps} | out_dir={out_dir}", flush=True)

    training_ok = False
    try:
        print(f"[upload] Uploading {bundle_path} -> {REMOTE_BUNDLE_PATH}...", flush=True)
        subprocess.run(
            [colab_bin, "upload", "-s", args.session, str(bundle_path), REMOTE_BUNDLE_PATH],
            check=True,
        )

        print("[remote] Extracting bundle, checking GPU/PyTorch, ensuring mido...", flush=True)
        colab_exec(colab_bin, args.session, remote_prepare_snippet(), timeout=0)

        print(f"[train] Running train.py ({max_steps} steps, amp={amp})...", flush=True)
        colab_exec(colab_bin, args.session, remote_train_snippet(amp=amp, max_steps=max_steps), timeout=0)

        print(f"[pack] Packing {REMOTE_OUT_DIR} -> {REMOTE_RESULT_TAR}...", flush=True)
        colab_exec(colab_bin, args.session, remote_pack_results_snippet(), timeout=0)

        print(f"[download] Downloading {REMOTE_RESULT_TAR} -> {LOCAL_RESULT_TAR}...", flush=True)
        LOCAL_RESULT_TAR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [colab_bin, "download", "-s", args.session, REMOTE_RESULT_TAR, str(LOCAL_RESULT_TAR)],
            check=True,
        )

        extract_results(LOCAL_RESULT_TAR, out_dir)
        training_ok = True
    finally:
        stop_and_report(colab_bin, args.session)

    if training_ok:
        render_samples_locally(out_dir, max_seconds=30.0)
        print("[done] All steps completed.", flush=True)


if __name__ == "__main__":
    main()
