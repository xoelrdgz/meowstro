"""Post-training analysis, figures, quantitative metrics, and extra audio clips for MusicTransformer."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

from metrics import (
    compute_reference_distributions,
    evaluate_tokens,
)
from model import MusicTransformer, TransformerConfig
from synth import render_notes_to_mp3
from tokenizer import (
    BOS_ID,
    NOTE_OFF_OFFSET,
    NOTE_ON_OFFSET,
    TIME_SHIFT_OFFSET,
    VELOCITY_OFFSET,
    NoteEvent,
    midi_to_notes,
    notes_to_midi,
    notes_to_tokens,
    token_name,
    tokens_to_notes,
)

# ---------------------------------------------------------------------------
# Visual system: "The Systems Field Manual" (DESIGN.md)
# ---------------------------------------------------------------------------
BG = "#1c1a18"
SURFACE = "#2a2724"
TEXT = "#ece9e4"
TEXT_MUTED = "#b9b2a8"
GRID = "#514c46"
COPPER = "#d4a276"
SLATE = "#7aa2c4"
SAGE = "#8db596"
TERRACOTTA = "#c97064"
CREAM = "#f5e6d3"

VEL_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "field_manual_velocity",
    ["#3d3026", "#7a5335", COPPER, CREAM],
)
ATTN_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "field_manual_attn",
    [BG, "#4a3222", "#8a5a36", COPPER, "#f7efe6"],
)


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "savefig.edgecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.7,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 8,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.alpha": 0.45,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "font.family": "DejaVu Sans",
            "legend.facecolor": SURFACE,
            "legend.edgecolor": GRID,
            "legend.framealpha": 0.92,
            "legend.fontsize": 8.2,
            "legend.labelcolor": TEXT,
        }
    )


def save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=180,
        bbox_inches="tight",
        facecolor=BG,
        pad_inches=0.18,
    )
    plt.close(fig)


# ---------------------------------------------------------------------------
# Checkpoint, history, and piece helpers
# ---------------------------------------------------------------------------
def load_history(run_dir: Path) -> list[dict[str, object]]:
    json_path = run_dir / "history.json"
    jsonl_path = run_dir / "history.jsonl"
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    if jsonl_path.exists():
        rows: list[dict[str, object]] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    raise FileNotFoundError(f"No history.json or history.jsonl found in {run_dir}")


def parse_train_log(run_dir: Path) -> list[tuple[int, float]]:
    """Optionally extract denser (step, train_loss) readings from sibling train log."""
    candidates = [
        run_dir.parent / f"{run_dir.name}.log",
        run_dir / "train.log",
    ]
    log_path = next((p for p in candidates if p.exists()), None)
    if log_path is None:
        return []

    pat = re.compile(r"step\s+(\d+)\s*\|\s*train(?:_loss)?=([0-9]+(?:\.[0-9]+)?)")
    points: dict[int, float] = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.search(line)
        if m:
            points[int(m.group(1))] = float(m.group(2))
    return sorted(points.items(), key=lambda kv: kv[0])


def discover_milestone_checkpoints(run_dir: Path) -> list[tuple[int, str, Path]]:
    """Return sorted list of (step, label, path) from checkpoints/step_*.pt."""
    ckpt_dir = run_dir / "checkpoints"
    samples_dir = run_dir / "samples"
    pat = re.compile(r"^step_(\d+)\.pt$")
    found: list[tuple[int, Path]] = []
    if ckpt_dir.exists():
        for p in ckpt_dir.iterdir():
            m = pat.match(p.name)
            if m and p.is_file():
                found.append((int(m.group(1)), p))
    found.sort(key=lambda kv: kv[0])

    # Try matching human-readable labels from saved sample filenames (step_<N>_<label>.npy)
    label_map: dict[int, str] = {}
    if samples_dir.exists():
        spat = re.compile(r"^step_(\d+)_([A-Za-z0-9_-]+)\.npy$")
        for p in samples_dir.iterdir():
            m = spat.match(p.name)
            if m:
                label_map[int(m.group(1))] = m.group(2)

    result: list[tuple[int, str, Path]] = []
    max_step = found[-1][0] if found else -1
    for step, path in found:
        if step in label_map:
            raw_label = label_map[step]
        elif step == 0:
            raw_label = "init"
        elif step == max_step:
            raw_label = "final"
        else:
            raw_label = f"step{step}"
        result.append((step, raw_label, path))
    return result


def load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[MusicTransformer, dict[str, object]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TransformerConfig(**ckpt["cfg"])
    model = MusicTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def resolve_best_checkpoint(run_dir: Path) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    for name in ("best.pt", "last.pt"):
        p = ckpt_dir / name
        if p.exists():
            return p
    milestones = discover_milestone_checkpoints(run_dir)
    if milestones:
        return milestones[-1][2]
    raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")


def _find_csv_piece(
    maestro_dir: Path,
    splits: tuple[str, ...],
    composer_sub: str,
    title_subs: tuple[str, ...] = (),
) -> tuple[Path, dict[str, str]] | None:
    csv_path = maestro_dir / "maestro-v3.0.0.csv"
    if not csv_path.exists():
        return None
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("split") not in splits:
                continue
            comp = row.get("canonical_composer", "")
            title = row.get("canonical_title", "")
            if composer_sub.lower() not in comp.lower():
                continue
            if any(sub.lower() not in title.lower() for sub in title_subs):
                continue
            midi_path = maestro_dir / row["midi_filename"]
            if midi_path.exists():
                meta = {
                    "source": f"maestro_{row['split']}",
                    "split": row["split"],
                    "composer": comp,
                    "title": title,
                    "midi_filename": row["midi_filename"],
                }
                return midi_path, meta
    return None


def resolve_chopin_piece(run_dir: Path, maestro_dir: Path) -> tuple[Path | None, dict[str, str]]:
    """Prefer the exact Chopin MIDI recorded in final_prompt_meta.json, else search CSV."""
    meta_path = run_dir / "samples" / "final_prompt_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            rel = meta.get("midi_filename")
            if rel and (maestro_dir / rel).exists():
                return maestro_dir / rel, {k: str(v) for k, v in meta.items()}
        except (OSError, json.JSONDecodeError):
            pass

    match = _find_csv_piece(
        maestro_dir,
        splits=("test",),
        composer_sub="Chopin",
        title_subs=("10", "12"),
    )
    if match is not None:
        return match
    return None, {"source": "validation_fallback", "title": "Validation slice"}


def resolve_bach_piece(maestro_dir: Path) -> tuple[Path | None, dict[str, str]]:
    """Select a J. S. Bach piece from validation/test, preferring WTC / Prelude & Fugue."""
    for title_subs in (("WTC", "Prelude"), ("Prelude", "Fug"), ()):
        match = _find_csv_piece(
            maestro_dir,
            splits=("validation", "test"),
            composer_sub="Bach",
            title_subs=title_subs,
        )
        if match is not None:
            return match
    return None, {}


def sample_validation_windows(
    val_arr: np.ndarray,
    n_windows: int,
    window_len: int,
    seed: int = 2025,
    bos_anchored: bool = False,
) -> list[np.ndarray]:
    """Deterministically sample real token windows strictly inside individual validation pieces."""
    bos_positions = np.flatnonzero(val_arr == BOS_ID)
    if bos_positions.size == 0:
        raise ValueError("No BOS_ID found in validation.npy")
    ends = np.empty_like(bos_positions)
    ends[:-1] = bos_positions[1:]
    ends[-1] = val_arr.size
    lengths = ends - bos_positions
    valid = np.maximum(0, lengths - window_len + 1)
    keep = valid > 0
    if not np.any(keep):
        raise ValueError(f"No validation pieces long enough for window_len={window_len}")

    starts = bos_positions[keep]
    valid = valid[keep]
    rng = np.random.default_rng(seed)

    if bos_anchored:
        if len(starts) < n_windows:
            raise ValueError(
                f"Requested {n_windows} distinct BOS-anchored validation windows, "
                f"but only {len(starts)} pieces are long enough for window_len={window_len}"
            )
        chosen = rng.choice(len(starts), size=n_windows, replace=False)
        return [val_arr[int(starts[idx]) : int(starts[idx]) + window_len] for idx in chosen]

    probs = valid.astype(np.float64) / float(valid.sum())
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    windows: list[np.ndarray] = []
    for _ in range(n_windows):
        idx = min(int(np.searchsorted(cdf, rng.random(), side="right")), len(starts) - 1)
        offset = int(rng.integers(0, int(valid[idx])))
        pos = int(starts[idx]) + offset
        windows.append(val_arr[pos : pos + window_len])
    return windows


def load_sample_notes(samples_dir: Path, stem: str) -> list[NoteEvent] | None:
    npy_path = samples_dir / f"{stem}.npy"
    if npy_path.exists():
        toks = [int(t) for t in np.load(npy_path)]
        return tokens_to_notes(toks)
    mid_path = samples_dir / f"{stem}.mid"
    if mid_path.exists():
        return midi_to_notes(mid_path)
    return None


def pretty_milestone_name(step: int, raw_label: str) -> str:
    low = raw_label.lower()
    if step == 0 or low == "init":
        return "Step 0"
    if low == "early":
        return f"Early ({step})"
    if low == "mid":
        return f"Mid ({step})"
    if low == "final":
        return f"Final ({step})"
    return f"Step {step}"


def format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


# ---------------------------------------------------------------------------
# Figure 1: Loss, perplexity, and note-on loss curves
# ---------------------------------------------------------------------------
def plot_loss_curve(
    history: list[dict[str, object]],
    log_train_pts: list[tuple[int, float]],
    milestones: list[tuple[int, str, Path]],
    tokens_per_step: int | None,
    model_info: dict[str, object],
    out_path: Path,
) -> None:
    eval_steps = np.array([int(r["step"]) for r in history], dtype=np.int64)
    val_loss = np.array([float(r["val_loss"]) for r in history], dtype=np.float64)
    val_ppl = np.array([float(r["val_ppl"]) for r in history], dtype=np.float64)
    val_note_on = np.array([float(r["val_note_on_loss"]) for r in history], dtype=np.float64)

    # Combine denser log train losses with history train_loss entries
    train_map: dict[int, float] = {s: l for s, l in log_train_pts}
    for r in history:
        if "train_loss" in r and r["train_loss"] is not None:
            train_map.setdefault(int(r["step"]), float(r["train_loss"]))
    tr_pts = sorted(train_map.items(), key=lambda kv: kv[0])
    tr_steps = np.array([p[0] for p in tr_pts], dtype=np.int64)
    tr_loss = np.array([p[1] for p in tr_pts], dtype=np.float64)

    best_idx = int(np.argmin(val_loss))
    best_step = int(eval_steps[best_idx])
    best_vl = float(val_loss[best_idx])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"wspace": 0.28})

    # Left panel: train_loss & val_loss
    if tr_steps.size > 0:
        ax1.plot(
            tr_steps,
            tr_loss,
            color=SLATE,
            alpha=0.82,
            linewidth=1.5,
            label="Train loss (logged)",
            zorder=2,
        )
    ax1.plot(
        eval_steps,
        val_loss,
        color=COPPER,
        linewidth=2.3,
        marker="o",
        markersize=4.5,
        markerfacecolor=BG,
        markeredgewidth=1.6,
        label="Validation loss",
        zorder=3,
    )

    y_lo, y_hi = ax1.get_ylim()
    ax1.set_ylim(y_lo, y_hi + 0.14 * (y_hi - y_lo))
    y_top = ax1.get_ylim()[1]
    for i, (step, raw_label, _) in enumerate(milestones):
        ax1.axvline(step, color=GRID, linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
        y_frac = 0.025 if i % 2 == 0 else 0.075
        ax1.text(
            step,
            y_top - y_frac * (y_top - y_lo),
            raw_label.upper(),
            color=TEXT_MUTED,
            fontsize=6.8,
            family="DejaVu Sans Mono",
            ha="center" if 0 < step < int(eval_steps.max()) else ("left" if step == 0 else "right"),
            va="top",
        )

    # Annotate best val_loss
    ax1.scatter([best_step], [best_vl], color=SAGE, s=54, zorder=5, edgecolor=BG, linewidth=1.0)
    offset_x = -0.22 * max(int(eval_steps.max()), 1) if best_step > 0.55 * int(eval_steps.max()) else 0.12 * max(int(eval_steps.max()), 1)
    ax1.annotate(
        f"Best val: {best_vl:.3f}\n@ step {best_step}",
        xy=(best_step, best_vl),
        xytext=(max(0, best_step + offset_x), best_vl + 0.18 * (y_hi - y_lo)),
        fontsize=7.8,
        family="DejaVu Sans Mono",
        color=SAGE,
        arrowprops={"arrowstyle": "->", "color": SAGE, "lw": 0.9, "connectionstyle": "arc3,rad=0.12"},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": SURFACE, "edgecolor": GRID, "linewidth": 0.7},
        zorder=6,
    )

    ax1.set_title("Cross-Entropy Loss", loc="left")
    ax1.set_xlabel("Training step")
    ax1.set_ylabel("Loss (nats / token)")
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.92))

    # Right panel: val_note_on_loss & val_ppl (dual axis)
    l1 = ax2.plot(
        eval_steps,
        val_note_on,
        color=SAGE,
        linewidth=2.2,
        marker="s",
        markersize=4.2,
        markerfacecolor=BG,
        markeredgewidth=1.5,
        label="Val NOTE_ON loss",
        zorder=3,
    )
    ax2.set_xlabel("Training step")
    ax2.set_ylabel("NOTE_ON loss (nats)", color=SAGE)
    ax2.tick_params(axis="y", colors=SAGE)
    ax2.spines["left"].set_color(SAGE)
    ax2.spines["left"].set_alpha(0.6)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(SLATE)
    ax2_r.spines["right"].set_alpha(0.6)
    ax2_r.spines["right"].set_linewidth(0.7)
    ax2_r.grid(False)

    l2 = ax2_r.plot(
        eval_steps,
        val_ppl,
        color=SLATE,
        linewidth=2.2,
        linestyle="--",
        marker="^",
        markersize=4.5,
        markerfacecolor=BG,
        markeredgewidth=1.5,
        label="Val perplexity",
        zorder=2,
    )
    if float(val_ppl.max()) / max(float(val_ppl.min()), 1e-6) >= 6.0:
        ax2_r.set_yscale("log")
        ax2_r.set_ylabel("Perplexity (log scale)", color=SLATE)
    else:
        ax2_r.set_ylabel("Perplexity", color=SLATE)
    ax2_r.tick_params(axis="y", colors=SLATE)

    for step, _, _ in milestones:
        ax2.axvline(step, color=GRID, linestyle="--", linewidth=0.8, alpha=0.5, zorder=1)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper right")
    ax2.set_title("Note-On Loss & Perplexity", loc="left")

    # Subtitle with run context
    max_step = int(eval_steps.max())
    tokens_seen = history[-1].get("tokens_seen")
    if tokens_seen is None and tokens_per_step is not None:
        tokens_seen = max_step * tokens_per_step
    meta_parts = [f"{int(model_info['num_parameters']):,} params"]
    if tokens_seen is not None:
        meta_parts.append(f"{format_tokens(int(tokens_seen))} tokens seen")
    meta_parts.append(f"best ppl={float(val_ppl[best_idx]):.2f}")
    meta_parts.append(f"final note_on={float(val_note_on[-1]):.3f}")

    fig.suptitle(
        "Training Dynamics — Music Transformer on MAESTRO v3.0.0",
        x=0.06,
        y=1.03,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.06,
        0.965,
        "  ·  ".join(meta_parts),
        ha="left",
        fontsize=8.5,
        family="DejaVu Sans Mono",
        color=TEXT_MUTED,
    )
    save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 2: Stacked piano rolls (step 0, early, final, real Chopin)
# ---------------------------------------------------------------------------
def plot_piano_rolls(
    run_dir: Path,
    milestones: list[tuple[int, str, Path]],
    chopin_notes: list[NoteEvent],
    chopin_label: str,
    max_seconds: float,
    out_path: Path,
) -> None:
    samples_dir = run_dir / "samples"

    # Identify step 0, early, and final stems
    m_init = next((m for m in milestones if m[0] == 0 or m[1] == "init"), None)
    m_final = next((m for m in reversed(milestones) if m[1] == "final"), milestones[-1] if milestones else None)
    m_early = next((m for m in milestones if m[1] == "early"), None)
    if m_early is None and len(milestones) >= 3:
        m_early = milestones[1]

    panels: list[tuple[str, list[NoteEvent] | None, str]] = []

    if m_init is not None:
        stem = f"step_{m_init[0]}_{m_init[1]}"
        panels.append((f"Step 0 (random init)", load_sample_notes(samples_dir, stem), COPPER))
    else:
        panels.append(("Step 0 (random init)", None, COPPER))

    if m_early is not None:
        stem = f"step_{m_early[0]}_{m_early[1]}"
        panels.append((f"Early (step {m_early[0]})", load_sample_notes(samples_dir, stem), SLATE))
    else:
        panels.append(("Early", None, SLATE))

    final_notes = load_sample_notes(samples_dir, "final_T0.95")
    if final_notes is None and m_final is not None:
        final_notes = load_sample_notes(samples_dir, f"step_{m_final[0]}_{m_final[1]}")
    final_title = f"Final (step {m_final[0]}, T=0.95)" if m_final else "Final (T=0.95)"
    panels.append((final_title, final_notes, COPPER))

    panels.append((chopin_label, chopin_notes, SAGE))

    # Determine Y-axis pitch range (default [28, 96], expand modestly if needed)
    all_pitches: list[int] = []
    for _, notes, _ in panels:
        if notes:
            all_pitches.extend(n.pitch for n in notes if n.start < max_seconds)
    if all_pitches:
        y_min = max(21, min(28, min(all_pitches) - 2))
        y_max = min(108, max(96, max(all_pitches) + 2))
    else:
        y_min, y_max = 28, 96

    octave_ticks = [p for p in (24, 36, 48, 60, 72, 84, 96, 108) if y_min <= p <= y_max]
    octave_labels = [f"C{p // 12 - 1}" for p in octave_ticks]

    norm = mcolors.Normalize(vmin=16, vmax=127)
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12.2, 8.8),
        sharex=True,
        gridspec_kw={"hspace": 0.24},
    )

    for ax, (title, notes, accent) in zip(axes, panels):
        ax.set_xlim(0.0, max_seconds)
        ax.set_ylim(y_min, y_max)
        ax.set_yticks(octave_ticks)
        ax.set_yticklabels(octave_labels, family="DejaVu Sans Mono", fontsize=8.0)
        ax.grid(True, axis="y", color=GRID, alpha=0.38, linestyle="--", linewidth=0.6)
        ax.grid(True, axis="x", color=GRID, alpha=0.30, linestyle=":", linewidth=0.6)
        ax.set_title(title, loc="left", fontsize=10.2, color=TEXT, pad=5)

        clipped = [n for n in (notes or []) if n.start < max_seconds]
        if clipped:
            rects: list[Rectangle] = []
            colors: list[tuple[float, float, float, float]] = []
            for n in clipped:
                dur = max(0.04, min(n.end, max_seconds) - n.start)
                rects.append(Rectangle((n.start, n.pitch - 0.42), dur, 0.84))
                colors.append(VEL_CMAP(norm(n.velocity)))
            pc = PatchCollection(
                rects,
                facecolors=colors,
                edgecolors=BG,
                linewidths=0.22,
                antialiased=True,
                zorder=3,
            )
            ax.add_collection(pc)

            pitches = [n.pitch for n in clipped]
            mean_vel = float(np.mean([n.velocity for n in clipped]))
            stat = f"{len(clipped)} notes · pitch {min(pitches)}–{max(pitches)} · vel μ={mean_vel:.0f}"
        else:
            stat = "No sample available"
            ax.text(
                0.5,
                0.5,
                stat,
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=TEXT_MUTED,
                fontsize=9,
            )

        ax.text(
            0.992,
            0.90,
            stat,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            family="DejaVu Sans Mono",
            color=TEXT_MUTED,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": SURFACE, "edgecolor": accent, "linewidth": 0.6, "alpha": 0.9},
        )

    axes[-1].set_xlabel("Time (s)")

    sm = plt.cm.ScalarMappable(cmap=VEL_CMAP, norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.92, 0.16, 0.014, 0.66])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("MIDI velocity", color=TEXT_MUTED, fontsize=8.5)
    cbar.outline.set_edgecolor(GRID)
    cbar.outline.set_linewidth(0.7)
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8)

    fig.subplots_adjust(right=0.90, top=0.90)
    fig.suptitle(
        f"Piano Rolls Across Training (First {max_seconds:.0f} s)",
        x=0.055,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.055,
        0.935,
        "Unconditional generations (T=0.95, top-p=0.92) compared against real MAESTRO Chopin",
        ha="left",
        fontsize=8.5,
        family="DejaVu Sans Mono",
        color=TEXT_MUTED,
    )
    save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 3: Attention maps (4 diverse heads)
# ---------------------------------------------------------------------------
def _select_attention_window(tokens: list[int], window_len: int = 48) -> tuple[list[int], int]:
    """Pick a ~48-token slice with a rich mix of NOTE_ON, TIME_SHIFT, and NOTE_OFF tokens."""
    if len(tokens) <= window_len:
        return tokens, 0
    best_start = 0
    best_score = -1.0
    limit = min(len(tokens) - window_len, 256)
    for start in range(0, limit + 1, 8):
        sl = tokens[start : start + window_len]
        n_on = sum(1 for t in sl if NOTE_ON_OFFSET <= t < NOTE_OFF_OFFSET)
        n_off = sum(1 for t in sl if NOTE_OFF_OFFSET <= t < TIME_SHIFT_OFFSET)
        n_dt = sum(1 for t in sl if TIME_SHIFT_OFFSET <= t < VELOCITY_OFFSET)
        # Mild bonus for starting on BOS at index 0 if musically active
        bos_bonus = 2.0 if start == 0 and n_on >= 6 and n_dt >= 6 else 0.0
        score = min(n_on, 16) + min(n_off, 12) + min(n_dt, 14) + bos_bonus
        if score > best_score:
            best_score = score
            best_start = start
    return tokens[best_start : best_start + window_len], best_start


def select_diverse_heads(
    attns: np.ndarray,
    toks: np.ndarray,
) -> list[tuple[int, int, str, str]]:
    """Select 4 diverse (layer, head, pattern_name, metric_text) from (L, H, T, T)."""
    n_layers, n_heads, T, _ = attns.shape
    is_dt = (toks >= TIME_SHIFT_OFFSET) & (toks < VELOCITY_OFFSET)
    is_on = (toks >= NOTE_ON_OFFSET) & (toks < NOTE_OFF_OFFSET)

    row_idx = np.arange(T)[:, None]
    col_idx = np.arange(T)[None, :]
    dist = np.maximum(0, row_idx - col_idx).astype(np.float64)

    # Ignore row 0 (only attends to itself) when computing head statistics
    rows = slice(1, T)

    prev_scores: list[tuple[float, int, int]] = []
    dt_scores: list[tuple[float, int, int]] = []
    on_scores: list[tuple[float, int, int]] = []
    long_scores: list[tuple[float, int, int]] = []

    dt_base = float(is_dt.mean()) + 1e-6
    on_base = float(is_on.mean()) + 1e-6

    for l in range(n_layers):
        for h in range(n_heads):
            a = attns[l, h]
            # 1) Immediate previous token (k-1 diagonal)
            prev_mass = float(np.mean(np.diag(a, k=-1))) if T > 1 else 0.0
            prev_scores.append((prev_mass, l, h))

            # 2) Mass directed to TIME_SHIFT keys (enrichment vs uniform)
            dt_mass = float(a[rows, is_dt].sum(axis=-1).mean()) if np.any(is_dt) else 0.0
            dt_scores.append((dt_mass / dt_base, l, h))

            # 3) Mass directed to prior NOTE_ON keys (strictly j < i)
            strict_on = np.broadcast_to(is_on[None, :], (T, T)) & (col_idx < row_idx)
            on_mass = float((a * strict_on)[rows].sum(axis=-1).mean()) if np.any(is_on) else 0.0
            on_scores.append((on_mass / on_base, l, h))

            # 4) Long-range mean distance (boost final layer slightly)
            mean_dist = float((a * dist)[rows].sum(axis=-1).mean())
            layer_bonus = 1.18 if l == n_layers - 1 else (1.06 if l == max(0, n_layers - 2) else 1.0)
            long_scores.append((mean_dist * layer_bonus, l, h))

    chosen: set[tuple[int, int]] = set()
    selected: list[tuple[int, int, str, str]] = []

    def _pick(
        candidates: list[tuple[float, int, int]],
        pattern: str,
        fmt_fn,
    ) -> None:
        for score, l, h in sorted(candidates, key=lambda x: -x[0]):
            if (l, h) not in chosen:
                chosen.add((l, h))
                selected.append((l, h, pattern, fmt_fn(score, l, h)))
                return

    _pick(
        prev_scores,
        "Local / prev-token",
        lambda s, l, h: f"diag k−1 mass={s:.2f}",
    )
    _pick(
        dt_scores,
        "TIME_SHIFT focus",
        lambda _s, l, h: f"DT mass={float(attns[l, h][rows, is_dt].sum(axis=-1).mean()):.2f}"
        if np.any(is_dt)
        else "DT mass=0.00",
    )
    _pick(
        on_scores,
        "NOTE_ON tracking",
        lambda _s, l, h: f"prior ON={float((attns[l, h] * (is_on[None, :] & (col_idx < row_idx)))[rows].sum(axis=-1).mean()):.2f}"
        if np.any(is_on)
        else "prior ON=0.00",
    )
    _pick(
        long_scores,
        "Long-range context",
        lambda _s, l, h: f"mean dist={float((attns[l, h] * dist)[rows].sum(axis=-1).mean()):.1f} tok",
    )
    return selected


def plot_attention_maps(
    model: MusicTransformer,
    device: torch.device,
    source_tokens: list[int],
    source_desc: str,
    out_path: Path,
    window_len: int = 48,
) -> dict[str, object]:
    win_toks, start_idx = _select_attention_window(source_tokens, window_len=window_len)
    win_toks = win_toks[: model.cfg.ctx_len]
    tok_arr = np.asarray(win_toks, dtype=np.int64)
    idx = torch.from_numpy(tok_arr).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        _, _, attn_list = model(idx, return_attns=True)
    # Stack -> (n_layers, n_heads, T, T)
    attns = torch.stack([a[0].cpu() for a in attn_list], dim=0).numpy()

    selected = select_diverse_heads(attns, tok_arr)
    T = len(win_toks)
    ticks = list(range(0, T, 4))
    tick_labels = [token_name(win_toks[i]) for i in ticks]

    norm = mcolors.PowerNorm(gamma=0.6, vmin=0.0, vmax=1.0)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.6), gridspec_kw={"wspace": 0.28, "hspace": 0.36})

    head_meta: list[dict[str, object]] = []
    im_ref = None
    for ax, (layer, head, pattern, metric_txt) in zip(axes.flat, selected):
        mat = attns[layer, head]
        im_ref = ax.imshow(
            mat,
            cmap=ATTN_CMAP,
            norm=norm,
            origin="upper",
            aspect="equal",
            interpolation="nearest",
        )
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, rotation=65, ha="right", fontsize=6.2, family="DejaVu Sans Mono", color=TEXT_MUTED)
        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_labels, fontsize=6.2, family="DejaVu Sans Mono", color=TEXT_MUTED)
        ax.grid(False)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        for sp in ax.spines.values():
            sp.set_color(GRID)
            sp.set_linewidth(0.7)
        ax.set_title(
            f"Layer {layer}, Head {head} — {pattern}",
            loc="left",
            fontsize=10.2,
            color=TEXT,
            pad=7,
        )
        ax.text(
            0.98,
            0.97,
            metric_txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.2,
            family="DejaVu Sans Mono",
            color=CREAM,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": SURFACE, "edgecolor": GRID, "linewidth": 0.6, "alpha": 0.88},
        )
        ax.set_xlabel("Key token (attended to)", fontsize=8.5, color=TEXT_MUTED)
        ax.set_ylabel("Query token (predicting next)", fontsize=8.5, color=TEXT_MUTED)
        head_meta.append(
            {
                "layer": int(layer),
                "head": int(head),
                "pattern": pattern,
                "metric": metric_txt,
            }
        )

    if im_ref is not None:
        cbar_ax = fig.add_axes([0.92, 0.16, 0.015, 0.68])
        cbar = fig.colorbar(im_ref, cax=cbar_ax)
        cbar.set_label("Attention weight (γ = 0.6)", color=TEXT_MUTED, fontsize=8.5)
        cbar.outline.set_edgecolor(GRID)
        cbar.outline.set_linewidth(0.7)
        cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8)

    fig.subplots_adjust(right=0.89, top=0.90)
    fig.suptitle(
        "Causal Self-Attention Heads — Best Checkpoint",
        x=0.06,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.06,
        0.935,
        f"{source_desc}  ·  slice [{start_idx}:{start_idx + T}] ({T} tokens)",
        ha="left",
        fontsize=8.5,
        family="DejaVu Sans Mono",
        color=TEXT_MUTED,
    )
    save_fig(fig, out_path)
    return {
        "source": source_desc,
        "slice_start": int(start_idx),
        "slice_len": int(T),
        "selected_heads": head_meta,
    }


# ---------------------------------------------------------------------------
# Figure 4: Quantitative metrics progression + temperature sweep
# ---------------------------------------------------------------------------
def _aggregate_eval_records(records: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
        }

    return {
        "tonal_corr": _stats([float(r["tonal_corr"]) for r in records]),
        "interval_js": _stats([float(r["interval_js"]) for r in records]),
        "polyphony_js": _stats([float(r["polyphony_js"]) for r in records]),
        "mean_polyphony": _stats([float(r["mean_polyphony"]) for r in records]),
        "n_notes": _stats([float(r["n_notes"]) for r in records]),
        "orphan_note_off_pct": _stats([float(r["syntax"]["orphan_note_off_pct"]) for r in records]),
        "repeated_note_on_pct": _stats([float(r["syntax"]["repeated_note_on_pct"]) for r in records]),
        "unclosed_notes": _stats([float(r["syntax"]["unclosed_notes"]) for r in records]),
    }


def _evaluate_model_samples(
    model: MusicTransformer,
    n_samples: int,
    eval_tokens: int,
    temperature: float,
    top_p: float,
    base_seed: int,
    ref_intervals: np.ndarray,
    ref_polyphony: np.ndarray,
) -> tuple[list[list[int]], dict[str, dict[str, float]]]:
    seqs: list[list[int]] = []
    recs: list[dict[str, object]] = []
    for i in range(n_samples):
        toks = model.generate(
            [BOS_ID],
            max_new_tokens=eval_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=base_seed + i,
        )
        seqs.append(toks)
        recs.append(
            evaluate_tokens(
                toks,
                ref_intervals=ref_intervals,
                ref_polyphony=ref_polyphony,
            )
        )
    return seqs, _aggregate_eval_records(recs)


def plot_metrics_progression(
    checkpoint_results: list[dict[str, object]],
    temp_results: list[dict[str, object]],
    maestro_ref: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    x = np.arange(len(checkpoint_results))
    x_labels = [str(r["display_label"]) for r in checkpoint_results]

    def _arr(metric: str, key: str) -> np.ndarray:
        return np.array([float(r["metrics"][metric][key]) for r in checkpoint_results], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9), gridspec_kw={"wspace": 0.28})

    # Panel 1: Krumhansl-Schmuckler tonal consistency
    ax = axes[0]
    t_mean, t_std = _arr("tonal_corr", "mean"), _arr("tonal_corr", "std")
    ref_m = maestro_ref["tonal_corr"]["mean"]
    ref_s = maestro_ref["tonal_corr"]["std"]
    ax.axhspan(ref_m - ref_s, ref_m + ref_s, color=SAGE, alpha=0.14, zorder=1)
    ax.axhline(ref_m, color=SAGE, linestyle="--", linewidth=1.3, label=f"MAESTRO real ({ref_m:.2f}±{ref_s:.2f})", zorder=2)
    ax.fill_between(x, t_mean - t_std, t_mean + t_std, color=COPPER, alpha=0.18, zorder=2)
    ax.plot(x, t_mean, color=COPPER, linewidth=2.3, marker="o", markersize=5.5, markerfacecolor=BG, markeredgewidth=1.7, label="Generated (T=0.95)", zorder=3)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Tonal Consistency (KS)", loc="left")
    ax.set_ylabel("Max Pearson correlation")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=15, ha="right", fontsize=8.0)
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel 2: JS divergences vs real MAESTRO
    ax = axes[1]
    ij_m, ij_s = _arr("interval_js", "mean"), _arr("interval_js", "std")
    pj_m, pj_s = _arr("polyphony_js", "mean"), _arr("polyphony_js", "std")
    ax.fill_between(x, np.maximum(0, ij_m - ij_s), ij_m + ij_s, color=SLATE, alpha=0.16, zorder=1)
    ax.plot(x, ij_m, color=SLATE, linewidth=2.2, marker="o", markersize=5.2, markerfacecolor=BG, markeredgewidth=1.7, label="Melodic intervals JS", zorder=3)
    ax.fill_between(x, np.maximum(0, pj_m - pj_s), pj_m + pj_s, color=COPPER, alpha=0.16, zorder=1)
    ax.plot(x, pj_m, color=COPPER, linewidth=2.2, marker="s", markersize=5.0, markerfacecolor=BG, markeredgewidth=1.7, label="Polyphony JS", zorder=3)
    ax.set_ylim(bottom=0.0)
    ax.set_title("Divergence vs Real MAESTRO", loc="left")
    ax.set_ylabel("Jensen-Shannon div. (↓ closer)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=15, ha="right", fontsize=8.0)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel 3: MIDI syntax error rates (%)
    ax = axes[2]
    oo_m, oo_s = _arr("orphan_note_off_pct", "mean"), _arr("orphan_note_off_pct", "std")
    ro_m, ro_s = _arr("repeated_note_on_pct", "mean"), _arr("repeated_note_on_pct", "std")
    ax.fill_between(x, np.maximum(0, oo_m - oo_s), oo_m + oo_s, color=TERRACOTTA, alpha=0.16, zorder=1)
    ax.plot(x, oo_m, color=TERRACOTTA, linewidth=2.2, marker="o", markersize=5.2, markerfacecolor=BG, markeredgewidth=1.7, label="Orphan NOTE_OFF (%)", zorder=3)
    ax.fill_between(x, np.maximum(0, ro_m - ro_s), ro_m + ro_s, color=TEXT_MUTED, alpha=0.14, zorder=1)
    ax.plot(x, ro_m, color=TEXT_MUTED, linewidth=2.0, linestyle="--", marker="^", markersize=5.0, markerfacecolor=BG, markeredgewidth=1.5, label="Repeated NOTE_ON (%)", zorder=2)
    ax.axhline(0.0, color=GRID, linewidth=0.8, alpha=0.6)
    ax.set_ylim(bottom=-1.0)
    ax.set_title("MIDI Syntax Error Rate", loc="left")
    ax.set_ylabel("Invalid events (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=15, ha="right", fontsize=8.0)
    ax.legend(loc="upper right", fontsize=7.6)

    # Concise temperature sweep footnote
    if temp_results:
        parts = []
        for tr in temp_results:
            t_val = tr["temperature"]
            m = tr["metrics"]
            parts.append(
                f"T={t_val:g}: KS={m['tonal_corr']['mean']:.2f}, "
                f"intJS={m['interval_js']['mean']:.2f}, "
                f"polyJS={m['polyphony_js']['mean']:.2f}, "
                f"orphanOFF={m['orphan_note_off_pct']['mean']:.1f}%"
            )
        fig.text(
            0.055,
            -0.06,
            "Best checkpoint temperature sweep  ·  " + "   |   ".join(parts),
            ha="left",
            fontsize=7.6,
            family="DejaVu Sans Mono",
            color=TEXT_MUTED,
        )

    fig.suptitle(
        "Musical & Syntactic Metrics Across Checkpoints",
        x=0.055,
        y=1.03,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.055,
        0.965,
        "Mean ± std across generated samples vs 20 real MAESTRO validation windows",
        ha="left",
        fontsize=8.5,
        family="DejaVu Sans Mono",
        color=TEXT_MUTED,
    )
    save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Extra audio clips (--render-extras)
# ---------------------------------------------------------------------------
def render_extras(
    run_dir: Path,
    maestro_dir: Path,
    best_model: MusicTransformer,
    eval_tokens: int,
    prompt_len: int,
    seed: int,
) -> dict[str, str]:
    samples_dir = run_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    # 1) Real Chopin reference (first 18 s)
    chopin_path, chopin_meta = resolve_chopin_piece(run_dir, maestro_dir)
    if chopin_path is not None and chopin_path.exists():
        chopin_notes = midi_to_notes(chopin_path)
        ref_mp3 = samples_dir / "real_chopin_reference.mp3"
        dur_s = render_notes_to_mp3(chopin_notes, ref_mp3, max_seconds=18.0)
        outputs["real_chopin_reference_mp3"] = str(ref_mp3)
        print(f"[extras] Rendered {ref_mp3} ({dur_s:.2f}s) from {chopin_meta.get('title', chopin_path.name)}", flush=True)
    else:
        print("[extras] Warning: Chopin MIDI not found; skipping real_chopin_reference.mp3", flush=True)

    # 2) Bach continuation from validation/test
    bach_path, bach_meta = resolve_bach_piece(maestro_dir)
    if bach_path is not None and bach_path.exists():
        bach_notes = midi_to_notes(bach_path)
        bach_prompt = notes_to_tokens(bach_notes)[:prompt_len]
        cont_toks = best_model.generate(
            bach_prompt,
            max_new_tokens=eval_tokens,
            temperature=0.95,
            top_p=0.92,
            seed=seed,
        )
        stem = samples_dir / "final_continuation_bach"
        np.save(f"{stem}.npy", np.asarray(cont_toks, dtype=np.uint16))
        cont_notes = tokens_to_notes(cont_toks)
        notes_to_midi(cont_notes, Path(f"{stem}.mid"))
        bach_mp3 = Path(f"{stem}.mp3")
        dur_s = render_notes_to_mp3(cont_notes, bach_mp3)

        meta_out = {
            **bach_meta,
            "prompt_len": len(bach_prompt),
            "generated_tokens": eval_tokens,
            "temperature": 0.95,
            "top_p": 0.92,
            "seed": seed,
            "audio_duration_s": round(dur_s, 3),
        }
        bach_meta_path = samples_dir / "bach_prompt_meta.json"
        bach_meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        outputs["final_continuation_bach_mp3"] = str(bach_mp3)
        outputs["bach_prompt_meta_json"] = str(bach_meta_path)
        print(
            f"[extras] Rendered {bach_mp3} ({dur_s:.2f}s) from "
            f"{bach_meta.get('composer')} — {bach_meta.get('title')}",
            flush=True,
        )
    else:
        print("[extras] Warning: Bach MIDI not found in validation/test; skipping Bach continuation", flush=True)

    return outputs


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate figures, attention maps, quantitative metrics, and extra audio clips for a trained MusicTransformer run."
    )
    p.add_argument("--run-dir", type=str, default="out/run_cpu", help="Training run directory containing checkpoints/, samples/, history.json.")
    p.add_argument("--data-dir", type=str, default="data/tokens", help="Directory containing tokenized .npy splits (validation.npy).")
    p.add_argument("--maestro-dir", type=str, default="data/maestro-v3.0.0", help="Path to MAESTRO v3.0.0 dataset directory.")
    p.add_argument("--n-eval-samples", type=int, default=8, help="Number of samples generated per checkpoint and temperature.")
    p.add_argument("--eval-tokens", type=int, default=512, help="Tokens generated per evaluation sample.")
    p.add_argument("--threads", type=int, default=6, help="Number of PyTorch CPU threads.")
    p.add_argument("--device", type=str, choices=("auto", "cuda", "cpu"), default="auto", help="Device to run analysis on.")
    p.add_argument("--prompt-len", type=int, default=128, help="Prompt token length for Bach continuation.")
    p.add_argument("--max-roll-seconds", type=float, default=15.0, help="Duration shown in piano_rolls.png.")
    p.add_argument("--seed", type=int, default=100, help="Base seed for evaluation generation (uses seed..seed+N-1).")
    p.add_argument("--render-extras", action="store_true", help="Render real_chopin_reference.mp3 and final_continuation_bach.mp3.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_theme()
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    run_dir = Path(args.run_dir)
    data_dir = Path(args.data_dir)
    maestro_dir = Path(args.maestro_dir)
    figures_dir = run_dir / "figures"
    samples_dir = run_dir / "samples"
    figures_dir.mkdir(parents=True, exist_ok=True)

    history = load_history(run_dir)
    log_train_pts = parse_train_log(run_dir)
    milestones = discover_milestone_checkpoints(run_dir)
    best_ckpt_path = resolve_best_checkpoint(run_dir)
    best_model, best_ckpt = load_model_from_checkpoint(best_ckpt_path, device)

    ckpt_args = best_ckpt.get("args", {}) or {}
    tokens_per_step = None
    if "batch_size" in ckpt_args:
        tokens_per_step = (
            int(ckpt_args["batch_size"])
            * int(ckpt_args.get("grad_accum", 1))
            * int(best_model.cfg.ctx_len)
        )

    best_entry = min(history, key=lambda r: float(r["val_loss"]))
    final_entry = history[-1]
    model_info: dict[str, object] = {
        "best_checkpoint": str(best_ckpt_path),
        "cfg": best_ckpt["cfg"],
        "num_parameters": best_model.num_parameters(),
        "best_step": int(best_entry["step"]),
        "best_val_loss": float(best_entry["val_loss"]),
        "best_val_ppl": float(best_entry["val_ppl"]),
        "final_step": int(final_entry["step"]),
        "final_val_loss": float(final_entry["val_loss"]),
        "final_val_ppl": float(final_entry["val_ppl"]),
        "final_val_note_on_loss": float(final_entry["val_note_on_loss"]),
        "tokens_seen": int(final_entry.get("tokens_seen") or (int(final_entry["step"]) * tokens_per_step if tokens_per_step else 0)),
    }

    # 1) Loss curve
    loss_fig_path = figures_dir / "loss_curve.png"
    plot_loss_curve(history, log_train_pts, milestones, tokens_per_step, model_info, loss_fig_path)
    print(f"[fig] Saved {loss_fig_path}", flush=True)

    # Load Chopin prompt / validation tokens
    val_arr = np.load(data_dir / "validation.npy")
    chopin_path, chopin_meta = resolve_chopin_piece(run_dir, maestro_dir)
    if chopin_path is not None and chopin_path.exists():
        chopin_notes = midi_to_notes(chopin_path)
        chopin_toks = notes_to_tokens(chopin_notes)
        chopin_title = f"Real MAESTRO ({chopin_meta.get('composer', 'Chopin')}, {chopin_meta.get('title', chopin_path.name)})"
        attn_source_desc = f"{chopin_meta.get('composer', 'Chopin')} — {chopin_meta.get('title', chopin_path.name)}"
    else:
        val_win = sample_validation_windows(val_arr, 1, window_len=max(512, args.eval_tokens), seed=args.seed)[0]
        chopin_toks = [int(t) for t in val_win]
        chopin_notes = tokens_to_notes(chopin_toks)
        chopin_title = "Real MAESTRO (validation slice)"
        attn_source_desc = "MAESTRO validation.npy slice"

    # 2) Piano rolls
    rolls_fig_path = figures_dir / "piano_rolls.png"
    plot_piano_rolls(run_dir, milestones, chopin_notes, chopin_title, args.max_roll_seconds, rolls_fig_path)
    print(f"[fig] Saved {rolls_fig_path}", flush=True)

    # 3) Attention maps
    attn_fig_path = figures_dir / "attention_maps.png"
    attn_meta = plot_attention_maps(best_model, device, chopin_toks, attn_source_desc, attn_fig_path, window_len=48)
    print(f"[fig] Saved {attn_fig_path}", flush=True)

    # 4) Reference distributions from 40 disjoint BOS-anchored validation windows
    all_ref_windows = sample_validation_windows(
        val_arr, n_windows=40, window_len=args.eval_tokens, seed=2025, bos_anchored=True
    )
    dist_windows = all_ref_windows[:20]
    ref_windows = all_ref_windows[20:]
    ref_int_list = []
    ref_poly_list = []
    ref_records: list[dict[str, object]] = []
    for w in dist_windows:
        toks = [int(t) for t in w]
        dists = compute_reference_distributions(toks)
        ref_int_list.append(dists["intervals"])
        ref_poly_list.append(dists["polyphony"])
    ref_intervals = np.mean(np.stack(ref_int_list, axis=0), axis=0)
    ref_polyphony = np.mean(np.stack(ref_poly_list, axis=0), axis=0)
    for w in ref_windows:
        ref_records.append(
            evaluate_tokens([int(t) for t in w], ref_intervals=ref_intervals, ref_polyphony=ref_polyphony)
        )
    maestro_ref = _aggregate_eval_records(ref_records)

    # 5) Quantitative metrics across milestone checkpoints
    checkpoint_results: list[dict[str, object]] = []
    final_step_val = milestones[-1][0] if milestones else -1
    cached_final_t095: dict[str, dict[str, float]] | None = None

    for step, raw_label, ckpt_path in milestones:
        print(f"[eval] Step {step} ({raw_label}): generating {args.n_eval_samples}x{args.eval_tokens} tokens...", flush=True)
        model, _ = load_model_from_checkpoint(ckpt_path, device)
        _, agg = _evaluate_model_samples(
            model,
            n_samples=args.n_eval_samples,
            eval_tokens=args.eval_tokens,
            temperature=0.95,
            top_p=0.92,
            base_seed=args.seed,
            ref_intervals=ref_intervals,
            ref_polyphony=ref_polyphony,
        )
        checkpoint_results.append(
            {
                "step": int(step),
                "label": raw_label,
                "display_label": pretty_milestone_name(step, raw_label),
                "checkpoint": str(ckpt_path),
                "temperature": 0.95,
                "top_p": 0.92,
                "n_samples": args.n_eval_samples,
                "eval_tokens": args.eval_tokens,
                "metrics": agg,
            }
        )
        if step == final_step_val:
            cached_final_t095 = agg

    # 6) Temperature sweep on best checkpoint (reuse cached_final_t095 only if best_step == final_step)
    temp_results: list[dict[str, object]] = []
    best_step_val = int(model_info["best_step"])
    temp_ckpt_str = str(best_ckpt_path)

    for temp in (0.7, 0.95, 1.3):
        if abs(temp - 0.95) < 1e-9 and best_step_val == final_step_val and cached_final_t095 is not None:
            agg = cached_final_t095
        else:
            print(f"[eval] Best temp sweep T={temp:g}: generating {args.n_eval_samples}x{args.eval_tokens} tokens...", flush=True)
            _, agg = _evaluate_model_samples(
                best_model,
                n_samples=args.n_eval_samples,
                eval_tokens=args.eval_tokens,
                temperature=temp,
                top_p=0.92,
                base_seed=args.seed,
                ref_intervals=ref_intervals,
                ref_polyphony=ref_polyphony,
            )
        temp_results.append(
            {
                "temperature": float(temp),
                "top_p": 0.92,
                "checkpoint": temp_ckpt_str,
                "n_samples": args.n_eval_samples,
                "eval_tokens": args.eval_tokens,
                "metrics": agg,
            }
        )

    metrics_fig_path = figures_dir / "metrics_progression.png"
    plot_metrics_progression(checkpoint_results, temp_results, maestro_ref, metrics_fig_path)
    print(f"[fig] Saved {metrics_fig_path}", flush=True)

    # 7) Optional extra audio clips
    extra_outputs: dict[str, str] = {}
    if args.render_extras:
        extra_outputs = render_extras(
            run_dir=run_dir,
            maestro_dir=maestro_dir,
            best_model=best_model,
            eval_tokens=args.eval_tokens,
            prompt_len=args.prompt_len,
            seed=args.seed,
        )

    # Collect existing audio sample paths
    audio_files = sorted(str(p) for p in samples_dir.glob("*.mp3")) if samples_dir.exists() else []
    summary: dict[str, object] = {
        "run_dir": str(run_dir),
        "model": model_info,
        "maestro_reference": {
            "n_windows": len(ref_windows),
            "window_len": args.eval_tokens,
            "metrics": maestro_ref,
        },
        "checkpoints": checkpoint_results,
        "temperature_sweep": temp_results,
        "attention_maps": attn_meta,
        "figures": {
            "loss_curve": str(loss_fig_path),
            "piano_rolls": str(rolls_fig_path),
            "attention_maps": str(attn_fig_path),
            "metrics_progression": str(metrics_fig_path),
        },
        "audio_samples": audio_files,
        "extras": extra_outputs,
    }
    summary_path = run_dir / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
