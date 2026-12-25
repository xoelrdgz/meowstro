"""Reusable musical and syntactic evaluation metrics for generated MIDI token sequences."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from tokenizer import (
    MIN_PITCH,
    NOTE_OFF_OFFSET,
    NOTE_ON_OFFSET,
    TIME_SHIFT_OFFSET,
    NoteEvent,
    tokens_to_notes,
)

# Krumhansl-Schmuckler key-finding profiles (C major and C minor)
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_PITCH_CLASSES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Precompute all 24 normalized profiles
_KS_PROFILES: list[tuple[str, np.ndarray]] = []
for _shift, _name in enumerate(_PITCH_CLASSES):
    _KS_PROFILES.append((f"{_name} major", np.roll(_KS_MAJOR, _shift)))
    _KS_PROFILES.append((f"{_name} minor", np.roll(_KS_MINOR, _shift)))


def tonal_consistency(notes: Iterable[NoteEvent]) -> dict[str, float | str]:
    """Max Pearson correlation with the 24 Krumhansl-Schmuckler profiles, duration-weighted."""
    pc_dur = np.zeros(12, dtype=np.float64)
    for n in notes:
        dur = max(0.0, float(n.end - n.start))
        if dur > 0.0:
            pc_dur[int(n.pitch) % 12] += dur

    total = float(pc_dur.sum())
    if total <= 0.0 or np.std(pc_dur) < 1e-12:
        return {"max_corr": 0.0, "best_key": "none"}

    x = pc_dur - pc_dur.mean()
    x_norm = float(np.linalg.norm(x))
    best_corr = -1.0
    best_key = "none"
    for name, prof in _KS_PROFILES:
        y = prof - prof.mean()
        denom = x_norm * float(np.linalg.norm(y))
        corr = float(np.dot(x, y) / denom) if denom > 0.0 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_key = name
    return {"max_corr": best_corr, "best_key": best_key}


def melodic_interval_distribution(notes: list[NoteEvent], max_abs: int = 24) -> np.ndarray:
    """Normalized histogram of consecutive melodic pitch intervals in [-max_abs, max_abs]."""
    num_bins = 2 * max_abs + 1
    hist = np.zeros(num_bins, dtype=np.float64)
    if len(notes) < 2:
        return hist

    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    pitches = np.array([n.pitch for n in ordered], dtype=np.int32)
    diffs = np.clip(np.diff(pitches), -max_abs, max_abs) + max_abs
    counts = np.bincount(diffs, minlength=num_bins)
    hist = counts.astype(np.float64)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def polyphony_distribution(notes: Iterable[NoteEvent], max_poly: int = 16) -> np.ndarray:
    """Exact duration-weighted histogram of simultaneous sounding notes in [0, max_poly]."""
    events: list[tuple[float, int]] = []
    for n in notes:
        if n.end > n.start:
            events.append((float(n.start), 1))
            events.append((float(n.end), -1))

    hist = np.zeros(max_poly + 1, dtype=np.float64)
    if not events:
        return hist

    events.sort(key=lambda e: (e[0], e[1]))
    active = 0
    prev_t = events[0][0]
    for t, delta in events:
        dt = t - prev_t
        if dt > 0.0:
            hist[min(active, max_poly)] += dt
            prev_t = t
        active = max(0, active + delta)

    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray, base: float = 2.0, eps: float = 1e-12) -> float:
    """Symmetric Jensen-Shannon divergence between two distributions (in [0, 1] for base=2)."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Distribution shape mismatch: {p_arr.shape} vs {q_arr.shape}")

    p_sum = float(p_arr.sum())
    q_sum = float(q_arr.sum())
    if p_sum <= 0.0 or q_sum <= 0.0:
        return 1.0

    p_norm = p_arr / p_sum
    q_norm = q_arr / q_sum
    m = 0.5 * (p_norm + q_norm)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * (np.log(a[mask] + eps) - np.log(b[mask] + eps))))

    js = 0.5 * (_kl(p_norm, m) + _kl(q_norm, m))
    if base != np.e:
        js /= float(np.log(base))
    return float(max(0.0, js))


def midi_syntax_diagnostics(tokens: Iterable[int]) -> dict[str, float | int]:
    """Count orphan NOTE_OFFs, repeated NOTE_ONs, and unclosed notes in a token sequence."""
    active: set[int] = set()
    total_on = 0
    total_off = 0
    orphan_off = 0
    repeated_on = 0

    for tok_raw in tokens:
        tok = int(tok_raw)
        if NOTE_ON_OFFSET <= tok < NOTE_OFF_OFFSET:
            pitch = tok - NOTE_ON_OFFSET + MIN_PITCH
            total_on += 1
            if pitch in active:
                repeated_on += 1
            else:
                active.add(pitch)
        elif NOTE_OFF_OFFSET <= tok < TIME_SHIFT_OFFSET:
            pitch = tok - NOTE_OFF_OFFSET + MIN_PITCH
            total_off += 1
            if pitch not in active:
                orphan_off += 1
            else:
                active.remove(pitch)

    return {
        "total_note_on": total_on,
        "total_note_off": total_off,
        "orphan_note_off": orphan_off,
        "orphan_note_off_pct": (100.0 * orphan_off / total_off) if total_off > 0 else 0.0,
        "repeated_note_on": repeated_on,
        "repeated_note_on_pct": (100.0 * repeated_on / total_on) if total_on > 0 else 0.0,
        "unclosed_notes": len(active),
    }


def compute_reference_distributions(
    tokens: Iterable[int],
    max_abs_interval: int = 24,
    max_poly: int = 16,
) -> dict[str, np.ndarray]:
    """Compute interval and polyphony reference distributions from a real MAESTRO token slice."""
    notes = tokens_to_notes(tokens)
    return {
        "intervals": melodic_interval_distribution(notes, max_abs=max_abs_interval),
        "polyphony": polyphony_distribution(notes, max_poly=max_poly),
    }


def evaluate_tokens(
    tokens: Iterable[int],
    ref_intervals: np.ndarray | None = None,
    ref_polyphony: np.ndarray | None = None,
    max_abs_interval: int = 24,
    max_poly: int = 16,
) -> dict[str, object]:
    """Compute tonal consistency, interval/polyphony stats, JS divergences, and MIDI syntax diagnostics."""
    tok_list = [int(t) for t in tokens]
    notes = tokens_to_notes(tok_list)
    tonal = tonal_consistency(notes)
    intervals = melodic_interval_distribution(notes, max_abs=max_abs_interval)
    polyphony = polyphony_distribution(notes, max_poly=max_poly)
    syntax = midi_syntax_diagnostics(tok_list)

    mean_poly = float(np.dot(polyphony, np.arange(len(polyphony), dtype=np.float64)))
    res: dict[str, object] = {
        "n_tokens": len(tok_list),
        "n_notes": len(notes),
        "tonal_corr": tonal["max_corr"],
        "best_key": tonal["best_key"],
        "mean_polyphony": mean_poly,
        "syntax": syntax,
        "intervals": intervals,
        "polyphony": polyphony,
    }
    if ref_intervals is not None:
        res["interval_js"] = jensen_shannon_divergence(intervals, ref_intervals)
    if ref_polyphony is not None:
        res["polyphony_js"] = jensen_shannon_divergence(polyphony, ref_polyphony)
    return res
