"""Event-based MIDI tokenizer (Music Transformer style) for MAESTRO v3.0.0.

Vocabulary (274 tokens):
  0        : <PAD>
  1        : <BOS>
  2..89    : NOTE_ON(21..108)   (88 piano keys)
  90..177  : NOTE_OFF(21..108)  (88 piano keys)
  178..257 : TIME_SHIFT(1..80)  (20 ms steps, up to 1.6 s)
  258..273 : VELOCITY(0..15)    (16 quantized velocity bins)
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mido
import numpy as np

MIN_PITCH = 21
MAX_PITCH = 108
NUM_PITCHES = MAX_PITCH - MIN_PITCH + 1  # 88

TIME_STEP_MS = 20
MAX_TIME_SHIFT = 80  # 1600 ms
NUM_VEL_BINS = 16

PAD_ID = 0
BOS_ID = 1
NOTE_ON_OFFSET = 2
NOTE_OFF_OFFSET = NOTE_ON_OFFSET + NUM_PITCHES  # 90
TIME_SHIFT_OFFSET = NOTE_OFF_OFFSET + NUM_PITCHES  # 178
VELOCITY_OFFSET = TIME_SHIFT_OFFSET + MAX_TIME_SHIFT  # 258
VOCAB_SIZE = VELOCITY_OFFSET + NUM_VEL_BINS  # 274


@dataclass
class NoteEvent:
    pitch: int
    velocity: int
    start: float  # seconds
    end: float    # seconds


def token_name(tok: int) -> str:
    if tok == PAD_ID:
        return "<PAD>"
    if tok == BOS_ID:
        return "<BOS>"
    if NOTE_ON_OFFSET <= tok < NOTE_OFF_OFFSET:
        return f"ON_{tok - NOTE_ON_OFFSET + MIN_PITCH}"
    if NOTE_OFF_OFFSET <= tok < TIME_SHIFT_OFFSET:
        return f"OFF_{tok - NOTE_OFF_OFFSET + MIN_PITCH}"
    if TIME_SHIFT_OFFSET <= tok < VELOCITY_OFFSET:
        ms = (tok - TIME_SHIFT_OFFSET + 1) * TIME_STEP_MS
        return f"DT_{ms}ms"
    if VELOCITY_OFFSET <= tok < VOCAB_SIZE:
        return f"VEL_{tok - VELOCITY_OFFSET}"
    return f"UNK_{tok}"


def midi_to_notes(midi_path: Path) -> list[NoteEvent]:
    """Parse MIDI into NoteEvents with sustain pedal (CC64) baked into note-offs."""
    mid = mido.MidiFile(str(midi_path))
    active: dict[int, tuple[float, int]] = {}  # pitch -> (start_s, vel)
    sustained: dict[int, tuple[float, int]] = {}
    pedal_down = False
    notes: list[NoteEvent] = []
    t = 0.0

    for msg in mid:
        t += msg.time
        if msg.type == "control_change" and msg.control == 64:
            new_down = msg.value >= 64
            if pedal_down and not new_down:
                for p, (st, vel) in sustained.items():
                    if t > st:
                        notes.append(NoteEvent(p, vel, st, t))
                sustained.clear()
            pedal_down = new_down
        elif msg.type == "note_on" and msg.velocity > 0:
            p = msg.note
            if not (MIN_PITCH <= p <= MAX_PITCH):
                continue
            # If pitch already sounding or sustained, close previous instance first
            if p in active:
                st, vel = active.pop(p)
                if t > st:
                    notes.append(NoteEvent(p, vel, st, t))
            if p in sustained:
                st, vel = sustained.pop(p)
                if t > st:
                    notes.append(NoteEvent(p, vel, st, t))
            active[p] = (t, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            p = msg.note
            if p in active:
                st, vel = active.pop(p)
                if pedal_down:
                    sustained[p] = (st, vel)
                elif t > st:
                    notes.append(NoteEvent(p, vel, st, t))

    for d in (active, sustained):
        for p, (st, vel) in d.items():
            end_t = max(t, st + 0.05)
            notes.append(NoteEvent(p, vel, st, end_t))

    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def notes_to_tokens(notes: Iterable[NoteEvent]) -> list[int]:
    """Convert NoteEvents into a discrete token sequence."""
    events: list[tuple[float, int, int, int]] = []  # (time_s, kind: 0=off 1=on, pitch, vel)
    for n in notes:
        if not (MIN_PITCH <= n.pitch <= MAX_PITCH):
            continue
        events.append((n.start, 1, n.pitch, n.velocity))
        events.append((max(n.end, n.start + 0.02), 0, n.pitch, 0))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    tokens: list[int] = [BOS_ID]
    cur_t = 0.0
    last_vel_bin = -1

    for ev_t, kind, pitch, vel in events:
        dt_ms = int(round((ev_t - cur_t) * 1000.0))
        if dt_ms >= TIME_STEP_MS:
            steps = dt_ms // TIME_STEP_MS
            while steps > 0:
                chunk = min(steps, MAX_TIME_SHIFT)
                tokens.append(TIME_SHIFT_OFFSET + chunk - 1)
                steps -= chunk
            cur_t += (dt_ms // TIME_STEP_MS) * (TIME_STEP_MS / 1000.0)

        if kind == 1:
            vel_bin = min(NUM_VEL_BINS - 1, vel * NUM_VEL_BINS // 128)
            if vel_bin != last_vel_bin:
                tokens.append(VELOCITY_OFFSET + vel_bin)
                last_vel_bin = vel_bin
            tokens.append(NOTE_ON_OFFSET + (pitch - MIN_PITCH))
        else:
            tokens.append(NOTE_OFF_OFFSET + (pitch - MIN_PITCH))

    return tokens


def tokens_to_notes(tokens: Iterable[int]) -> list[NoteEvent]:
    """Decode token sequence back into NoteEvents."""
    t = 0.0
    cur_vel = 80
    active: dict[int, tuple[float, int]] = {}
    notes: list[NoteEvent] = []

    for tok in tokens:
        if NOTE_ON_OFFSET <= tok < NOTE_OFF_OFFSET:
            p = tok - NOTE_ON_OFFSET + MIN_PITCH
            if p in active:
                st, vel = active.pop(p)
                if t > st:
                    notes.append(NoteEvent(p, vel, st, min(t, st + 6.0)))
            active[p] = (t, cur_vel)
        elif NOTE_OFF_OFFSET <= tok < TIME_SHIFT_OFFSET:
            p = tok - NOTE_OFF_OFFSET + MIN_PITCH
            if p in active:
                st, vel = active.pop(p)
                notes.append(NoteEvent(p, vel, st, max(t, st + 0.04)))
        elif TIME_SHIFT_OFFSET <= tok < VELOCITY_OFFSET:
            ms = (tok - TIME_SHIFT_OFFSET + 1) * TIME_STEP_MS
            t += ms / 1000.0
        elif VELOCITY_OFFSET <= tok < VOCAB_SIZE:
            vel_bin = tok - VELOCITY_OFFSET
            cur_vel = int((vel_bin + 0.5) * (128 / NUM_VEL_BINS))

    for p, (st, vel) in active.items():
        notes.append(NoteEvent(p, vel, st, max(t + 0.25, st + 0.25)))

    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def notes_to_midi(notes: list[NoteEvent], out_path: Path, bpm: int = 120) -> None:
    """Save NoteEvents to a standard Type-0 MIDI file."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    tempo = mido.bpm2tempo(bpm)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    track.append(mido.Message("program_change", program=0, time=0))

    raw: list[tuple[float, int, int, int]] = []
    for n in notes:
        raw.append((n.start, 1, n.pitch, max(1, min(127, n.velocity))))
        raw.append((max(n.end, n.start + 0.03), 0, n.pitch, 0))
    raw.sort(key=lambda e: (e[0], e[1], e[2]))

    last_tick = 0
    for ev_t, kind, pitch, vel in raw:
        tick = int(round(mido.second2tick(ev_t, mid.ticks_per_beat, tempo)))
        delta = max(0, tick - last_tick)
        last_tick = tick
        if kind == 1:
            track.append(mido.Message("note_on", note=pitch, velocity=vel, time=delta))
        else:
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=delta))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))


def _tokenize_one(args: tuple[str, str, str]) -> tuple[str, str, list[int]]:
    split, comp, midi_path = args
    notes = midi_to_notes(Path(midi_path))
    return split, comp, notes_to_tokens(notes)


def prepare_maestro(maestro_dir: Path, out_dir: Path, workers: int = 10) -> dict[str, int]:
    """Tokenize all MAESTRO v3.0.0 splits in parallel into compact uint16 .npy arrays."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = maestro_dir / "maestro-v3.0.0.csv"
    splits: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    composers: dict[str, int] = {}

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    jobs = [
        (row["split"], row["canonical_composer"], str(maestro_dir / row["midi_filename"]))
        for row in rows
    ]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (split, comp, toks) in enumerate(ex.map(_tokenize_one, jobs, chunksize=8)):
            composers[comp] = composers.get(comp, 0) + 1
            splits[split].extend(toks)
            counts[split] += 1
            if (i + 1) % 200 == 0 or (i + 1) == len(rows):
                print(f"Tokenized {i + 1}/{len(rows)} pieces...", flush=True)

    stats: dict[str, int] = {}
    for split, toks in splits.items():
        arr = np.asarray(toks, dtype=np.uint16)
        np.save(out_dir / f"{split}.npy", arr)
        stats[f"{split}_tokens"] = int(arr.size)
        stats[f"{split}_pieces"] = counts[split]

    top_composers = sorted(composers.items(), key=lambda kv: -kv[1])[:12]
    meta = {"vocab_size": VOCAB_SIZE, "stats": stats, "top_composers": top_composers}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    base = Path("/home/xoel/Proyectos/maestro-transformer")
    stats = prepare_maestro(base / "data/maestro-v3.0.0", base / "data/tokens")
    print("Done:", json.dumps(stats, indent=2))
