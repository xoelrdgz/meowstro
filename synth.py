"""Acoustic piano synthesizer -> MP3.

Uses FluidSynth + a General MIDI grand piano SoundFont (FluidR3_GM.sf2) when
available, and falls back to the built-in NumPy additive piano synthesizer
(harmonics + inharmonicity + stereo panning + Schroeder comb reverb).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from tokenizer import NoteEvent, notes_to_midi

SR = 44100
PEAK_TARGET = 0.85  # -1.5 dBFS
FADE_OUT_S = 0.35
DEFAULT_SOUNDFONTS = (
    Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
    Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
)


def find_soundfont(soundfont: Path | str | None = None) -> Path | None:
    """Return the SoundFont path to use, checking explicit override and common defaults."""
    if soundfont is not None:
        candidate = Path(soundfont)
        return candidate if candidate.is_file() else None
    for candidate in DEFAULT_SOUNDFONTS:
        if candidate.is_file():
            return candidate
    return None


def _encode_mp3(wav_path: Path, mp3_path: Path) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)],
        check=True,
    )


def _wav_to_float_stereo(data: np.ndarray) -> np.ndarray:
    """Normalize loaded WAV samples to float32 stereo in [-1, 1]."""
    if np.issubdtype(data.dtype, np.integer):
        scale = float(max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max))
        buf = data.astype(np.float32) / scale
    else:
        buf = data.astype(np.float32, copy=True)

    if buf.ndim == 1:
        buf = np.column_stack([buf, buf])
    elif buf.shape[1] == 1:
        buf = np.repeat(buf, 2, axis=1)
    elif buf.shape[1] > 2:
        buf = buf[:, :2]
    return buf


def _render_with_fluidsynth(
    clipped: list[NoteEvent],
    mp3_path: Path,
    max_seconds: float,
    sf2_path: Path,
) -> float:
    """Render clipped NoteEvents via FluidSynth + SoundFont, normalize to -1.5 dBFS, encode MP3."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        tmp_mid = tmp_dir / "in.mid"
        tmp_wav = tmp_dir / "raw.wav"
        norm_wav = tmp_dir / "norm.wav"

        notes_to_midi(clipped, tmp_mid)

        cmd = [
            "fluidsynth",
            "-ni",
            "-F", str(tmp_wav),
            "-r", str(SR),
            "-g", "0.8",
            "-R", "1",
            "-o", "synth.reverb.room-size=0.55",
            "-o", "synth.reverb.damp=0.45",
            "-o", "synth.reverb.level=0.35",
            str(sf2_path),
            str(tmp_mid),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_wav.is_file():
            raise RuntimeError(
                f"FluidSynth failed (code {res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )

        sr, raw = wavfile.read(str(tmp_wav))
        buf = _wav_to_float_stereo(raw)

        max_samples = int((max_seconds + 2.0) * sr)
        if buf.shape[0] > max_samples:
            buf = buf[:max_samples].copy()
            fade_n = min(int(FADE_OUT_S * sr), buf.shape[0])
            if fade_n > 0:
                fade = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
                buf[-fade_n:] *= fade

        peak = float(np.max(np.abs(buf))) if buf.size else 0.0
        if peak > 1e-6:
            buf = buf * (PEAK_TARGET / peak)

        pcm = np.clip(buf * 32767.0, -32768.0, 32767.0).astype(np.int16)
        wavfile.write(str(norm_wav), sr, pcm)
        _encode_mp3(norm_wav, mp3_path)
        return buf.shape[0] / sr


def _piano_voice(pitch: int, velocity: int, duration: float) -> np.ndarray:
    """Synthesize a single piano note with realistic decay and velocity-dependent brightness."""
    freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
    vel_norm = np.clip(velocity / 127.0, 0.08, 1.0)
    release = 0.35 + 0.55 * max(0.0, (72 - pitch) / 51.0)
    total_dur = min(duration + release, 6.0)
    n = int(total_dur * SR)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)

    t = np.arange(n, dtype=np.float32) / SR

    # Pitch-dependent natural string decay (bass rings longer, treble decays faster)
    base_tau = 2.6 * (0.5 ** ((pitch - 48) / 24.0))
    base_tau = float(np.clip(base_tau, 0.35, 5.5))

    # Piano string stiffness inharmonicity
    B = 0.00012 * (2.0 ** ((pitch - 60) / 18.0))
    brightness = 0.45 + 0.95 * (vel_norm ** 1.2)

    # Harmonics (1..7)
    base_amps = [1.0, 0.42, 0.22, 0.12, 0.065, 0.035, 0.018]
    sig = np.zeros(n, dtype=np.float32)
    for k, a0 in enumerate(base_amps, start=1):
        fk = freq * k * np.sqrt(1.0 + B * (k ** 2))
        if fk >= SR * 0.45:
            break
        # Higher harmonics decay faster and scale with velocity
        tau_k = base_tau / (1.0 + 0.48 * (k - 1))
        amp_k = a0 * (brightness ** (0.35 * (k - 1)))
        # Subtle unison string detuning on fundamental & 2nd harmonic
        if k <= 2:
            sig += (0.55 * amp_k) * np.sin(2.0 * np.pi * fk * t) * np.exp(-t / tau_k)
            sig += (0.45 * amp_k) * np.sin(2.0 * np.pi * (fk * 1.0009) * t) * np.exp(-t / (tau_k * 1.05))
        else:
            sig += amp_k * np.sin(2.0 * np.pi * fk * t) * np.exp(-t / tau_k)

    # Soft hammer strike transient (filtered click)
    hammer = np.exp(-t / 0.006) * np.sin(2.0 * np.pi * min(freq * 3.5, 4500.0) * t)
    sig += 0.08 * vel_norm * hammer

    # Attack envelope (4 ms) + damper release after key-off
    attack_n = min(int(0.004 * SR), n)
    if attack_n > 0:
        sig[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)

    off_idx = min(int(duration * SR), n)
    if off_idx < n:
        rel_t = np.arange(n - off_idx, dtype=np.float32) / SR
        damper_tau = 0.09 + 0.08 * max(0.0, (60 - pitch) / 39.0)
        sig[off_idx:] *= np.exp(-rel_t / damper_tau)

    # Soft 10 ms linear fade-out to avoid clicks if truncated at 6.0 s
    fade_n = min(int(0.010 * SR), n)
    if fade_n > 0:
        sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    # Overall loudness scaling
    gain = 0.22 * (vel_norm ** 1.35) * (0.85 + 0.25 * (1.0 - np.clip((pitch - 21) / 87.0, 0.0, 1.0)))
    return (sig * gain).astype(np.float32)


def _add_reverb(stereo: np.ndarray, wet: float = 0.22) -> np.ndarray:
    """Light concert-hall stereo reverb using parallel Schroeder comb delays."""
    delays_ms = [29.7, 37.1, 41.1, 43.7, 53.3, 61.9]
    decays = [0.48, 0.44, 0.41, 0.38, 0.34, 0.30]
    out = stereo.copy()
    n = stereo.shape[0]
    reverb = np.zeros_like(stereo)
    for i, (d_ms, g) in enumerate(zip(delays_ms, decays)):
        d = int(d_ms * SR / 1000.0)
        if d >= n:
            continue
        ch = i % 2
        other = 1 - ch
        # Two feedback taps for warm tail without heavy Python loop
        reverb[d:, ch] += g * stereo[:-d, ch]
        reverb[d:, other] += (g * 0.5) * stereo[:-d, ch]
        if 2 * d < n:
            reverb[2 * d:, ch] += (g * g) * stereo[:-2 * d, ch]
        if 3 * d < n:
            reverb[3 * d:, other] += (g ** 3) * stereo[:-3 * d, ch]
    return (1.0 - wet) * out + wet * reverb


def _render_with_numpy(clipped: list[NoteEvent], mp3_path: Path, max_seconds: float) -> float:
    """Fallback NumPy additive piano synthesizer -> stereo 192kbps MP3."""
    total_s = min(max(n.end for n in clipped) + 1.5, max_seconds + 2.0)
    buf = np.zeros((int(total_s * SR) + SR, 2), dtype=np.float32)

    for n in clipped:
        dur = min(max(n.end - n.start, 0.04), max_seconds - n.start + 0.5)
        voice = _piano_voice(n.pitch, n.velocity, dur)
        st = int(n.start * SR)
        end = min(st + len(voice), buf.shape[0])
        if end <= st:
            continue
        # Natural stereo piano panning: bass left (-0.35), treble right (+0.35)
        pan = ((n.pitch - 21) / 87.0 - 0.5) * 0.7
        l_gain = np.cos((pan + 1.0) * np.pi / 4.0)
        r_gain = np.sin((pan + 1.0) * np.pi / 4.0)
        seg = voice[: end - st]
        buf[st:end, 0] += seg * l_gain
        buf[st:end, 1] += seg * r_gain

    buf = _add_reverb(buf, wet=0.22)
    # Soft-clip + normalize to -1.5 dBFS
    buf = np.tanh(buf * 1.15)
    peak = float(np.max(np.abs(buf)))
    if peak > 1e-6:
        buf = buf * (PEAK_TARGET / peak)

    # Trim trailing silence
    actual_len = min(int((max(n.end for n in clipped) + 1.2) * SR), buf.shape[0])
    buf = buf[:actual_len]
    pcm = (buf * 32767.0).astype(np.int16)

    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        wavfile.write(tmp.name, SR, pcm)
        _encode_mp3(Path(tmp.name), mp3_path)
    return actual_len / SR


def render_notes_to_mp3(
    notes: list[NoteEvent],
    mp3_path: Path,
    max_seconds: float = 35.0,
    soundfont: Path | str | None = None,
) -> float:
    """Render NoteEvents to a stereo 192kbps MP3 file. Returns duration in seconds.

    Prefers FluidSynth with a grand piano SoundFont (FluidR3_GM.sf2) when both
    the `fluidsynth` binary and SoundFont file are available; otherwise falls
    back to the built-in NumPy additive piano synthesizer.
    """
    mp3_path = Path(mp3_path)
    clipped = [
        NoteEvent(
            pitch=n.pitch,
            velocity=n.velocity,
            start=n.start,
            end=max(min(n.end, max_seconds + 0.5), n.start + 0.03),
        )
        for n in notes
        if n.start < max_seconds
    ]
    if not clipped:
        raise ValueError("No notes to synthesize")

    sf2_path = find_soundfont(soundfont)
    if sf2_path is not None and shutil.which("fluidsynth") is not None:
        return _render_with_fluidsynth(clipped, mp3_path, max_seconds, sf2_path)
    return _render_with_numpy(clipped, mp3_path, max_seconds)
