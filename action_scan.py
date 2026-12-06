"""Where is the action in a long stream? A whole-VOD scan without decoding it.

The stream pickers start from the transcript, so a chase, a crash or a
shootout with little talking never reaches the shortlist, and the vision
pass that would recognise it never watches it. This finds those stretches
from two signals that cost no video decode:

- motion: the bytes of every non-key video packet per second (ffprobe reads
  the container only). An encoder spends bits on change: a chase, explosions
  and a shaking camera cost several times a static cutscene or a menu.
- loudness: the RMS level of the audio per second (8 kHz mono): gunfire,
  crashes and explosions are loud.

Each is scaled to the stream's own median and spread (``robust_z``),
averaged, smoothed over ``SMOOTH_SECONDS`` (``action_curve``), and the best
``n`` peaks at least ``MIN_GAP`` apart become stretches the stream vision pass
watches next to the transcript's (``peak_stretches``). Speech syllables were
tried as transient onsets and dropped: they fire on dialogue as much as on
gunfire. Measured on a 6 h GTA stream: a helicopter attack at the 96th
percentile and a car crash at the 88th, cutscenes at the 6th-8th, an escort
walk at the 20th. ``STREAM_ACTION_STRETCHES=n`` (the Shorts runner sets it)
turns it on; 0 or unset leaves the vision pass on the transcript's stretches.

The two reads run in parallel (~2.5 min for 6 h, mostly reading the file),
in a process of their own (``start``): parsing 1.3 M packet lines in a thread
of main.py held the interpreter lock and stretched the Gemini window scoring
running beside it from ~2 to ~12 minutes.
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SMOOTH_SECONDS = 20
MIN_GAP = 150          # s between two peaks
HALF_SPAN = 60         # s watched either side of a peak
AUDIO_RATE = 8000
DEFAULT_STRETCHES = 15


def stretches_wanted() -> int:
    try:
        return max(0, int(os.environ.get("STREAM_ACTION_STRETCHES") or 0))
    except ValueError:
        return 0


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #

def packet_motion(lines, duration):
    """Bytes of non-key video packets per whole second from ffprobe CSV lines
    ``pts_time,size,flags``."""
    n = int(max(0.0, float(duration))) + 1
    out = np.zeros(n)
    for line in lines:
        p = line.strip().split(",")
        if len(p) < 3 or "K" in p[2]:
            continue
        try:
            t, b = float(p[0]), int(p[1])
        except ValueError:
            continue
        if 0 <= t < n:
            out[int(t)] += b
    return out


def rms_db(samples):
    """dB of the RMS of int16 ``samples`` (1 added so silence is finite)."""
    x = np.asarray(samples, dtype=np.float32)
    return float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1.0)) if len(x) else 0.0


def robust_z(x):
    """(x - median) / IQR, the IQR floored so a flat signal stays near 0."""
    x = np.asarray(x, dtype=float)
    if not len(x):
        return x
    q1, q3 = np.percentile(x, [25, 75])
    return (x - np.median(x)) / max(q3 - q1, 1e-6)


def action_curve(motion, loudness, smooth=SMOOTH_SECONDS):
    """Per-second action: mean of the two robust z-scores, smoothed (centred
    moving average). Lengths are cut to the shorter of the two."""
    n = min(len(motion), len(loudness))
    if n == 0:
        return np.zeros(0)
    raw = (robust_z(motion[:n]) + robust_z(loudness[:n])) / 2.0
    k = max(1, min(int(smooth), n))
    return np.convolve(raw, np.ones(k) / k, mode="same")


def overlaps(t, spans, margin=0.0):
    return any(s - margin <= t <= e + margin for s, e in spans)


def pick_peaks(curve, n, min_gap=MIN_GAP, exclude=(), margin=HALF_SPAN):
    """Seconds of the ``n`` highest points of ``curve`` at least ``min_gap``
    apart, skipping any within ``margin`` of an ``exclude`` span (stretches
    already watched). Best first."""
    picked = []
    if n <= 0:
        return picked
    for i in np.argsort(-np.asarray(curve)):
        i = int(i)
        if overlaps(i, exclude, margin):
            continue
        if all(abs(i - j) >= min_gap for j in picked):
            picked.append(i)
            if len(picked) >= n:
                break
    return picked


def peak_stretches(peaks, duration, half=HALF_SPAN):
    """``(start, end)`` around each peak, clamped to the video, time order."""
    total = float(duration)
    return sorted((round(max(0.0, p - half), 3), round(min(total, p + half), 3))
                  for p in peaks)


def percentile_of(curve, start, end):
    """Where the mean action of [start, end] ranks in the stream, 0-100."""
    curve = np.asarray(curve)
    seg = curve[int(start):int(end) + 1]
    if not len(seg) or not len(curve):
        return None
    return round(float((curve < seg.mean()).mean() * 100), 1)


# --------------------------------------------------------------------------- #
# Reading the source
# --------------------------------------------------------------------------- #

def read_motion(video_path, duration):
    proc = subprocess.Popen(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,size,flags", "-of", "csv=p=0", video_path],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
    try:
        return packet_motion(proc.stdout, duration)
    finally:
        proc.stdout.close()
        proc.wait()


def read_loudness(video_path, duration):
    """dB per second of the audio, streamed (a 6 h track is ~350 MB raw)."""
    n = int(max(0.0, float(duration))) + 1
    out = np.zeros(n)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", video_path, "-vn", "-ac", "1",
         "-ar", str(AUDIO_RATE), "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunk = AUDIO_RATE * 2
    try:
        for sec in range(n):
            buf = proc.stdout.read(chunk)
            if not buf:
                break
            out[sec] = rms_db(np.frombuffer(buf[:len(buf) // 2 * 2], dtype=np.int16))
    finally:
        proc.stdout.close()
        proc.wait()
    return out


def scan(video_path, duration):
    """The per-second action curve of the whole source, or None."""
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            m = pool.submit(read_motion, video_path, duration)
            a = pool.submit(read_loudness, video_path, duration)
            motion, loud = m.result(), a.result()
    except Exception as e:
        print(f"   💥 Action scan failed ({type(e).__name__}: {e}).")
        return None
    if not motion.any() or not loud.any():
        print("   💥 Action scan: no motion or no audio read; skipped.")
        return None
    return action_curve(motion, loud)


class Scan:
    """A scan running in its own process (``start``); ``result()`` waits for
    it and returns the curve, or None when it failed."""

    def __init__(self, proc, out_path):
        self.proc, self.out_path = proc, out_path

    def result(self):
        try:
            code = self.proc.wait()
            if code != 0 or not os.path.getsize(self.out_path):
                return None
            return np.load(self.out_path)
        except Exception as e:
            print(f"   💥 Action scan unreadable ({type(e).__name__}: {e}).")
            return None
        finally:
            try:
                os.remove(self.out_path)
            except OSError:
                pass


def start(video_path, duration, popen=subprocess.Popen):
    """Start ``scan`` in a child process (this file run as a script)."""
    fd, out = tempfile.mkstemp(prefix="action-scan-", suffix=".npy")
    os.close(fd)
    proc = popen([sys.executable, os.path.abspath(__file__), str(video_path),
                  str(float(duration)), out])
    return Scan(proc, out)


if __name__ == "__main__":
    _curve = scan(sys.argv[1], float(sys.argv[2]))
    if _curve is None:
        sys.exit(1)
    np.save(sys.argv[3], _curve)
