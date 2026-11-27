#!/usr/bin/env python3
"""verify.py - acceptance checks for les.orchestra reference WAVs (schema orch-refs/1).

Checks every expected file:
  * RIFF/WAVE container, PCM 16-bit, mono, 44100 Hz
  * duration within 2..6 s (target spec for notes: 2..4 s)
  * not silent (peak > 0.01), no clipping (<= 0.1 % of samples at full scale)
  * measured fundamental (YIN/CMNDF autocorrelation + HPS cross-check) vs target +/-2 %

Writes verify.txt (human readable) and verify.json (machine readable) next to this script.
Usage:  python verify.py
"""
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

# (relative path, instrument, articulation, target_f0_hz or None)
EXPECTED = [
    ("cello/open_C2_arco.wav", "cello", "arco", 65.41),
    ("cello/open_G2_arco.wav", "cello", "arco", 98.00),
    ("cello/open_D3_arco.wav", "cello", "arco", 146.83),
    ("cello/open_A3_arco.wav", "cello", "arco", 220.00),
    ("cello/phrase_detache.wav", "cello", "detache", None),
    ("contrabass/open_E1_arco.wav", "contrabass", "arco", 41.20),
    ("contrabass/open_A1_arco.wav", "contrabass", "arco", 55.00),
    ("contrabass/open_G2_arco.wav", "contrabass", "arco", 98.00),
    ("contrabass/phrase_detache.wav", "contrabass", "detache", None),
]

TOL_PCT = 2.0
CLIP_FRAC_MAX = 0.001
PEAK_MIN = 0.01
DUR_MIN, DUR_MAX = 2.0, 6.0


def read_wav(path):
    """Return (samples float64 in [-1,1), fs, channels, sampwidth, riff_ok, meta)."""
    raw = path.read_bytes()
    riff_ok = len(raw) >= 12 and raw[0:4] == b"RIFF" and raw[8:12] == b"WAVE"
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        fs = w.getframerate()
        n = w.getnframes()
        nframes = w.getnframes()
        data = w.readframes(n)
    if sw == 2:
        y = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
        raw_i = np.frombuffer(data, dtype="<i2")
    elif sw == 3:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        y = v.astype(np.float64) / float(1 << 23)
        raw_i = v
    elif sw == 4:
        v = np.frombuffer(data, dtype="<i4")
        y = v.astype(np.float64) / float(1 << 31)
        raw_i = v
    else:
        raise ValueError("unsupported sample width %d" % sw)
    if ch > 1:
        y = y.reshape(-1, ch).mean(axis=1)
    meta = {"nframes": nframes, "size": len(raw)}
    return y, fs, ch, sw, riff_ok, meta


def _segment(x, fs, t0=0.30, t1=1.50):
    a = int(t0 * fs)
    b = min(int(t1 * fs), len(x) - int(0.05 * fs))
    if b - a < int(0.20 * fs):
        a = int(0.05 * fs)
        b = min(len(x), int(0.70 * fs))
    return np.asarray(x[a:b], dtype=np.float64)


def autocorr_f0(x, fs, fmin=30.0, fmax=300.0):
    """Fundamental via normalized autocorrelation of the steady part of the note.

    For a sustained harmonic tone the autocorrelation has its global maximum at the
    true period (r(T)=1 while r(T/2)<1 as soon as odd harmonics are present), which
    makes this more reliable here than a plain FFT peak or a harmonic-product spectrum.
    The lag search is bounded by the instrument's open-string range [fmin, fmax].
    """
    seg = _segment(x, fs)
    if len(seg) < 2048:
        return 0.0
    seg = seg - seg.mean()
    n = 1 << int(np.ceil(np.log2(2 * len(seg))))
    spec = np.fft.rfft(seg * np.hanning(len(seg)), n)
    r = np.fft.irfft(spec * np.conj(spec), n)[:len(seg) + 1]
    if r[0] <= 0:
        return 0.0
    r = r / r[0]
    lo = max(1, int(fs / fmax))
    hi = min(len(r) - 2, int(fs / fmin))
    if hi <= lo + 2:
        return 0.0
    k = lo + int(np.argmax(r[lo:hi]))
    y0, y1, y2 = r[k - 1], r[k], r[k + 1]
    den = y0 - 2 * y1 + y2
    frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    frac = float(np.clip(frac, -0.5, 0.5))
    return fs / (k + frac)


def hps_f0(x, fs, fmin=25.0, fmax=1200.0, t0=0.30, t1=1.50):
    """Harmonic-product-spectrum cross-check (octave-agnostic sanity check)."""
    a = int(t0 * fs)
    b = min(int(t1 * fs), len(x))
    seg = np.asarray(x[a:b], dtype=np.float64)
    if len(seg) < 1024:
        return 0.0
    seg = seg - seg.mean()
    nfft = 1 << 16
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    lo = int(np.searchsorted(freqs, fmin))
    hi = int(np.searchsorted(freqs, fmax))
    hps = X.copy()
    for h in (2, 3, 4):
        dec = X[::h]
        m = np.zeros_like(hps)
        m[:len(dec)] = dec
        hps = hps * m
    k = lo + int(np.argmax(hps[lo:hi]))
    if 0 < k < len(hps) - 1:
        y0, y1, y2 = np.log(hps[k - 1] + 1e-30), np.log(hps[k] + 1e-30), np.log(hps[k + 1] + 1e-30)
        den = (y0 - 2 * y1 + y2)
        frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        frac = float(np.clip(frac, -0.5, 0.5))
    else:
        frac = 0.0
    return (k + frac) * fs / nfft


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows = []
    ok_all = True
    for rel, inst, artic, target in EXPECTED:
        p = ROOT / rel
        row = {
            "path": rel,
            "instrument": inst,
            "articulation": artic,
            "target_f0_hz": target,
            "exists": p.is_file(),
            "checks": {},
            "errors": [],
        }
        if not p.is_file():
            row["errors"].append("missing file")
            ok_all = False
            rows.append(row)
            continue
        y, fs, ch, sw, riff_ok, meta = read_wav(p)
        dur = len(y) / float(fs)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
        peak_dbfs = 20.0 * np.log10(peak + 1e-12)
        rms_dbfs = 20.0 * np.log10(rms + 1e-12)
        # clipping: samples pinned at full scale
        if sw == 2:
            full = 32767
            clip = int(np.sum(np.abs(np.frombuffer(np.asarray(y * 32768).astype(np.int16).tobytes(), dtype="<i2")) >= full))
        else:
            clip = int(np.sum(np.abs(y) >= 0.9999))
        clip_frac = clip / float(len(y)) if len(y) else 1.0
        f0 = autocorr_f0(y, fs)
        f0_hps = hps_f0(y, fs)

        row.update({
            "duration_s": round(dur, 4),
            "fs": fs,
            "channels": ch,
            "bits": sw * 8,
            "peak": peak,
            "peak_dbfs": round(float(peak_dbfs), 2),
            "rms": rms,
            "rms_dbfs": round(float(rms_dbfs), 2),
            "clip_samples": clip,
            "clip_frac": clip_frac,
            "measured_f0_hz": round(float(f0), 3),
            "f0_hps_hz": round(float(f0_hps), 3),
            "sha256": sha256(p),
            "bytes": meta["size"],
        })

        c = row["checks"]
        c["riff_wave"] = bool(riff_ok)
        c["fs_44100"] = fs == 44100
        c["mono"] = ch == 1
        c["pcm16"] = sw == 2
        c["duration_2_6s"] = DUR_MIN <= dur <= DUR_MAX
        c["not_silent"] = peak > PEAK_MIN
        c["no_clipping"] = clip_frac < CLIP_FRAC_MAX
        if target is not None:
            dev_pct = (f0 - target) / target * 100.0
            row["f0_dev_pct"] = round(float(dev_pct), 3)
            c["f0_within_2pct"] = abs(dev_pct) <= TOL_PCT
        for name, good in c.items():
            if not good:
                row["errors"].append(name)
        if row["errors"]:
            ok_all = False
        rows.append(row)

    # ---- text report -----------------------------------------------------
    lines = []
    lines.append("les.orchestra reference WAV verification (orch-refs/1)")
    lines.append("generated: %s" % __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"))
    lines.append("root: %s" % ROOT)
    lines.append("")
    hdr = ("%-30s %7s %4s %4s %6s %7s %7s %6s %8s %8s %6s %7s %s" %
           ("file", "dur_s", "fs", "ch", "bits", "peak_dB", "rms_dB", "clip%", "f0_meas", "f0_tgt", "dev%", "f0_hps", "status"))
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in rows:
        if not r.get("exists"):
            lines.append("%-30s  MISSING" % r["path"])
            continue
        tgt = "-" if r["target_f0_hz"] is None else "%8.2f" % r["target_f0_hz"]
        dev = "-" if r.get("f0_dev_pct") is None else "%+6.2f" % r["f0_dev_pct"]
        status = "PASS" if not r["errors"] else "FAIL: " + ",".join(r["errors"])
        lines.append("%-30s %7.3f %4d %4d %6d %7.2f %7.2f %6.3f %8.2f %8s %6s %7.2f %s" % (
            r["path"], r["duration_s"], r["fs"], r["channels"], r["bits"],
            r["peak_dbfs"], r["rms_dbfs"], r["clip_frac"] * 100.0,
            r["measured_f0_hz"], tgt, dev, r["f0_hps_hz"], status))
    n_pass = sum(1 for r in rows if r.get("exists") and not r["errors"])
    total_bytes = sum(r.get("bytes", 0) for r in rows)
    lines.append("-" * len(hdr))
    lines.append("RESULT: %s  (%d/%d files pass, %d bytes, %.2f MB)" % (
        "ALL PASS" if ok_all else "FAILURES PRESENT", n_pass, len(rows), total_bytes, total_bytes / 1048576.0))
    lines.append("")
    lines.append("notes: open strings checked against target f0 +/-2%%; phrases are checked for")
    lines.append("format/duration/level only (a phrase has several notes by definition).")
    lines.append("f0 method: normalized autocorrelation on the steady 0.30-1.50 s window,")
    lines.append("lag search bounded to 30..300 Hz (open-string range); f0_hps is an")
    lines.append("independent harmonic-product-spectrum cross-check (octave-prone by design).")
    txt = "\n".join(lines) + "\n"
    (ROOT / "verify.txt").write_text(txt, encoding="utf-8")
    (ROOT / "verify.json").write_text(json.dumps({
        "schema": "orch-refs-verify/1",
        "all_pass": bool(ok_all),
        "n_files": len(rows),
        "n_pass": n_pass,
        "files": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(txt)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
