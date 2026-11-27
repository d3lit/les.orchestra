"""Гейты аудита внешнего рендера (harness.render_audit, orch-render-audit/1).

Рендер — это то, что музыкант реально сдаёт: WAV из DAW после хоста, громкости
канала и экспорта. Тесты проверяют, что модуль честно различает тишину,
клиппинг, нормальный сигнал и битый файл, считает числа конечными и пишет
отчёты; рефы подмешиваются синтетические, сети и чужих файлов не нужно.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from harness import refs, render_audit, wav_io

FS = 48000.0


def _note(f0: float, seconds: float = 0.5, fs: float = FS, amplitude: float = 0.4) -> np.ndarray:
    """Одна нота: атака 10 мс, спад 0.8 с, гармоники до пятой."""
    t = np.arange(int(fs * seconds)) / fs
    signal = np.zeros_like(t)
    for harmonic, gain in enumerate((1.0, 0.5, 0.3, 0.18, 0.1), start=1):
        signal += gain * np.sin(2 * math.pi * f0 * harmonic * t)
    signal *= np.clip(t / 0.01, 0.0, 1.0) * np.exp(-t / 0.8)
    return amplitude * signal / float(np.max(np.abs(signal)))


def _phrase(pitches=(220.0, 293.66, 329.63), seconds: float = 0.5, gap: float = 0.06) -> np.ndarray:
    """Фраза из нескольких нот подряд с артикуляционными паузами между ними."""
    parts: list[np.ndarray] = []
    silence = np.zeros(int(gap * FS))
    for index, pitch in enumerate(pitches):
        if index:
            parts.append(silence)
        parts.append(_note(pitch, seconds=seconds))
    return np.concatenate(parts)


def _write(path, samples, fs: float = FS, encoding: str = "pcm16") -> None:
    wav_io.write_wav(path, np.clip(np.asarray(samples, dtype=float), -1.0, 1.0), fs, encoding=encoding)


def _make_refs(root) -> None:
    """Синтетические рефы виолончели: C2 и A3 достаточной длительности."""
    directory = root / "cello"
    directory.mkdir(parents=True, exist_ok=True)
    for name, note in (("open_C2_arco.wav", "C2"), ("open_A3_arco.wav", "A3")):
        _write(
            directory / name,
            _note(refs.note_frequency(note), seconds=3.0, fs=44100.0),
            fs=44100.0,
        )


def test_audit_render_normal_file(sandbox_tmp_path):
    path = sandbox_tmp_path / "render_ok.wav"
    _write(path, _phrase())
    report = render_audit.audit_render(
        path, family="cello", out_dir=sandbox_tmp_path, write_reports=True, no_refs=True
    )
    assert report["schema"] == "orch-render-audit/1"
    assert "error" not in report
    measurements = report["measurements"]
    assert measurements["fs"] == pytest.approx(FS)
    assert measurements["duration_s"] == pytest.approx(1.62, abs=1e-6)
    assert measurements["peak_dbfs"] == pytest.approx(-7.96, abs=0.2)
    assert measurements["clip_fraction"] == 0.0
    assert measurements["n_onsets"] >= 3
    assert abs(measurements["first_attack_ms"]) < 60.0
    checks = {item["id"]: item for item in report["checks"]}
    assert checks["render.peak_dbfs"]["status"] == "PASS"
    assert checks["render.silence"]["status"] == "PASS"
    assert checks["render.clip_fraction"]["status"] == "PASS"
    assert checks["render.dc_offset"]["status"] == "PASS"
    assert checks["render.attack_ms"]["status"] in ("PASS", "WARN")
    assert checks["render.refs.ltas"]["status"] == "SKIPPED"  # рефов нет
    assert report["verdict"]["status"] in ("PASS", "WARN")
    # отчёты написаны и читаются как JSON
    artifacts = report["artifacts"]
    assert artifacts["report_json"] and artifacts["report_md"]
    payload = json.loads(open(artifacts["report_json"], encoding="utf-8").read())
    assert payload["verdict"]["status"] == report["verdict"]["status"]
    markdown = open(artifacts["report_md"], encoding="utf-8").read()
    assert "RENDER AUDIT" in markdown and "## Проверки" in markdown


def test_audit_render_flags_silence(sandbox_tmp_path):
    path = sandbox_tmp_path / "silent.wav"
    _write(path, np.zeros(int(FS)))
    report = render_audit.audit_render(path, family="cello", write_reports=False)
    checks = {item["id"]: item for item in report["checks"]}
    assert checks["render.silence"]["status"] == "FAIL"
    assert report["verdict"]["status"] == "FAIL"
    assert "render.silence" in report["verdict"]["fail_ids"]


def test_audit_render_flags_clipping(sandbox_tmp_path):
    path = sandbox_tmp_path / "clipped.wav"
    signal = _phrase() * 4.0  # уводим в жёсткий клип
    _write(path, signal)
    report = render_audit.audit_render(path, family="cello", write_reports=False)
    checks = {item["id"]: item for item in report["checks"]}
    assert checks["render.clip_fraction"]["status"] == "FAIL"
    assert checks["render.peak_dbfs"]["status"] in ("FAIL", "WARN")


def test_audit_render_with_refs(sandbox_tmp_path):
    _make_refs(sandbox_tmp_path)
    path = sandbox_tmp_path / "render_ref.wav"
    _write(path, _phrase())
    report = render_audit.audit_render(
        path,
        family="cello",
        refs_dir=sandbox_tmp_path / "cello",
        write_reports=False,
    )
    refs_info = report["refs"]
    assert refs_info["status"] == "OK"
    assert refs_info["registry"]["status"] == "PASS"
    assert (refs_info["summary"]["n_pairs"]) == 2
    checks = {item["id"]: item for item in report["checks"]}
    assert checks["render.refs.ltas"]["status"] in ("PASS", "WARN", "FAIL")


def test_audit_render_missing_and_broken(sandbox_tmp_path):
    missing = render_audit.audit_render(sandbox_tmp_path / "nope.wav", write_reports=False)
    assert "error" in missing and "не найден" in missing["error"]
    assert missing["verdict"]["status"] == "FAIL"

    broken_path = sandbox_tmp_path / "broken.wav"
    broken_path.write_bytes(b"RIFF\x10\x00\x00\x00WAVE")
    broken = render_audit.audit_render(broken_path, write_reports=False)
    assert "error" in broken and "WAV" in broken["error"]


def test_audit_render_stereo_and_other_fs(sandbox_tmp_path):
    path = sandbox_tmp_path / "stereo_44k.wav"
    mono = _note(220.0, seconds=1.0, fs=44100.0)
    stereo = np.column_stack([mono, 0.5 * mono])
    wav_io.write_wav(path, stereo, 44100.0, encoding="pcm24")
    report = render_audit.audit_render(path, family="contrabass", write_reports=False, no_refs=True)
    assert report["measurements"]["fs"] == pytest.approx(44100.0)
    assert report["measurements"]["channels"] == 2
    assert report["refs"]["status"] == "SKIPPED_NO_REFS"
    assert report["verdict"]["status"] in ("PASS", "WARN", "FAIL")


def test_verdict_of_counts_skipped():
    checks = [
        render_audit._check("a", "render", "m", 1.0, "<= 2", "PASS", "ok"),
        render_audit._check("b", "render", "m", None, "рефы", "SKIPPED", "нет", source="refs"),
    ]
    verdict = render_audit.verdict_of(checks)
    assert verdict["status"] == "PASS"
    assert verdict["counts"] == {"pass": 1, "warn": 0, "fail": 0, "skipped": 1}
    assert verdict["skipped_ids"] == ["b"]
    assert render_audit.verdict_of([])["status"] == "PASS"


def test_onsets_and_attack_helpers():
    signal = _phrase(pitches=(220.0, 220.0, 220.0), seconds=0.4)
    onsets = render_audit._onsets(signal, FS)
    assert 2 <= len(onsets) <= 6
    attack = render_audit._first_note_attack_ms(signal, FS)
    assert attack is not None and 0.0 <= attack <= 60.0
    assert render_audit._onsets(np.zeros(int(FS)), FS) == []
