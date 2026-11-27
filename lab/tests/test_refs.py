"""Гейты реестра референсных записей (harness.refs, схема orch-refs/1).

Проверяются ровно те свойства, из-за которых «рефы» могли бы врать молча:
разбор имени, октавная ошибка в измерении высоты, статусы реестра, поиск
каталога и замок sha256. Все записи синтетические — тесты не зависят от
наличия чужих записей на машине и не требуют сети.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from harness import refs
from harness import wav_io


# ─────────────────────────────────────────────────────── синтетические записи


def tone(f0: float, fs: float = 44100.0, seconds: float = 3.0, seed: int = 0) -> np.ndarray:
    """Гармонический тон с атакой 40 мс и спадом — замена струнной записи."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    signal = np.zeros_like(t)
    for harmonic, amplitude in enumerate((1.0, 0.55, 0.32, 0.2, 0.12), start=1):
        signal += amplitude * np.sin(2 * math.pi * f0 * harmonic * t + 0.1 * harmonic)
    signal *= np.clip(t / 0.04, 0.0, 1.0) * np.exp(-t / 1.6)
    signal += 0.01 * rng.standard_normal(t.size) * np.exp(-t / 1.6)
    return signal / float(np.max(np.abs(signal))) * 0.5


def write_ref(path, f0: float, *, seconds: float = 3.0, seed: int = 1, fs: float = 44100.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav_io.write_wav(path, tone(f0, fs=fs, seconds=seconds, seed=seed), fs, encoding="pcm16")


def make_minimal_refs(root, *, with_extra: bool = False) -> None:
    """Минимальный валидный комплект виолончели (C2 + A3)."""
    write_ref(root / "cello" / "open_C2_arco.wav", refs.note_frequency("C2"), seed=1)
    write_ref(root / "cello" / "open_A3_arco.wav", refs.note_frequency("A3"), seed=2)
    if with_extra:
        write_ref(root / "cello" / "open_G2_arco.wav", refs.note_frequency("G2"), seed=3)
        write_ref(root / "cello" / "phrase_detache.wav", refs.note_frequency("D3"), seed=4, seconds=4.0)


# ─────────────────────────────────────────────────────── имена и частоты


def test_note_frequency_equal_temperament():
    assert refs.note_frequency("A4") == pytest.approx(440.0)
    assert refs.note_frequency("C2") == pytest.approx(65.4064, abs=1e-3)
    assert refs.note_frequency("E1") == pytest.approx(41.2034, abs=1e-3)
    assert refs.note_frequency("A#3") == pytest.approx(refs.note_frequency("Bb3"))
    assert refs.note_frequency("C4") == pytest.approx(2.0 * refs.note_frequency("C3"))
    assert refs.note_frequency("H2") is None
    assert refs.note_frequency("") is None


def test_parse_name_variants():
    open_c2 = refs.parse_name("open_C2_arco.wav")
    assert (open_c2["kind"], open_c2["note"], open_c2["articulation"]) == ("open", "C2", "arco")
    phrase = refs.parse_name("phrase_detache.wav")
    assert (phrase["kind"], phrase["note"]) == ("phrase", None)
    pizz = refs.parse_name("pizz_A#3.wav")
    assert pizz["note"] == "A#3"
    assert pizz["articulation"] == "pizz"
    unknown = refs.parse_name("mystery.wav")
    assert unknown["kind"] == "unknown" and unknown["note"] is None


def test_sha256_file(sandbox_tmp_path):
    path = sandbox_tmp_path / "a.bin"
    path.write_bytes(b"les.orchestra")
    first = refs.sha256_file(path)
    assert len(first) == 64
    path.write_bytes(b"les.orchestra!")
    assert refs.sha256_file(path) != first


# ─────────────────────────────────────────────────────── измерение высоты


@pytest.mark.parametrize("note", ["C2", "A3", "E1", "G2"])
def test_estimate_f0_no_octave_error(note):
    """Богатый гармониками тон не должен давать октаву вниз (типичная ошибка)."""
    target = refs.note_frequency(note)
    signal = tone(target, fs=44100.0, seconds=3.0, seed=7)
    guess = refs.estimate_f0(signal, 44100.0)
    assert guess["f0_hz"] is not None
    error = refs.cents_between(guess["f0_hz"], target)
    assert abs(error) < 10.0, f"{note}: f0={guess['f0_hz']:.2f} при цели {target:.2f}"


def test_estimate_f0_rejects_silence():
    guess = refs.estimate_f0(np.zeros(44100), 44100.0)
    assert guess["f0_hz"] is None


# ─────────────────────────────────────────────────────── реестр


def test_validate_skipped_without_dir():
    result = refs.validate(None, "cello")
    assert result["status"] == "SKIPPED"
    assert result["counts"]["files"] == 0
    assert result["missing"]  # обязательные перечислены как отсутствующие


def test_validate_empty_dir_is_skipped(sandbox_tmp_path):
    empty = sandbox_tmp_path / "cello"
    empty.mkdir(parents=True)
    result = refs.validate(empty, "cello")
    assert result["status"] == "SKIPPED"
    assert "нет .wav" in result["reason"]


def test_validate_passes_on_full_set(sandbox_tmp_path):
    make_minimal_refs(sandbox_tmp_path, with_extra=True)
    result = refs.validate(sandbox_tmp_path / "cello", "cello")
    assert result["status"] == "PASS"
    assert result["counts"] == {"files": 4, "valid": 4, "required_present": 2, "required_total": 2}
    by_name = {item["name"]: item for item in result["files"]}
    assert by_name["open_C2_arco.wav"]["pitch_error_cents"] == pytest.approx(0.0, abs=10.0)
    assert by_name["phrase_detache.wav"]["pitch_error_cents"] is None


def test_validate_warns_on_partial_set(sandbox_tmp_path):
    write_ref(sandbox_tmp_path / "cello" / "open_C2_arco.wav", refs.note_frequency("C2"))
    result = refs.validate(sandbox_tmp_path / "cello", "cello")
    assert result["status"] == "WARN"
    assert result["missing"] == ["open_A3_arco.wav"]
    assert result["counts"]["required_present"] == 1


def test_validate_fails_on_wrong_pitch(sandbox_tmp_path):
    """Подмена ноты (A3 вместо C2) — FAIL, а не тихое сравнение не тех высот."""
    make_minimal_refs(sandbox_tmp_path)
    write_ref(sandbox_tmp_path / "cello" / "open_C2_arco.wav", refs.note_frequency("A3"))
    result = refs.validate(sandbox_tmp_path / "cello", "cello")
    assert result["status"] == "FAIL"
    assert "open_C2_arco.wav" in result["invalid"]
    item = next(entry for entry in result["files"] if entry["name"] == "open_C2_arco.wav")
    assert abs(item["pitch_error_cents"]) > 1000.0
    assert any("высота" in problem for problem in item["problems"])


def test_validate_fails_on_broken_and_silent(sandbox_tmp_path):
    directory = sandbox_tmp_path / "cello"
    directory.mkdir(parents=True)
    (directory / "open_C2_arco.wav").write_bytes(b"RIFF\x10\x00\x00\x00WAVE")
    wav_io.write_wav(directory / "open_A3_arco.wav", np.zeros(44100), 44100.0, encoding="pcm16")
    result = refs.validate(directory, "cello")
    assert result["status"] == "FAIL"
    assert set(result["invalid"]) == {"open_C2_arco.wav", "open_A3_arco.wav"}


# ─────────────────────────────────────────────────────── поиск каталога


def test_resolve_dir_priority(sandbox_tmp_path, monkeypatch):
    from harness import REFS_DIR

    # без окружения и без явного каталога — автопоиск по семейству
    monkeypatch.delenv("ORCH_REFS_DIR", raising=False)
    resolved = refs.resolve_dir(None, "cello")
    assert resolved["source"] in ("auto", "none")
    if (REFS_DIR / "cello").is_dir():
        assert resolved["source"] == "auto"
        assert resolved["path"] == REFS_DIR / "cello"

    # явный каталог важнее окружения
    explicit = sandbox_tmp_path / "myrefs"
    monkeypatch.setenv("ORCH_REFS_DIR", str(sandbox_tmp_path / "envrefs"))
    resolved = refs.resolve_dir(explicit, "cello")
    assert resolved["source"] == "arg"
    assert resolved["path"] == explicit

    # окружение важнее автопоиска
    resolved = refs.resolve_dir(None, "cello")
    assert resolved["source"] == "env"
    assert resolved["path"] == sandbox_tmp_path / "envrefs"


# ─────────────────────────────────────────────────────── замок


def test_lock_roundtrip_and_tamper_detection(sandbox_tmp_path):
    make_minimal_refs(sandbox_tmp_path)
    lock = refs.write_lock(sandbox_tmp_path)
    assert lock["schema"] == "orch-refs/1"
    assert lock["summary"]["n_files"] == 2
    assert lock["summary"]["total_bytes"] > 0
    assert {item["path"] for item in lock["files"]} == {
        "cello/open_C2_arco.wav",
        "cello/open_A3_arco.wav",
    }
    assert all(len(item["sha256"]) == 64 for item in lock["files"])

    assert refs.verify_lock(sandbox_tmp_path)["status"] == "OK"

    # подмена записи другой нотой ловится sha256
    write_ref(sandbox_tmp_path / "cello" / "open_C2_arco.wav", refs.note_frequency("D3"))
    broken = refs.verify_lock(sandbox_tmp_path)
    assert broken["status"] == "MISMATCH"
    assert "cello/open_C2_arco.wav" in broken["mismatched"]

    # удалённый файл — тоже расхождение
    (sandbox_tmp_path / "cello" / "open_A3_arco.wav").unlink()
    missing = refs.verify_lock(sandbox_tmp_path)
    assert "cello/open_A3_arco.wav" in missing["missing"]


def test_lock_preserves_provenance_metadata(sandbox_tmp_path):
    make_minimal_refs(sandbox_tmp_path)
    refs.write_lock(sandbox_tmp_path)
    lock_file = refs.lock_path(sandbox_tmp_path)
    payload = json.loads(lock_file.read_text(encoding="utf-8"))
    payload["files"][0]["source_url"] = "https://example.org/ref"
    payload["files"][0]["license"] = "CC0-1.0"
    payload["files"][0]["commercial_ok"] = True
    lock_file.write_text(json.dumps(payload), encoding="utf-8")

    rebuilt = refs.write_lock(sandbox_tmp_path)  # пересборка без потери лицензий
    item = next(entry for entry in rebuilt["files"] if entry["path"] == payload["files"][0]["path"])
    assert item["source_url"] == "https://example.org/ref"
    assert item["license"] == "CC0-1.0"
    assert item["commercial_ok"] is True


def test_verify_lock_missing(sandbox_tmp_path):
    result = refs.verify_lock(sandbox_tmp_path)
    assert result["status"] == "MISSING"
    assert result["n_files"] == 0
