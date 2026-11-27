"""Реестр референсных записей: доступ, проверка и замок (``orch-refs/1``).

Модуль закрывает дыру, из-за которой сравнение с настоящими инструментами
работало «в теории»: ``ref_compare`` умел считать LTAS/LSD, но в репозитории
не было ни одной записи, и аудит честно писал ``refs: SKIPPED_NO_REFS``.

Что здесь есть:

* **Каталог** ``lab/refs/<семейство>/`` — по папке на семейство
  (``cello``, ``contrabass``); имя файла разбирается на артикуляцию и ноту:
  ``open_C2_arco.wav`` → ``kind=open``, ``note=C2``, ``articulation=arco``,
  ``phrase_detache.wav`` → ``kind=phrase``;
* **Реестр** :func:`validate` — читает каждый WAV реальным парсером
  :mod:`harness.wav_io`, меряет длительность, пик и высоту, сверяет высоту с
  заявленной нотой (``±50`` центов) и возвращает статус
  ``PASS / WARN / FAIL / SKIPPED`` вместе со списком missing/invalid;
* **Поиск** :func:`resolve_dir` — откуда брать рефы: явный аргумент, переменная
  окружения ``ORCH_REFS_DIR``, затем автопоиск ``lab/refs/<семейство>``;
* **Замок** :func:`write_lock` / :func:`verify_lock` — ``lab/refs/REFS.lock.json``
  с sha256 каждого файла и его происхождением (источник, лицензия). Записи не
  коммитятся в git (чужая лицензия + размер), но любой прогон на любой машине
  может проверить, что локальные файлы — те же самые, а не «похожие».

Почему высота проверяется, а не принимается на веру: реф «open_C2_arco.wav» с
записью A3 испортит сравнение молча — LTAS разъедется на октаву, и это будет
выглядеть как дефект синтеза. Поэтому неверная высота — это ``invalid``, а не
предупреждение.

Формат рефов (контракт): RIFF WAVE, PCM 16/24/32 или IEEE float 32/64, моно
или стерео, любая частота дискретизации (ресемплинг делает ``ref_compare``),
2–6 с, атака не обрезана, без нормализации и компрессии. Уровень не важен:
обе стороны нормируются по RMS к −20 dBFS.

Пример:
    >>> from harness import refs
    >>> refs.note_frequency("C2")
    65.406...
    >>> refs.parse_name("open_A3_arco.wav").note
    'A3'
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import wav_io

__all__ = [
    "REFS_SCHEMA",
    "NOTE_PC",
    "ARTICULATIONS",
    "EXPECTED",
    "RefFile",
    "cents_between",
    "discover",
    "estimate_f0",
    "expected_for",
    "lock_path",
    "main",
    "note_frequency",
    "parse_name",
    "resolve_dir",
    "sha256_file",
    "validate",
    "verify_lock",
    "write_lock",
]

#: Схема реестра/замка. Меняется только вместе с контрактом HARNESS-CONTRACT.md.
REFS_SCHEMA = "orch-refs/1"

#: Хроматическая шкала: имя класса высоты → полутон от C.
NOTE_PC: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10,
    "Bb": 10, "B": 11, "Cb": 11,
}

#: Известные артикуляции в именах файлов. Неизвестная — не ошибка: имя просто
#: не получит разметку, а ``ref_compare`` не найдёт пару для синтеза.
ARTICULATIONS: tuple[str, ...] = (
    "arco", "pizz", "pizzicato", "spicc", "spiccato", "staccato", "marcato",
    "detache", "trem", "tremolo", "harm", "long", "short",
)

#: Ожидаемый комплект по семейству. ``required`` — без него реестр WARN,
#: ``recommended`` — желательно, но не блокирует. ``phrase_*`` в required не
#: входит: фразовый синтез в py-эталоне пока не делается, такие записи
#: собираются на будущее и в LTAS-пары не попадают (см. ref_compare).
EXPECTED: dict[str, dict[str, tuple[str, ...]]] = {
    "cello": {
        "required": ("open_C2_arco.wav", "open_A3_arco.wav"),
        "recommended": (
            "open_G2_arco.wav",
            "open_D3_arco.wav",
            "phrase_detache.wav",
        ),
    },
    "contrabass": {
        "required": ("open_E1_arco.wav", "open_G2_arco.wav"),
        "recommended": ("open_A1_arco.wav", "phrase_detache.wav"),
    },
    "bowed_string": {"required": (), "recommended": ()},
}

#: Допуск сверки заявленной и измеренной высоты рефа, центы.
PITCH_TOLERANCE_CENTS = 50.0

#: Границы, ниже/короче которых запись считается непригодной.
MIN_DURATION_S = 0.2
MIN_FS = 8000.0
MIN_PEAK_DBFS = -60.0

#: Имена нотей в файле: A3, C#4, Bb2, Eb-1 (октава может быть отрицательной).
_NOTE_TOKEN = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
#: Служебные токены, задающие вид рефа.
_KIND_TOKENS = {"open": "open", "phrase": "phrase", "note": "note", "long": "open", "short": "note"}


def cents_between(f1: float | None, f2: float | None) -> float | None:
    """Расстояние между частотами в центах: ``1200·log2(f1/f2)``."""
    if f1 is None or f2 is None:
        return None
    f1 = float(f1)
    f2 = float(f2)
    if not (math.isfinite(f1) and math.isfinite(f2)) or f1 <= 0.0 or f2 <= 0.0:
        return None
    return 1200.0 * math.log2(f1 / f2)


def note_frequency(note: str) -> float | None:
    """Частота нотного имени в равномерной темперации (A4 = 440 Гц).

    ``"C2"`` → 65.406, ``"A3"`` → 220.0, ``"E1"`` → 41.203. Поддерживаются
    диезы/бемоли (``C#2``, ``Bb3``, ``Eb-1``). Неизвестное имя → ``None``.

    >>> round(note_frequency("C2"), 3)
    65.406
    >>> note_frequency("H2") is None
    True
    """
    if not note:
        return None
    match = _NOTE_TOKEN.match(str(note).strip())
    if match is None:
        return None
    letter, accidental, octave_text = match.groups()
    pc = NOTE_PC.get((letter.upper() + accidental).replace("b", "b"))
    if pc is None:
        return None
    try:
        octave = int(octave_text)
    except ValueError:  # pragma: no cover - регэксп гарантирует int
        return None
    midi = 12 * (octave + 1) + pc
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def parse_name(filename: str | Path) -> dict:
    """Разобрать имя файла рефа на вид, ноту и артикуляцию.

    Возвращает словарь ``{"stem", "kind", "note", "articulation",
    "target_f0_hz"}``; непонятное имя — ``kind="unknown"`` без исключения.

    >>> parse_name("open_C2_arco.wav")["note"]
    'C2'
    >>> parse_name("phrase_detache.wav")["kind"]
    'phrase'
    >>> parse_name("open_A3_arco.wav")["target_f0_hz"] > 200
    True
    """
    stem = Path(str(filename)).stem
    tokens = [token for token in re.split(r"[^0-9A-Za-z#-]+", stem) if token]
    kind = "unknown"
    note = None
    articulation = None
    for token in tokens:
        low = token.lower()
        if low in _KIND_TOKENS and kind == "unknown":
            kind = _KIND_TOKENS[low]
        if _NOTE_TOKEN.match(token) and note is None:
            note = _normalize_note(token)
        if low in ARTICULATIONS and articulation is None:
            articulation = low
    if kind == "unknown" and (articulation is not None or note is not None):
        kind = "note"
    return {
        "stem": stem,
        "kind": kind,
        "note": note,
        "articulation": articulation,
        "target_f0_hz": note_frequency(note) if note else None,
    }


def _normalize_note(token: str) -> str | None:
    """Привести нотный токен к каноничному виду ``A#3`` / ``Bb2``."""
    match = _NOTE_TOKEN.match(token)
    if match is None:
        return None
    letter, accidental, octave = match.groups()
    return f"{letter.upper()}{accidental}{octave}"


@dataclass
class RefFile:
    """Один файл рефа с разметкой и (после :func:`validate`) измерениями."""

    path: Path
    instrument: str
    kind: str
    note: str | None
    articulation: str | None
    target_f0_hz: float | None
    #: Заполняются валидацией.
    measurements: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def valid(self) -> bool:
        return not self.problems

    def relative_to(self, root: Path) -> str:
        try:
            return str(self.path.relative_to(root)).replace("\\", "/")
        except ValueError:
            return self.path.name

    def to_dict(self, root: Path | None = None) -> dict:
        payload = {
            "name": self.name,
            "path": self.relative_to(root) if root is not None else self.name,
            "instrument": self.instrument,
            "kind": self.kind,
            "note": self.note,
            "articulation": self.articulation,
            "target_f0_hz": _finite(self.target_f0_hz),
            "valid": self.valid,
            "problems": list(self.problems),
        }
        payload.update({key: _finite(value) for key, value in self.measurements.items()})
        # Ключи измерений присутствуют всегда (None = «не применимо»): по ним
        # строятся таблицы отчёта и замок, пропажа ключа ломает разбор.
        payload.setdefault("f0_hz", None)
        payload.setdefault("pitch_error_cents", None)
        return payload


def _annotate(items: list[RefFile]) -> None:
    """Заполнить измерения и проблемы у найденных рефов (общая часть validate/lock)."""
    for item in items:
        measurements, problems = _measure(item.path)
        item.measurements = measurements
        item.problems = problems
        if item.target_f0_hz is not None and measurements.get("f0_hz"):
            error = cents_between(measurements["f0_hz"], item.target_f0_hz)
            measurements["pitch_error_cents"] = error
            if error is not None and abs(error) > PITCH_TOLERANCE_CENTS:
                problems.append(
                    f"высота {measurements['f0_hz']:.2f} Гц не соответствует ноте {item.note} "
                    f"(цель {item.target_f0_hz:.2f} Гц, ошибка {error:+.0f} центов)"
                )
                item.problems = problems


def _finite(value) -> float | None:
    """Конечное число или ``None`` (JSON без NaN/Inf)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def discover(refs_dir: str | Path | None) -> list[RefFile]:
    """Найти ``*.wav`` в каталоге рефов (один уровень, отсортировано по имени)."""
    if refs_dir is None:
        return []
    directory = Path(refs_dir)
    if not directory.is_dir():
        return []
    try:
        items = sorted(
            (item for item in directory.iterdir() if item.is_file() and item.suffix.lower() == ".wav"),
            key=lambda item: item.name.casefold(),
        )
    except OSError:
        return []
    found: list[RefFile] = []
    for item in items:
        meta = parse_name(item)
        found.append(
            RefFile(
                path=item,
                instrument=directory.name,
                kind=meta["kind"],
                note=meta["note"],
                articulation=meta["articulation"],
                target_f0_hz=meta["target_f0_hz"],
            )
        )
    return found


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """sha256 файла потоком (рефы по 1–5 МБ, но не грузим целиком в память)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def estimate_f0(samples, fs: float, *, fmin: float = 30.0, fmax: float = 1200.0) -> dict:
    """Оценить основную частоту записи автокорреляцией на устойчивом участке.

    Берётся окно от 20 % до 60 % длительности (атака и хвост не мешают),
    убирается постоянная составляющая, считается нормированная
    автокорреляция через FFT, пик ищется в лагах, соответствующих
    ``fmin..fmax``, и уточняется параболой. Для смычковых записей этого
    достаточно, чтобы отличить C2 от A3 и поймать перепутанную октаву.

    Returns:
        ``{"f0_hz": float | None, "confidence": float | None,
        "window_s": float, "method": "autocorrelation"}`` — не бросает
        исключений на тишине/коротком сигнале, просто ``f0_hz=None``.
    """
    signal = np.asarray(samples, dtype=np.float64)
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1) if signal.shape[1] else np.zeros(0)
    signal = np.ravel(np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0))
    rate = float(fs)
    duration = signal.size / rate if rate > 0 else 0.0
    start = int(round(0.2 * signal.size))
    stop = int(round(0.6 * signal.size))
    window = signal[start:stop]
    if window.size < 0.05 * rate or not math.isfinite(rate) or rate <= 0.0:
        return {"f0_hz": None, "confidence": None, "window_s": _finite(window.size / rate if rate else 0.0), "method": "autocorrelation"}
    window = window - float(window.mean())
    if not np.any(window):
        return {"f0_hz": None, "confidence": None, "window_s": _finite(window.size / rate), "method": "autocorrelation"}
    window = window * np.hanning(window.size)
    n = window.size
    nfft = 1 << max(1, int(math.ceil(math.log2(2 * n))))
    spectrum = np.fft.rfft(window, nfft)
    autocorr = np.fft.irfft(np.abs(spectrum) ** 2, nfft)[:n]
    if autocorr[0] <= 0.0:
        return {"f0_hz": None, "confidence": None, "window_s": _finite(window.size / rate), "method": "autocorrelation"}
    normalized = autocorr / autocorr[0]
    lag_min = max(2, int(math.floor(rate / fmax)))
    lag_max = min(n - 2, int(math.ceil(rate / fmin)))
    if lag_max <= lag_min:
        return {"f0_hz": None, "confidence": None, "window_s": _finite(window.size / rate), "method": "autocorrelation"}
    segment = normalized[lag_min : lag_max + 1]
    peak_index = int(np.argmax(segment))
    peak_lag = lag_min + peak_index
    peak_value = float(segment[peak_index])
    if peak_value <= 0.05:
        return {"f0_hz": None, "confidence": _finite(peak_value), "window_s": _finite(window.size / rate), "method": "autocorrelation"}
    # Октябрьская ошибка: у богатого гармониками тона автокорреляция на
    # удвоенном периоде почти не ниже, чем на основном, и argmax уезжает на
    # октаву (или две) вниз. Берём НАИМЕНЬШИЙ лаг, который даёт почти тот же
    # пик и является локальным максимумом, — это и есть основной период.
    threshold = 0.85 * peak_value
    chosen_lag = peak_lag
    for candidate in range(lag_min + 1, peak_lag + 1):
        value = float(normalized[candidate])
        if (
            value >= threshold
            and value >= float(normalized[candidate - 1])
            and (candidate + 1 >= normalized.size or value >= float(normalized[candidate + 1]))
        ):
            chosen_lag = candidate
            break
    lag = float(chosen_lag)
    if 0 < chosen_lag < n - 1:
        left = float(normalized[chosen_lag - 1])
        center = float(normalized[chosen_lag])
        right = float(normalized[chosen_lag + 1])
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-12:
            lag = chosen_lag + 0.5 * (left - right) / denominator
    if lag <= 0.0:
        return {"f0_hz": None, "confidence": _finite(peak_value), "window_s": _finite(window.size / rate), "method": "autocorrelation"}
    return {
        "f0_hz": _finite(rate / lag),
        "confidence": _finite(float(normalized[chosen_lag])),
        "window_s": _finite(window.size / rate),
        "method": "autocorrelation",
    }


def _measure(path: Path) -> tuple[dict, list[str]]:
    """Прочитать WAV и вернуть измерения + список проблем."""
    measurements: dict = {}
    problems: list[str] = []
    try:
        samples, fs = wav_io.read_wav(path)
    except Exception as exc:  # битый RIFF — это проблема рефа, а не падение
        return measurements, [f"не читается как WAV: {type(exc).__name__}: {exc}"]
    array = np.asarray(samples, dtype=np.float64)
    fs = float(fs)
    n_samples = int(array.shape[0])
    duration = n_samples / fs if fs > 0 else 0.0
    channels = 1 if array.ndim == 1 else int(array.shape[1])
    mono = wav_io.to_mono(array) if array.ndim == 2 else np.ravel(array)
    mono = np.nan_to_num(np.asarray(mono, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    peak_dbfs = wav_io.dbfs_peak(mono) if mono.size else None
    rms_dbfs = wav_io.dbfs_rms(mono) if mono.size else None
    measurements.update(
        {
            "fs": _finite(fs),
            "channels": channels,
            "duration_s": _finite(duration),
            "peak_dbfs": _finite(peak_dbfs),
            "rms_dbfs": _finite(rms_dbfs),
            "bytes": path.stat().st_size if path.is_file() else None,
        }
    )
    if fs < MIN_FS:
        problems.append(f"fs={fs:.0f} Гц < {MIN_FS:.0f}")
    if duration < MIN_DURATION_S:
        problems.append(f"длительность {duration:.2f} с < {MIN_DURATION_S:.1f} с")
    if peak_dbfs is None or peak_dbfs < MIN_PEAK_DBFS:
        problems.append(f"пик {peak_dbfs:.1f} dBFS — тишина/слишком тихо" if peak_dbfs is not None else "в записи нет сигнала")
    if mono.size:
        estimate = estimate_f0(mono, fs)
        measurements.update(estimate)
    return measurements, problems


def validate(refs_dir: str | Path | None, family: str | None = None) -> dict:
    """Полный реестр каталога рефов: измерения, комплектность, статус.

    Args:
        refs_dir: каталог ``lab/refs/<семейство>``; ``None`` — рефов нет.
        family: семейство (``cello``/``contrabass``); ``None`` — комплектность
            не проверяется, но формат файлов проверяется.

    Returns:
        Словарь со ``status`` (``PASS``/``WARN``/``FAIL``/``SKIPPED``),
        списком ``files`` (измерения по каждому), ``missing`` (required, но
        нет), ``invalid`` (есть, но негоден) и ``counts``.

    Статусы:
        * ``SKIPPED`` — каталога нет или в нём нет WAV (сравнивать не с чем);
        * ``FAIL`` — есть невалидные файлы (битый WAV, тишина, неверная высота);
        * ``WARN`` — не хватает обязательных записей;
        * ``PASS`` — обязательные есть и все файлы валидны.
    """
    directory = None if refs_dir is None else Path(refs_dir)
    expected = expected_for(family)
    directory_text = str(directory) if directory is not None else None
    if directory is None or not directory.is_dir():
        reason = "refs_dir не задан" if directory is None else f"каталог {str(directory)!r} не существует"
        return {
            "schema": REFS_SCHEMA,
            "status": "SKIPPED",
            "refs_dir": directory_text,
            "family": family,
            "reason": reason,
            "expected": {key: list(value) for key, value in expected.items()},
            "files": [],
            "present": [],
            "missing": list(expected["required"]),
            "invalid": [],
            "counts": {"files": 0, "valid": 0, "required_present": 0, "required_total": len(expected["required"])},
        }

    refs = discover(directory)
    if not refs:
        return {
            "schema": REFS_SCHEMA,
            "status": "SKIPPED",
            "refs_dir": directory_text,
            "family": family,
            "reason": f"в каталоге {str(directory)!r} нет .wav",
            "expected": {key: list(value) for key, value in expected.items()},
            "files": [],
            "present": [],
            "missing": list(expected["required"]),
            "invalid": [],
            "counts": {"files": 0, "valid": 0, "required_present": 0, "required_total": len(expected["required"])},
        }

    files: list[dict] = []
    present: list[str] = []
    invalid: list[str] = []
    _annotate(refs)
    for item in refs:
        if not item.valid:
            invalid.append(item.name)
        present.append(item.name)
        files.append(item.to_dict(directory))

    missing = [name for name in expected["required"] if name not in present]
    recommended_missing = [name for name in expected["recommended"] if name not in present]
    if invalid:
        status = "FAIL"
    elif missing:
        status = "WARN"
    else:
        status = "PASS"
    return {
        "schema": REFS_SCHEMA,
        "status": status,
        "refs_dir": directory_text,
        "family": family,
        "expected": {key: list(value) for key, value in expected.items()},
        "files": files,
        "present": present,
        "missing": missing,
        "recommended_missing": recommended_missing,
        "invalid": invalid,
        "counts": {
            "files": len(files),
            "valid": len(files) - len(invalid),
            "required_present": len(expected["required"]) - len(missing),
            "required_total": len(expected["required"]),
        },
    }


def expected_for(family: str | None) -> dict[str, tuple[str, ...]]:
    """Ожидаемый комплект для семейства; неизвестное → общий смычковый."""
    return EXPECTED.get(str(family or "bowed_string"), EXPECTED["bowed_string"])


def resolve_dir(refs_arg=None, family: str | None = None) -> dict:
    """Решить, откуда брать рефы: аргумент → окружение → автопоиск.

    Порядок:
        1. явный ``refs_arg`` (CLI ``--refs``), путь как дали;
        2. переменная окружения ``ORCH_REFS_DIR`` (удобно для внешней папки с
           чужими/большими записями, которые не хочется класть в репозиторий);
        3. ``<ROOT>/lab/refs/<семейство>``;
        4. ``<ROOT>/lab/refs`` — если по семейству папки нет (общий каталог).

    Returns:
        Словарь ``{"dir": str | None, "path": Path | None, "root": Path,
        "source": "arg" | "env" | "auto" | "auto_flat" | "none",
        "family": family, "candidates": [...]}``. ``root`` — каталог, где
        ищется замок (``lab/refs``).
    """
    from . import ROOT, REFS_DIR  # локально: пакет определяет ROOT ниже по файлу

    root = Path(REFS_DIR)
    candidates: list[str] = []
    if refs_arg:
        path = Path(str(refs_arg)).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return {
            "dir": str(path),
            "path": path,
            "root": _lock_root_for(path, root),
            "source": "arg",
            "family": family,
            "candidates": [str(path)],
        }
    env_value = os.environ.get("ORCH_REFS_DIR")
    if env_value:
        path = Path(env_value).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return {
            "dir": str(path),
            "path": path,
            "root": _lock_root_for(path, root),
            "source": "env",
            "family": family,
            "candidates": [str(path)],
        }
    family_dir = root / str(family or "")
    candidates.append(str(family_dir))
    if family and family_dir.is_dir():
        return {
            "dir": str(family_dir),
            "path": family_dir,
            "root": root,
            "source": "auto",
            "family": family,
            "candidates": candidates,
        }
    candidates.append(str(root))
    if root.is_dir() and any(root.glob("*.wav")):
        return {
            "dir": str(root),
            "path": root,
            "root": root,
            "source": "auto_flat",
            "family": family,
            "candidates": candidates,
        }
    return {
        "dir": None,
        "path": None,
        "root": root,
        "source": "none",
        "family": family,
        "candidates": candidates,
    }


def _lock_root_for(refs_dir: Path, default_root: Path) -> Path:
    """Где искать/писать замок: родитель, если там уже лежит замок, иначе lab/refs."""
    parent = refs_dir.parent
    if (parent / "REFS.lock.json").is_file():
        return parent
    if (refs_dir / "REFS.lock.json").is_file():
        return refs_dir
    return default_root


def lock_path(refs_root: str | Path | None = None) -> Path:
    """Путь к ``REFS.lock.json`` для корня рефов (по умолчанию ``lab/refs``)."""
    from . import REFS_DIR

    root = Path(refs_root) if refs_root is not None else Path(REFS_DIR)
    return root / "REFS.lock.json"


def write_lock(refs_root: str | Path, *, lock_file: str | Path | None = None) -> dict:
    """Собрать/обновить замок: sha256 всех рефов + сохранённое происхождение.

    Метаданные происхождения (``source_url``, ``license``, ``commercial_ok``,
    ``performer``, ``notes``) из уже существующего замка переносятся по
    относительному пути файла: замок можно пересобрать, не потеряв лицензии.
    """
    root = Path(refs_root)
    target = Path(lock_file) if lock_file is not None else lock_path(root)
    previous: dict[str, dict] = {}
    if target.is_file():
        try:
            old = json.loads(target.read_text(encoding="utf-8"))
            for item in old.get("files", []):
                key = str(item.get("path", "")).replace("\\", "/")
                if key:
                    previous[key] = {
                        field: item[field]
                        for field in (
                            "source_url",
                            "source_dataset",
                            "source_file",
                            "license",
                            "license_url",
                            "commercial_ok",
                            "performer",
                            "notes",
                            "fetched_by",
                            "fetched_at",
                            "bits",
                            "f0_dev_pct",
                            "measured_f0_hz",
                        )
                        if field in item
                    }
        except (OSError, ValueError):  # старый замок битый — пересоберём с нуля
            previous = {}
    files: list[dict] = []
    for family_dir in sorted(root.iterdir()) if root.is_dir() else []:
        if not family_dir.is_dir():
            continue
        items = discover(family_dir)
        _annotate(items)
        for item in items:
            relative = item.relative_to(root)
            payload = item.to_dict(family_dir)
            payload["path"] = relative
            payload["sha256"] = sha256_file(item.path)
            payload.update(previous.get(relative, {}))
            files.append(payload)
    lock = {
        "schema": REFS_SCHEMA,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "refs_root": str(root),
        "note": (
            "Референсные записи не коммитятся в git (чужая лицензия и размер); "
            "замок фиксирует sha256 и происхождение. Проверка: python -m harness.refs verify"
        ),
        "files": files,
        "summary": {
            "n_files": len(files),
            "total_bytes": sum(int(item.get("bytes") or 0) for item in files),
            "instruments": sorted({item["instrument"] for item in files}),
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(lock, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return lock


def verify_lock(refs_root: str | Path | None = None, *, lock_file: str | Path | None = None) -> dict:
    """Сверить локальные рефы с замком по sha256.

    Returns:
        ``{"status": "OK" | "MISMATCH" | "MISSING", "lock_path", "n_files",
        "mismatched": [...], "missing": [...], "extra": [...]}``.
    """
    root = Path(refs_root) if refs_root is not None else None
    target = Path(lock_file) if lock_file is not None else (lock_path(root) if root is not None else None)
    if root is None:  # без корня — взять lab/refs по умолчанию
        from . import REFS_DIR

        root = Path(REFS_DIR)
        target = target or lock_path(root)
    if target is None or not target.is_file():
        return {"status": "MISSING", "lock_path": str(target) if target else None, "n_files": 0, "mismatched": [], "missing": [], "extra": []}
    try:
        lock = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"status": "MISMATCH", "lock_path": str(target), "n_files": 0, "mismatched": [], "missing": [], "extra": [], "error": f"замок не читается: {exc}"}
    mismatched: list[str] = []
    missing: list[str] = []
    seen: set[str] = set()
    for item in lock.get("files", []):
        relative = str(item.get("path", "")).replace("\\", "/")
        if not relative:
            continue
        seen.add(relative)
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        if sha256_file(path) != item.get("sha256"):
            mismatched.append(relative)
    extra: list[str] = []
    for family_dir in sorted(root.iterdir()) if root.is_dir() else []:
        if not family_dir.is_dir():
            continue
        for item in discover(family_dir):
            relative = item.relative_to(root)
            if relative not in seen:
                extra.append(relative)
    if mismatched or missing:
        status = "MISMATCH"
    elif extra:
        status = "OK"
    else:
        status = "OK"
    return {
        "status": status,
        "lock_path": str(target),
        "n_files": len(lock.get("files", [])),
        "mismatched": mismatched,
        "missing": missing,
        "extra": extra,
    }


# ─────────────────────────────────────────────────────── CLI


def _print_human(result: dict) -> None:
    """Напечатать реестр/проверку человеку (кириллица в консоли — UTF-8)."""
    if "files" in result and "counts" in result:  # validate
        print(f"refs {result.get('refs_dir')}  family={result.get('family')}  status={result['status']}")
        print(
            f"файлов: {result['counts']['files']}  валидных: {result['counts']['valid']}  "
            f"обязательных: {result['counts']['required_present']}/{result['counts']['required_total']}"
        )
        for item in result["files"]:
            note = item.get("note") or "-"
            f0 = item.get("f0_hz")
            cents = item.get("pitch_error_cents")
            duration = item.get("duration_s")
            print(
                f"  {item['name']:<24} {note:<4} f0={f0 if f0 is None else round(f0, 2)} "
                f"({0.0 if cents is None else round(cents, 0):+.0f} ц)  {duration if duration is None else round(duration, 2)} с"
                + ("" if item.get("valid", True) else "  ❌ " + "; ".join(item.get("problems") or []))
            )
        if result.get("missing"):
            print("нет обязательных: " + ", ".join(result["missing"]))
        if result.get("recommended_missing"):
            print("нет желательных: " + ", ".join(result["recommended_missing"]))
        return
    if "lock_path" in result:  # verify_lock
        print(f"замок {result.get('lock_path')}: {result['status']}, файлов {result.get('n_files')}")
        for key in ("mismatched", "missing", "extra"):
            if result.get(key):
                print(f"  {key}: " + ", ".join(result[key]))
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main(argv=None) -> int:
    """CLI реестра: ``scan`` / ``verify`` / ``lock`` / ``where``.

    Коды выхода: 0 — PASS/SKIPPED/OK, 1 — WARN, 2 — FAIL/MISMATCH/MISSING.
    """
    import argparse

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        prog="python -m harness.refs",
        description="Референсные записи les.orchestra: реестр, проверка, замок",
    )
    parser.add_argument("command", choices=("scan", "verify", "lock", "where"), help="что сделать")
    parser.add_argument("--refs", default=None, help="каталог рефов (по умолчанию lab/refs/<семейство>)")
    parser.add_argument("--family", default=None, help="cello | contrabass | bowed_string")
    parser.add_argument("--json", action="store_true", help="печатать JSON целиком")
    args = parser.parse_args(argv)

    resolved = resolve_dir(args.refs, args.family)
    if args.command == "where":
        payload = {key: (str(value) if isinstance(value, Path) else value) for key, value in resolved.items()}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"источник: {resolved['source']}  каталог: {resolved['dir']}")
            print("кандидаты: " + ", ".join(resolved["candidates"]))
        return 0
    if args.command == "verify":
        result = verify_lock(resolved["root"], lock_file=None)
    elif args.command == "lock":
        result = write_lock(resolved["root"])
    else:
        result = validate(resolved["dir"], args.family)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        _print_human(result)
    status = result.get("status")
    if status in ("PASS", "SKIPPED", "OK"):
        return 0
    if status in ("WARN",):
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
