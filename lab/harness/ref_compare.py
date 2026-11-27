"""Сравнение синтезированного звука с референсными записями.

Метрики повторяют то, чем сравнивают инструменты в акустике смычковых:
1/3-октавный LTAS («long-term average spectrum»), его отклонение по полосам,
LSD (log-spectral distance) по сглаженной огибающей, спектральный центроид,
crest-фактор и длительность атаки. Обе записи перед сравнением нормируются по
RMS к -20 dBFS, поэтому уровень референса не важен — сравнивается тембр и
динамика, а не громкость файла.

Поддерживаемые записи: любые WAV, которые читает :mod:`harness.wav_io`
(PCM 16/24/32, IEEE float 32/64, моно/стерео, WAVE_FORMAT_EXTENSIBLE).
Ресемплинг — ``scipy.signal.resample_poly`` (scipy импортируется лениво,
чтобы модуль импортировался и без него); если scipy недоступен, включается
линейная интерполяция numpy, и это честно помечается в результате ключом
``resampler``.

Сеть полос: контракт требует ``20`` полос «50..12500 Гц». Строгая
1/3-октавная сетка на этом диапазоне содержит 25 центров (50, 63, …, 12500),
поэтому 20 полос заданы логарифмически ровно от 50 до 12500 Гц (шаг ~0.42
октавы); каждая полоса по-прежнему измеряется как 1/3-октавная — края
``fc/2**(1/6) … fc*2**(1/6)``. Центры доступны как
:data:`THIRD_OCTAVE_CENTERS_HZ`.

Две функции сравнения:

    * :func:`compare` — legacy-режим «один синтез на все рефы» (любая папка,
      любой WAV без разметки). Годится для быстрых проверок тембра, но
      сравнивать ноту A3 с рефом C2 бессмысленно: LTAS разъедется по высоте и
      это будет выглядеть как дефект синтеза. Поэтому в аудите он заменён на
      :func:`compare_refs`;
    * :func:`compare_refs` — режим с подбором синтеза под каждый реф: имя
      ``open_C2_arco.wav`` даёт ноту C2 и артикуляцию arco, для неё аудит
      рендерит ОТКРЫТУЮ НОТУ именно этой струны, и пара сравнивается
      «нота с нотой». Рефы без синтеза (``phrase_*``, ``pizz_*``) честно
      получают ``SKIPPED_NO_SYNTH``, а не участвуют в среднем.

Статусы :func:`compare_refs`:
    * ``SKIPPED_NO_REFS`` — нет папки/файлов; один раз печатается
      :data:`REFS_INSTRUCTIONS` в stderr, исключение не бросается;
    * ``OK`` — есть хотя бы одна сравнимая пара (остальные могут быть
      ``SKIPPED_NO_SYNTH`` или ``ERROR``);
    * ``NO_MATCHED_PAIRS`` — рефы есть, но синтеза под них не нашлось
      (например, только ``phrase_*``/``pizz_*``);
    * пары внутри — ``OK``, ``ERROR`` (битый/пустой WAV, пустой синтез) или
      ``SKIPPED_NO_SYNTH``; исключения наружу не выходят никогда.

Знак всех дельт — ``синтез − референс``.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from .wav_io import normalize_rms, read_wav

__all__ = [
    "REFS_INSTRUCTIONS",
    "compare",
    "compare_refs",
    "ltas_third_octave",
    "third_octave_edges",
    "lsd_db",
    "LSD",
    "spectral_centroid_hz",
    "crest_db",
    "attack_ms",
    "THIRD_OCTAVE_CENTERS_HZ",
    "N_BANDS",
]

#: Число полос LTAS (контракт: 20 полос 50..12500 Гц).
N_BANDS = 20

#: Центры полос, Гц: логарифмическая сетка от 50 до 12500 (20 значений).
THIRD_OCTAVE_CENTERS_HZ: tuple[float, ...] = tuple(
    float(center) for center in np.geomspace(50.0, 12500.0, N_BANDS)
)

#: Уровень «тишины» в полосе (ниже любого реального сигнала).
_SILENCE_DB = -240.0
_EPS = 1e-12

#: Инструкция для человека: какие wav положить в lab/refs/<инструмент>/.
REFS_INSTRUCTIONS = """\
РЕФЕРЕНСНЫЕ ЗАПИСИ ДЛЯ СРАВНЕНИЯ (harness.ref_compare)
======================================================
Положите записи в lab/refs/<семейство>/ — например lab/refs/cello/ или
lab/refs/contrabass/. Имена файлов важны: из них читаются нота и артикуляция,
и по ним аудит рендерит именно эту ноту для сравнения.

Обязательный минимум (иначе refs.registry = WARN):
    cello:       open_C2_arco.wav  (открытая C2, 2–4 с, без обрезки атаки)
                 open_A3_arco.wav  (открытая A3, 2–4 с)
    contrabass:  open_E1_arco.wav  (открытая E1, 2–4 с)
                 open_G2_arco.wav  (открытая G2, 2–4 с)

Желательно: open_G2_arco.wav / open_D3_arco.wav (виолончель),
open_A1_arco.wav (контрабас), phrase_detache.wav, pizz_C2.wav.
Фраза и пиццикато сейчас не сравниваются с синтезом (py-эталон умеет только
смычковую ноту): они собираются на будущее и в средний LSD не попадают.

Формат: RIFF WAVE, моно или стерео, PCM 16/24/32 либо IEEE float 32/64;
частота дискретизации любая — она пересэмплируется автоматически.
Уровень записи не важен: обе записи нормируются по RMS к -20 dBFS.
Не обрезайте атаку — она участвует в сравнении (10->90 %, окно 5 мс).
Высота проверяется: запись с нотой не из имени файла считается битой.

Регистрация и замок:
    python -m harness.refs scan --family cello   # реестр и проверка высоты
    python -m harness.refs lock                  # sha256 + лицензии (REFS.lock.json)
    python -m harness.refs verify                # сверить локальные файлы с замком
Записи не коммитятся в git: REFS.lock.json фиксирует sha256 и происхождение.

Пока файлов нет, сравнение возвращает status="SKIPPED_NO_REFS" и печатает
эту инструкцию; аудит продолжает работать без референсов.
"""


def third_octave_edges(
    centers=THIRD_OCTAVE_CENTERS_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Нижние и верхние края 1/3-октавных полос для заданных центров, Гц."""
    centers_arr = np.asarray(centers, dtype=np.float64)
    half = 2.0 ** (1.0 / 6.0)
    return centers_arr / half, centers_arr * half


def ltas_third_octave(
    x,
    fs: float,
    centers=THIRD_OCTAVE_CENTERS_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """LTAS в 1/3-октавных полосах: ``(centers_hz, level_db)``.

    Спектр — периодограмма с окном Ханна; мощность в полосе — сумма
    нормированной PSD по бинам, попавшим в ``[fc/2**(1/6), fc*2**(1/6))``.
    Нормировка на эквивалентную шумовую полосу и удвоение одностороннего
    спектра делают уровни сравнимыми для сигналов разной длины и калибруют
    шкалу: синус амплитуды ``A`` даёт в своей полосе ``10*log10(A**2/2)``.

    Для очень коротких сигналов в низких полосах может не оказаться ни одного
    бина — тогда берётся ближайший бин, чтобы уровень оставался конечным и
    метрика не превращалась в ``-inf``.

    Args:
        x: сигнал (``(n,)`` или ``(n, channels)``; каналы усредняются).
        fs: частота дискретизации, Гц.
        centers: центры полос, Гц (по умолчанию 20 полос 50..12500).

    Returns:
        ``(centers_hz float64[N], level_db float64[N])``.
    """
    centers_arr = np.asarray(centers, dtype=np.float64)
    mono = _mono_float(x)
    rate = float(fs)
    if mono.size == 0 or not math.isfinite(rate) or rate <= 0.0:
        return centers_arr, np.full(centers_arr.shape, _SILENCE_DB, dtype=np.float64)

    n = int(mono.size)
    window = np.hanning(n)
    window_energy = float(np.sum(window * window))
    if window_energy <= 0.0:
        # np.hanning(2) == [0, 0] — на двух отсчётах окно Ханна вырождено.
        window = np.ones(n, dtype=np.float64)
        window_energy = float(n)
    spectrum = np.fft.rfft(mono * window)
    # Мощность (односторонний спектр): удваиваем бины >0 и <Найквиста, чтобы
    # сумма по полосам сходилась с энергией сигнала (синус амплитуды A даёт
    # в своей полосе 10*log10(A**2/2)). Нормировка на сумму квадратов окна
    # делает результат независимым от длины записи.
    power = 2.0 * (np.abs(spectrum) ** 2) / (n * window_energy)
    power[0] *= 0.5
    if n % 2 == 0:
        power[-1] *= 0.5
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    low, high = third_octave_edges(centers_arr)
    levels = np.empty(centers_arr.shape, dtype=np.float64)
    for band, (edge_low, edge_high) in enumerate(zip(low, high)):
        mask = (freqs >= edge_low) & (freqs < edge_high)
        if np.any(mask):
            band_power = float(power[mask].sum())
        else:
            nearest = int(np.argmin(np.abs(freqs - centers_arr[band])))
            band_power = float(power[nearest]) if power.size else 0.0
        levels[band] = 10.0 * math.log10(band_power + _EPS)
    return centers_arr, levels


def lsd_db(synth_db, ref_db) -> float:
    """LSD (log-spectral distance) между двумя 1/3-окт. огибающими, дБ.

    ``sqrt(mean((synth_db - ref_db)**2))`` по конечным полосам. Алиас
    :data:`LSD` оставлен для краткости в audit.py.
    """
    synth = np.asarray(synth_db, dtype=np.float64)
    ref = np.asarray(ref_db, dtype=np.float64)
    delta = synth - ref
    delta = delta[np.isfinite(delta)]
    if delta.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(delta * delta)))


#: Короткий алиас для аудита/отчётов: LSD(synth_db, ref_db).
LSD = lsd_db


def spectral_centroid_hz(x, fs: float) -> float:
    """Спектральный центроид (взвешенное по мощности среднее частоты), Гц.

    Среднее значение сигнала вычитается: иначе постоянная составляющая
    «тянула» бы центроид к нулю. Для тишины возвращает 0.0.
    """
    mono = _mono_float(x)
    rate = float(fs)
    if mono.size == 0 or not math.isfinite(rate) or rate <= 0.0:
        return 0.0
    centered = mono - float(np.mean(mono))
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(mono.size))) ** 2
    total = float(spectrum.sum())
    if total <= 0.0:
        return 0.0
    freqs = np.fft.rfftfreq(mono.size, 1.0 / rate)
    return float(np.sum(freqs * spectrum) / total)


def crest_db(x) -> float:
    """Crest-фактор ``20*log10(peak/rms)``, дБ; для тишины 0.0."""
    mono = _mono_float(x)
    if mono.size == 0:
        return 0.0
    level = float(np.sqrt(np.mean(mono * mono)))
    if level <= 0.0:
        return 0.0
    return float(20.0 * math.log10(float(np.max(np.abs(mono)) / level) + _EPS))


def attack_ms(x, fs: float, window_ms: float = 5.0) -> float:
    """Длительность атаки 10→90 % огибающей RMS (окно 5 мс), мс.

    Огибающая — RMS в непересекающихся окнах по ``window_ms``; пороги берутся
    от максимума огибающей. Возвращает 0.0 для тишины/слишком короткого файла
    (лучше ноль, чем NaN: значение попадает в JSON-отчёт).
    """
    mono = _mono_float(x)
    rate = float(fs)
    if mono.size == 0 or not math.isfinite(rate) or rate <= 0.0:
        return 0.0
    hop = max(1, int(round(window_ms * 1e-3 * rate)))
    n_frames = mono.size // hop
    if n_frames < 1:
        return 0.0
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    envelope = np.sqrt(np.mean(frames * frames, axis=1))
    peak_level = float(envelope.max())
    if peak_level <= _EPS:
        return 0.0
    ten = np.nonzero(envelope >= 0.1 * peak_level)[0]
    ninety = np.nonzero(envelope >= 0.9 * peak_level)[0]
    first_ten = int(ten[0]) if ten.size else 0
    first_ninety = int(ninety[0]) if ninety.size else first_ten
    if first_ninety < first_ten:
        first_ninety = first_ten
    return float((first_ninety - first_ten) * hop / rate * 1000.0)


def compare_refs(
    synth_by_ref,
    fs: float,
    refs_dir: str | Path | None,
    *,
    registry: dict | None = None,
    source: str | None = None,
) -> dict:
    """Сравнить рефы с синтезом, подобранным ПОД КАЖДЫЙ реф (нота в ноту).

    Отличие от :func:`compare`: там один и тот же синтез сравнивается со всеми
    записями папки. Для аудита это неверно — ``open_C2_arco.wav`` и
    ``open_A3_arco.wav`` отличаются на октаву, и дельта LTAS между ними
    показывает высоту, а не тембр. Здесь вызывающая сторона даёт синтез на
    каждый файл: ``open_C2_arco.wav`` → рендер открытой C2 этой же модели.

    Args:
        synth_by_ref: отображение «имя файла рефа» → синтез. Значение — либо
            массив ``(n,)``/``(n, channels)``, либо словарь с ключом
            ``"synth"`` и необязательными ``"string"`` (имя струны),
            ``"note"`` и ``"f0_hz"`` — они попадают в отчёт, чтобы было видно,
            ЧТО с чем сравнивалось.
        fs: частота дискретизации синтезов, Гц.
        refs_dir: папка с ``*.wav``; ``None``/отсутствует/пуста — пропуск.
        registry: реестр :func:`harness.refs.validate` (пробрасывается в отчёт
            как есть, чтобы в JSON лежали и проверка рефов, и сравнение).
        source: откуда взялся каталог (``arg``/``env``/``auto``/``none``).

    Returns:
        Словарь со ``status`` (``SKIPPED_NO_REFS``/``OK``/``NO_MATCHED_PAIRS``),
        списком ``pairs`` (``OK``/``ERROR``/``SKIPPED_NO_SYNTH``) и
        ``summary`` по состоявшимся парам. Все числа конечные, исключения
        наружу не выходят.
    """
    refs_dir_text = None if refs_dir is None else str(refs_dir)
    directory = None if refs_dir is None else Path(refs_dir)
    wav_files: list[Path] = []
    if directory is not None and directory.is_dir():
        try:
            wav_files = sorted(
                (
                    item
                    for item in directory.iterdir()
                    if item.is_file() and item.suffix.lower() == ".wav"
                ),
                key=lambda item: item.name.casefold(),
            )
        except OSError:
            wav_files = []

    base = {
        "refs_dir": refs_dir_text,
        "source": source,
        "registry": registry,
    }
    if not wav_files:
        if directory is None:
            reason = "refs_dir не задан"
        elif not directory.is_dir():
            reason = f"папка {str(directory)!r} не существует"
        else:
            reason = f"в папке {str(directory)!r} нет .wav"
        print(REFS_INSTRUCTIONS, file=sys.stderr)
        return {
            "status": "SKIPPED_NO_REFS",
            "instructions": REFS_INSTRUCTIONS,
            "reason": reason,
            **base,
            "pairs": [],
            "summary": {
                "mean_lsd_db": None,
                "worst_band_db": None,
                "worst_band_hz": None,
                "n_pairs": 0,
                "n_total": 0,
                "n_skipped": 0,
            },
        }

    centers = np.asarray(THIRD_OCTAVE_CENTERS_HZ, dtype=np.float64)
    fs_synth = float(fs)
    pairs: list[dict] = []
    used_resamplers: set[str] = set()
    for wav_path in wav_files:
        entry = None if synth_by_ref is None else synth_by_ref.get(wav_path.name)
        if entry is None:
            pairs.append(
                {
                    "ref": wav_path.name,
                    "status": "SKIPPED_NO_SYNTH",
                    "reason": "нет синтеза под ноту/артикуляцию этого рефа",
                }
            )
            continue
        meta: dict = {}
        synth = entry
        if isinstance(entry, dict):
            meta = {key: entry.get(key) for key in ("string", "note", "f0_hz")}
            synth = entry.get("synth")
        try:
            mono = _mono_float(synth)
            if mono.size == 0:
                raise ValueError("пустой синтезированный сигнал")
            if not math.isfinite(fs_synth) or fs_synth <= 0.0:
                raise ValueError(f"некорректный fs={fs!r}")
            normalized = normalize_rms(mono, -20.0)
            _, synth_db = ltas_third_octave(normalized, fs_synth, centers)
            synth_centroid = spectral_centroid_hz(normalized, fs_synth)
            synth_crest = crest_db(normalized)
            synth_attack = attack_ms(normalized, fs_synth)
        except Exception as exc:  # синтез не должен ронять сравнение
            pairs.append(
                {
                    "ref": wav_path.name,
                    "status": "ERROR",
                    "error": f"синтез: {type(exc).__name__}: {exc}",
                    **{key: value for key, value in meta.items() if value is not None},
                }
            )
            continue
        try:
            ref_raw, ref_fs = read_wav(wav_path)
        except Exception as exc:
            pairs.append(
                {
                    "ref": wav_path.name,
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                    **{key: value for key, value in meta.items() if value is not None},
                }
            )
            continue
        try:
            ref_mono = _mono_float(ref_raw)
            if ref_mono.size == 0:
                raise ValueError("пустой референс")
            ref_resampled, resampler_name = _resample(ref_mono, float(ref_fs), fs_synth)
            used_resamplers.add(resampler_name)
            ref_normalized = normalize_rms(ref_resampled, -20.0)
            if ref_normalized.size == 0:
                raise ValueError("пустой референс после ресемплинга")
            _, ref_db = ltas_third_octave(ref_normalized, fs_synth, centers)
            delta_db = synth_db - ref_db
            pairs.append(
                {
                    "ref": wav_path.name,
                    "status": "OK",
                    **{key: value for key, value in meta.items() if value is not None},
                    "ref_fs": int(ref_fs),
                    "ref_duration_s": float(ref_normalized.size / fs_synth),
                    "ltas_centers_hz": [float(center) for center in centers],
                    "ltas_delta_db": [float(value) for value in delta_db],
                    "lsd_db": float(lsd_db(synth_db, ref_db)),
                    "centroid_delta_hz": float(
                        synth_centroid - spectral_centroid_hz(ref_normalized, fs_synth)
                    ),
                    "crest_delta_db": float(
                        synth_crest - crest_db(ref_normalized)
                    ),
                    "attack_delta_ms": float(
                        synth_attack - attack_ms(ref_normalized, fs_synth)
                    ),
                }
            )
        except Exception as exc:
            pairs.append(
                {
                    "ref": wav_path.name,
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                    **{key: value for key, value in meta.items() if value is not None},
                }
            )

    ok_pairs = [pair for pair in pairs if pair.get("status") == "OK"]
    skipped = sum(1 for pair in pairs if pair.get("status") == "SKIPPED_NO_SYNTH")
    summary = _summarize_matched(ok_pairs, n_total=len(pairs), n_skipped=skipped)
    status = "OK" if ok_pairs else "NO_MATCHED_PAIRS"
    return {
        "status": status,
        "instructions": REFS_INSTRUCTIONS,
        "resampler": "+".join(sorted(used_resamplers)) if used_resamplers else "none",
        **base,
        "pairs": pairs,
        "summary": summary,
    }


def compare(synth, fs: float, refs_dir: str | Path | None) -> dict:
    """Сравнить ОДИН синтез с референсными WAV из ``refs_dir`` (legacy).

    Оставлен для быстрых проверок «как звучит папка против одной ноты».
    В аудите вместо него :func:`compare_refs`: там синтез подбирается под
    ноту каждого рефа, иначе сравнение путает высоту с тембром.
    """
    return _compare_single(synth, fs, refs_dir)


def _compare_single(synth, fs: float, refs_dir: str | Path | None) -> dict:
    """Реализация legacy-сравнения «один синтез на все рефы».

    Обе стороны приводятся к моно, ресемплируются к ``fs`` синтеза (референс
    — через ``scipy.signal.resample_poly``/numpy-fallback) и нормируются по
    RMS к -20 dBFS. Для каждой пары считаются LTAS-дельта по 20 полосам, LSD,
    дельта центроида (Гц), дельта crest (дБ) и дельта атаки (мс); знак всех
    дельт — ``синтез − референс``.
    """
    refs_dir_text = None if refs_dir is None else str(refs_dir)
    directory = None if refs_dir is None else Path(refs_dir)
    wav_files: list[Path] = []
    if directory is not None and directory.is_dir():
        try:
            wav_files = sorted(
                (
                    item
                    for item in directory.iterdir()
                    if item.is_file() and item.suffix.lower() == ".wav"
                ),
                key=lambda item: item.name.casefold(),
            )
        except OSError:
            wav_files = []

    if not wav_files:
        if directory is None:
            reason = "refs_dir не задан"
        elif not directory.is_dir():
            reason = f"папка {str(directory)!r} не существует"
        else:
            reason = f"в папке {str(directory)!r} нет .wav"
        print(REFS_INSTRUCTIONS, file=sys.stderr)
        return {
            "status": "SKIPPED_NO_REFS",
            "refs_dir": refs_dir_text,
            "instructions": REFS_INSTRUCTIONS,
            "reason": reason,
            "pairs": [],
            "summary": {
                "mean_lsd_db": None,
                "worst_band_db": None,
                "worst_band_hz": None,
                "n_pairs": 0,
            },
        }

    centers = np.asarray(THIRD_OCTAVE_CENTERS_HZ, dtype=np.float64)

    # --- подготовка синтеза: один раз на все пары -------------------------
    synth_error: str | None = None
    fs_synth = 48000.0
    synth_ready: tuple[np.ndarray, np.ndarray, float, float, float] | None = None
    try:
        mono = _mono_float(synth)
        if mono.size == 0:
            raise ValueError("пустой синтезированный сигнал")
        fs_synth = float(fs)
        if not math.isfinite(fs_synth) or fs_synth <= 0.0:
            raise ValueError(f"некорректный fs={fs!r}")
        normalized = normalize_rms(mono, -20.0)
        _, synth_db = ltas_third_octave(normalized, fs_synth, centers)
        synth_ready = (
            normalized,
            synth_db,
            spectral_centroid_hz(normalized, fs_synth),
            crest_db(normalized),
            attack_ms(normalized, fs_synth),
        )
    except Exception as exc:  # синтез не должен ронять сравнение
        synth_error = f"{type(exc).__name__}: {exc}"

    # --- пары -------------------------------------------------------------
    pairs: list[dict] = []
    used_resamplers: set[str] = set()
    for wav_path in wav_files:
        try:
            ref_raw, ref_fs = read_wav(wav_path)
        except Exception as exc:
            pairs.append(
                {
                    "ref": wav_path.name,
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        try:
            if synth_ready is None:
                raise RuntimeError(synth_error or "синтез не подготовлен")
            normalized, synth_db, synth_centroid, synth_crest, synth_attack = synth_ready
            ref_mono = _mono_float(ref_raw)
            if ref_mono.size == 0:
                raise ValueError("пустой референс")
            ref_resampled, resampler_name = _resample(
                ref_mono, float(ref_fs), fs_synth
            )
            used_resamplers.add(resampler_name)
            ref_normalized = normalize_rms(ref_resampled, -20.0)
            if ref_normalized.size == 0:
                raise ValueError("пустой референс после ресемплинга")
            _, ref_db = ltas_third_octave(ref_normalized, fs_synth, centers)
            delta_db = synth_db - ref_db
            pairs.append(
                {
                    "ref": wav_path.name,
                    "status": "OK",
                    "ref_fs": int(ref_fs),
                    "ltas_centers_hz": [float(center) for center in centers],
                    "ltas_delta_db": [float(value) for value in delta_db],
                    "lsd_db": lsd_db(synth_db, ref_db),
                    "centroid_delta_hz": float(
                        synth_centroid
                        - spectral_centroid_hz(ref_normalized, fs_synth)
                    ),
                    "crest_delta_db": float(
                        synth_crest - crest_db(ref_normalized)
                    ),
                    "attack_delta_ms": float(
                        synth_attack - attack_ms(ref_normalized, fs_synth)
                    ),
                }
            )
        except Exception as exc:
            pairs.append(
                {
                    "ref": wav_path.name,
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    ok_pairs = [pair for pair in pairs if pair.get("status") == "OK"]
    return {
        "status": "OK",
        "refs_dir": refs_dir_text,
        "instructions": REFS_INSTRUCTIONS,
        "resampler": "+".join(sorted(used_resamplers)) if used_resamplers else "none",
        "pairs": pairs,
        "summary": _summarize(ok_pairs),
    }


def _mono_float(samples) -> np.ndarray:
    """Привести вход к моно float64 1-D; нечисловые значения → 0."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1) if arr.shape[1] > 0 else np.zeros(
            arr.shape[0], dtype=np.float64
        )
    elif arr.ndim > 2:
        raise ValueError(f"ожидается (n,) или (n, channels), получено {arr.shape}")
    flat = np.ravel(arr).astype(np.float64, copy=True)
    return np.nan_to_num(flat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _resample(x: np.ndarray, fs_in: float, fs_out: float) -> tuple[np.ndarray, str]:
    """Ресемплинг моно-сигнала; scipy — лениво, иначе numpy-интерполяция.

    Возвращает ``(samples, имя_метода)``; имя попадает в результат
    :func:`compare` ключом ``resampler``, чтобы отсутствие scipy было видно.
    """
    source = np.asarray(x, dtype=np.float64)
    if source.size == 0 or abs(fs_in - fs_out) <= 1e-9:
        return source.copy(), "none"

    resample_poly = None
    try:  # scipy импортируется только здесь: модуль живёт и без него
        from scipy.signal import resample_poly as _resample_poly

        resample_poly = _resample_poly
    except Exception:  # ImportError или сломанная установка — не наша беда
        resample_poly = None

    resampled: np.ndarray | None = None
    if resample_poly is not None:
        try:
            if abs(fs_in - round(fs_in)) < 1e-9 and abs(fs_out - round(fs_out)) < 1e-9:
                ratio = Fraction(int(round(fs_out)), int(round(fs_in)))
            else:
                ratio = Fraction(fs_out / fs_in).limit_denominator(100_000)
            resampled = np.asarray(
                resample_poly(source, ratio.numerator, ratio.denominator),
                dtype=np.float64,
            )
        except Exception:
            resampled = None
        if resampled is not None:
            return resampled, "scipy.signal.resample_poly"

    # scipy нет/сломан или ресемплинг не удался — линейная интерполяция numpy.
    n_out = max(1, int(round(source.size * fs_out / fs_in)))
    t_out = np.arange(n_out, dtype=np.float64) / fs_out
    t_in = np.arange(source.size, dtype=np.float64) / fs_in
    out = np.interp(t_out, t_in, source)
    return out, "numpy.interp"


def _summarize(ok_pairs: list[dict]) -> dict:
    """Сводка по успешным парам: средний LSD и худшая полоса."""
    if not ok_pairs:
        return {
            "mean_lsd_db": None,
            "worst_band_db": None,
            "worst_band_hz": None,
            "n_pairs": 0,
        }
    lsd_values = [
        float(pair["lsd_db"]) for pair in ok_pairs if math.isfinite(pair["lsd_db"])
    ]
    mean_lsd = float(np.mean(lsd_values)) if lsd_values else None
    worst_abs = -1.0
    worst_db = 0.0
    worst_hz = float(THIRD_OCTAVE_CENTERS_HZ[0])
    for pair in ok_pairs:
        for center, delta in zip(pair["ltas_centers_hz"], pair["ltas_delta_db"]):
            if math.isfinite(delta) and abs(delta) > worst_abs:
                worst_abs = abs(delta)
                worst_db = float(delta)
                worst_hz = float(center)
    return {
        "mean_lsd_db": mean_lsd,
        "worst_band_db": worst_db,
        "worst_band_hz": worst_hz,
        "n_pairs": int(len(ok_pairs)),
    }


def _summarize_matched(ok_pairs: list[dict], *, n_total: int, n_skipped: int) -> dict:
    """Сводка по состоявшимся парам + счётчики всех пар.

    ``n_pairs`` — сколько пар реально сравнено (по ним и считается среднее),
    ``n_total`` — сколько файлов в папке, ``n_skipped`` — сколько пропущено
    без синтеза. Разделение важно: два рефа из шести не должны выглядеть как
    полное покрытие.
    """
    summary = _summarize(ok_pairs)
    summary.update({"n_total": int(n_total), "n_skipped": int(n_skipped)})
    return summary
