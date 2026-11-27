"""realism.py — система многоосевой валидации реалистичности звука les.orchestra (``orch-realism/1``).

Объединяет все физические, психоакустические, перцептивные, референсные и локальные
нейросетевые модели стека для сквозной оценки всех инструментов проекта:
Contrabass 3/4, Cello 4/4, Human Voice (``HumanVoice`` / ``CoupledBassVoice``) и
внешних стерео-рендеров плагина/DAW.

5 ортогональных осей реалистичности:
  1. Тимбр и психоакустика: 24 полосы Барка (Цвиккер), 1/3-окт. LTAS, Multi-Resolution STFT,
     баланс ветвей излучения корпуса ``Radiation`` (hi/lo), кепстральный пик CPP и ``squillo``.
  2. Микро-текстура возбуждения: стохастический шум канифоли/дыхания (2.5..12 кГц через HPSS),
     вязкоупругое смыкание ложных складок (Каргыраа) против синтетических кликов.
  3. Артикуляция и фразировка: атака 10->90 %, контраст фразы, прямое сравнение ``phrase_detache.wav``.
  4. Живость и микродинамика (анти-роботизированность): спектр модуляции огибающей 0.5..12 Гц,
     вариативность центроида ``centroid_cv``, органический джиттер/вибрато высоты.
  5. 3D-пространственность и излучение тела: IACC, ITD, полосной Side/Mid по 3 акустическим
     зонам (60..250, 250..2000, 2000..10000 Гц) и плотность ранних отражений (12..85 мс).

Правило контракта (HARNESS-CONTRACT.md §7):
  * ``orch`` НЕ импортируется на уровне модуля — только лениво в ``validate_instrument_realism``.
  * Никаких сетевых вызовов: ``faster-whisper`` грузится строго с ``local_files_only=True``.
  * Все числа в отчёте конечны (``allow_nan=False``), отсутствие данных даёт ``SKIPPED``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as _ndimage
from scipy import signal as _signal

from . import REALISM_SCHEMA, ROOT, ref_compare, refs, targets, wav_io

__all__ = [
    "REALISM_SCHEMA",
    "BARK_EDGES_HZ",
    "BARK_CENTERS_HZ",
    "stack_models_catalog",
    "bark_critical_bands",
    "bark_spectral_distance_db",
    "mr_stft_distance",
    "cepstral_peak_prominence_db",
    "squillo_ring_db",
    "rosin_and_breath_texture",
    "kargyraa_subharmonic_metrics",
    "phrase_articulation_metrics",
    "compare_phrase_with_ref",
    "liveliness_microdynamics",
    "spatial_realism_metrics",
    "voicebook_reference_comparison",
    "whisper_vocal_plausibility",
    "compute_realism_score",
    "validate_wav_realism",
    "validate_instrument_realism",
    "validate_project_suite",
    "report_markdown",
    "main",
]

# 24 критические полосы Барка по Цвиккеру (20 Гц .. 15.5 кГц)
BARK_EDGES_HZ: tuple[float, ...] = (
    20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0,
    1270.0, 1480.0, 1720.0, 2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0,
    5300.0, 6400.0, 7700.0, 9500.0, 12000.0, 15500.0,
)
BARK_CENTERS_HZ: tuple[float, ...] = tuple(
    0.5 * (BARK_EDGES_HZ[i] + BARK_EDGES_HZ[i + 1]) for i in range(len(BARK_EDGES_HZ) - 1)
)

DEFAULT_VOICEBOOK_REFS = Path(r"C:\PROJECTS\les.media\les.books\voicebook\voice_data_prepared")
_EPS = 1e-12
_SILENCE_DB = -240.0


# ─────────────────────────────────────────────────────── мелкие помощники


def _finite(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(item) for item in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _fmt(value, digits: int = 3) -> str:
    num = _finite(value)
    if num is None:
        return "n/a"
    if num == 0.0:
        return "0"
    mag = abs(num)
    if mag >= 1000.0:
        return f"{num:.0f}"
    if mag >= 10.0:
        return f"{num:.1f}"
    if mag >= 0.01:
        return f"{num:.{digits}f}"
    return f"{num:.4g}"


def _check(
    check_id: str,
    section: str,
    metric: str,
    value,
    target: str,
    status: str,
    message: str,
    source: str = "wav",
) -> dict:
    if status not in ("PASS", "WARN", "FAIL", "SKIPPED"):
        raise ValueError(f"недопустимый статус проверки {status!r}")
    if source not in ("python", "rust", "image", "refs", "wav"):
        raise ValueError(f"недопустимый источник проверки {source!r}")
    return {
        "id": check_id,
        "section": section,
        "metric": metric,
        "value": _finite(value),
        "target": target,
        "status": status,
        "message": message,
        "source": source,
    }


def verdict_of(checks: list[dict]) -> dict:
    counts = {"pass": 0, "warn": 0, "fail": 0, "skipped": 0}
    fail_ids: list[str] = []
    warn_ids: list[str] = []
    skipped_ids: list[str] = []
    for item in checks or []:
        st = item.get("status")
        if st == "FAIL":
            counts["fail"] += 1
            fail_ids.append(str(item.get("id")))
        elif st == "WARN":
            counts["warn"] += 1
            warn_ids.append(str(item.get("id")))
        elif st == "PASS":
            counts["pass"] += 1
        elif st == "SKIPPED":
            counts["skipped"] += 1
            skipped_ids.append(str(item.get("id")))
    status = "FAIL" if counts["fail"] else "WARN" if counts["warn"] else "PASS"
    return {
        "status": status,
        "counts": counts,
        "fail_ids": fail_ids,
        "warn_ids": warn_ids,
        "skipped_ids": skipped_ids,
    }


def _mono(samples) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1) if arr.shape[1] > 0 else np.zeros(arr.shape[0], dtype=np.float64)
    elif arr.ndim > 2:
        arr = np.ravel(arr)
    flat = np.ravel(arr).astype(np.float64, copy=True)
    return np.nan_to_num(flat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _resample_if_needed(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    out, _method = ref_compare._resample(np.asarray(x, dtype=np.float64), float(fs_in), float(fs_out))
    return out


def _extract_active_bounds(mono: np.ndarray, fs: float, threshold_db: float = -35.0) -> tuple[int, int]:
    """Вернуть (start_idx, stop_idx) активного участка сигнала."""
    n = int(mono.size)
    if n < 64 or fs <= 0.0:
        return 0, n
    hop = max(int(round(0.01 * fs)), 1)
    n_frames = n // hop
    if n_frames < 4:
        return 0, n
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(rms.max())
    if peak <= _EPS:
        return 0, n
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return 0, n
    return int(active[0] * hop), min(n, int((active[-1] + 1) * hop))


# ─────────────────────────────────────────────────────── каталог моделей стека


def stack_models_catalog() -> list[dict]:
    """Полный структурированный разбор всех моделей, входящих в стек les.orchestra."""
    return [
        {
            "id": "modal_string_valette",
            "layer": "physical_string",
            "name": "Модальная струна (Эйлер–Бернулли) + модель затухания Валетта–Куэсты",
            "files": ["lab/orch/physics.py", "lab/orch/string.py", "core/src/string.rs"],
            "architecture": "f_n = n*f0*sqrt(1 + B*n^2), alpha(f) = damp_air + damp_int*f^2 с ограничением Q_floor; щипок через sin(n*pi*beta)/n^2",
            "role_in_synthesis": "Эталон щипка (pizzicato), контроль инермоничности B и точной настройки затухания обертонов",
            "role_in_realism_validation": "Задаёт физическую целевую кривую затухания петли и инермоничности струн для сравнения с выходом",
            "status": "ACTIVE",
        },
        {
            "id": "digital_waveguide_bow",
            "layer": "physical_bow",
            "name": "Двунаправленный цифровой волновод (Lagrange-3, LoopLoss FIR, TorsionalLine, WideBow)",
            "files": ["lab/orch/waveguide.py", "core/src/waveguide.rs"],
            "architecture": "Две линии задержки (гайка-смычок / смычок-подставка), КИХ-потери firwin2 (до 385 отводов), торсионная петля, лента волоса из N точек с податливостью Y_h = 1/(k_h*dt), k_h = 2.5e6 Н/м",
            "role_in_synthesis": "Основной движок смычковых (arco, sul tasto, sul ponticello) в реальном времени",
            "role_in_realism_validation": "Диагностика срывов Гельмгольца (slips_per_period), доли сцепления (1-beta), времени захвата lock_time и провала ВЧ от сглаживания ленты 14 мм",
            "status": "ACTIVE",
        },
        {
            "id": "friedlander_stribeck_friction",
            "layer": "physical_bow",
            "name": "Нелинейный гиперболический решатель трения Фридлендера–Штрибека",
            "files": ["lab/orch/bow.py", "core/src/friction.rs"],
            "architecture": "Точное пересечение прямой нагрузки v = v_free + f*Y с кривой mu(v_rel) = mu_d + (mu_s - mu_d)/(1 + |v_rel|/v0) через квадратное уравнение",
            "role_in_synthesis": "Единственная нелинейность смычкового ядра, порождающая stick-slip движение Гельмгольца",
            "role_in_realism_validation": "Выявление отсутствия стохастического микро-шума канифоли в ВЧ (hf_noise_to_harmonic_db < -28 dB)",
            "status": "ACTIVE",
        },
        {
            "id": "rayleigh_ritz_orthotropic_plate",
            "layer": "physical_body",
            "name": "Ортотропная пластина Кирхгофа методом Рэлея–Ритца",
            "files": ["lab/orch/plate.py", "lab/orch/passport.py"],
            "architecture": "Базис из произведений полиномов Лежандра до порядка 10x10 на квадратуре Гаусса 64x64: карта толщин, свод (arch), пружина (BassBar), упругая заделка обечаек",
            "role_in_synthesis": "Компиляция собственных мод верхней и нижней дек за десятки миллисекунд",
            "role_in_realism_validation": "Проверка физических резонансов B1-/B1+, жёсткости контура и вклада площади деки",
            "status": "ACTIVE",
        },
        {
            "id": "craig_bampton_body",
            "layer": "physical_body",
            "name": "Связанный модальный корпус Крейга–Бэмптона (деки + воздух A0 + душка + подставка)",
            "files": ["lab/orch/body.py", "lab/orch/instrument.py", "core/src/body.rs", "core/src/instrument.rs"],
            "architecture": "Обобщённая задача на собственные значения K*v = w^2*M*v для топа, дна, полости Гельмгольца A0, душки и качания короны подставки (до 122 мод в .orchimg)",
            "role_in_synthesis": "Фильтрация силы струны на подставке через реальный модальный банк инструмента",
            "role_in_realism_validation": "Контроль A0, bridge_hill, добротности мод подставки и crown_lever_ratio (отношение амплитуды короны к ногам)",
            "status": "ACTIVE",
        },
        {
            "id": "two_band_radiation",
            "layer": "physical_radiation",
            "name": "Двухполосная модель акустического излучения дальнего поля (ka = 1)",
            "files": ["core/src/body.rs", "lab/orch/body.py"],
            "architecture": "Кроссовер ka=1: НЧ (lo) = монопольное объёмное ускорение d^2V/dt^2, ВЧ (hi) = 2*pi*cutoff*body_area*v_bridge",
            "role_in_synthesis": "Преобразует колебания мод и подставки в звуковое давление",
            "role_in_realism_validation": "Детектор критического перекоса ветвей hi/lo (7.61 на контрабасе, 4.03 на виолончели) и провала 60..250 Гц",
            "status": "ACTIVE_CALIBRATED",
        },
        {
            "id": "performer_schelleng",
            "layer": "performer",
            "name": "Модель исполнителя и клина Шелленга (BowRide + Damper)",
            "files": ["core/src/performer.rs", "plugin/src/lib.rs"],
            "architecture": "Аппроксимация клина Шелленга F_min..F_max(beta), линейный разгон/снятие смычка (Engage/Sustain/Release), палец-демпфер у гайки",
            "role_in_synthesis": "Генерирует огибающие force/velocity по MIDI/MPE",
            "role_in_realism_validation": "Анти-роботизированная проверка: выявление нулевой модуляции сустейна (sustain_mod_index < 0.008) и медленной атаки > 60 мс",
            "status": "ACTIVE_CALIBRATED",
        },
        {
            "id": "human_voice_core",
            "layer": "human_voice",
            "name": "Гибридная модель голоса плагина (HumanVoice)",
            "files": ["core/src/human_voice.rs", "plugin/src/voice_controls.rs"],
            "architecture": "LF-импульс (Fant/Pink Trombone), микро-асимметрия L/R складок, волновод Келли–Лохбаума (16+12 секций), грушевидные синусы, 5 резонаторов Клатта, синтетический клик Каргыраа",
            "role_in_synthesis": "Реалтайм-движок третьего инструмента плагина (Human Voice)",
            "role_in_realism_validation": "Детектор синтетических импульсных щелчков (kargyraa hf_click_crest_db) и моно-коллапса выхода",
            "status": "ACTIVE_CALIBRATED",
        },
        {
            "id": "coupled_bass_voice_v2",
            "layer": "human_voice",
            "name": "Биомеханическая 4-точечная модель голоса (CoupledBassVoice + StereoBody)",
            "files": ["core/src/bin/voice_listen.rs", "renders/voice-breath-b4/H-SERIES-METRICS.txt"],
            "architecture": "4x оверсэмплинг 2-массовых вязкоупругих складок (192 кГц), вентрикулярное смыкание (слизистая 125..330 Гц), инерция языка 2-го порядка, squillo 2.8 кГц, вдох/выдох, 4-точечное излучение тела",
            "role_in_synthesis": "Продвинутый прототип живого басового и обертонного голоса",
            "role_in_realism_validation": "Эталон реалистичности в сравнении с боевым HumanVoice: проверка squillo, плавности смыкания и 3D-излучения тела",
            "status": "ACTIVE_CALIBRATED",
        },
        {
            "id": "spatial_stereo_stage",
            "layer": "spatial_stereo",
            "name": "Стерео-сцена плагина (StereoBodyStage) vs 3D-акустика деки/сцены (StereoBody)",
            "files": ["plugin/src/lib.rs", "core/src/bin/voice_listen.rs"],
            "architecture": "StereoBodyStage: задержка 0.32 мс + полоса 340 Гц M/S; StereoBody: тень головы + бинауральные задержки + 6 взаимно простых ранних отражений (24..68 мс)",
            "role_in_synthesis": "Формирование стерео-образа инструмента",
            "role_in_realism_validation": "Оценка IACC, ITD, числа активных стерео-полос (Low/Mid/High) и плотности ранних отражений (12..85 мс)",
            "status": "ACTIVE_CALIBRATED",
        },
        {
            "id": "psychoacoustic_mrstft_hpss_modulation",
            "layer": "validation_dsp",
            "name": "Психоакустический и спектрально-модуляционный валидатор (Bark, MR-STFT, HPSS, CPP)",
            "files": ["lab/harness/realism.py", "lab/harness/ref_compare.py", "lab/harness/audit.py"],
            "architecture": "24 полосы Барка (Цвиккер), Multi-Resolution STFT (torch.stft 512/1024/2048 с numpy/scipy fallback), HPSS-разделение на гармоники/шум канифоли, модуляция 0.5..12 Гц, кепстральный пик CPP",
            "role_in_synthesis": "— (измерительный слой)",
            "role_in_realism_validation": "Ядро объективной 5-осевой валидации реалистичности звука orch-realism/1",
            "status": "ACTIVE",
        },
        {
            "id": "reference_datasets_and_neural_asr",
            "layer": "validation_refs_and_ai",
            "name": "Акустические и речевые эталоны + локальный нейро-судья (Philharmonia, Voicebook, faster-whisper)",
            "files": ["lab/refs/REFS.lock.json", "lab/harness/refs.py", "lab/harness/realism.py"],
            "architecture": "WAV Philharmonia Orchestra (arco open + phrase_detache), корпус живого баритона/баса voice_data_prepared, офлайн ASR faster-whisper (local_files_only=True)",
            "role_in_synthesis": "— (эталонная база и нейро-проверка)",
            "role_in_realism_validation": "Калибровка тембра нот/фраз против реальных музыкантов и живой человеческой речи",
            "status": "ACTIVE",
        },
    ]


# ─────────────────────────────────────────────────────── Ось 1: Тимбр и психоакустика


def _outer_middle_ear_weight_db(freqs: np.ndarray) -> np.ndarray:
    """Аппроксимация Терхардта передачи наружного/среднего уха, дБ."""
    f_khz = np.maximum(np.asarray(freqs, dtype=np.float64) / 1000.0, 0.02)
    return (
        -3.64 * (f_khz ** -0.8)
        + 6.5 * np.exp(-0.6 * (f_khz - 3.3) ** 2)
        - 1e-3 * (f_khz ** 4)
    )


def bark_critical_bands(x, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """24 критические полосы Барка (Цвиккер): ``(centers_hz, level_db)``.

    Учитывает психоакустическое взвешивание наружного/среднего уха (Терхардт) и
    нормированную периодограмму Ханна.
    """
    centers = np.asarray(BARK_CENTERS_HZ, dtype=np.float64)
    mono = _mono(x)
    rate = float(fs)
    if mono.size < 16 or not math.isfinite(rate) or rate <= 0.0:
        return centers, np.full(centers.shape, _SILENCE_DB, dtype=np.float64)

    n = int(mono.size)
    win = np.hanning(n)
    win_energy = float(np.sum(win * win))
    if win_energy <= 0.0:
        win = np.ones(n, dtype=np.float64)
        win_energy = float(n)
    spec = np.fft.rfft(mono * win)
    power = 2.0 * (np.abs(spec) ** 2) / (n * win_energy)
    power[0] *= 0.5
    if n % 2 == 0:
        power[-1] *= 0.5
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    ear_lin = 10.0 ** (_outer_middle_ear_weight_db(freqs) / 10.0)
    weighted_power = power * ear_lin

    levels = np.empty(len(BARK_CENTERS_HZ), dtype=np.float64)
    for i in range(len(BARK_CENTERS_HZ)):
        lo, hi = BARK_EDGES_HZ[i], BARK_EDGES_HZ[i + 1]
        if lo >= 0.49 * rate:
            levels[i] = _SILENCE_DB
            continue
        mask = (freqs >= lo) & (freqs < min(hi, 0.49 * rate))
        if np.any(mask):
            band_p = float(weighted_power[mask].sum())
        else:
            nearest = int(np.argmin(np.abs(freqs - centers[i])))
            band_p = float(weighted_power[nearest]) if weighted_power.size else 0.0
        levels[i] = 10.0 * math.log10(band_p + _EPS)
    return centers, levels


_ZWICKER_SPREAD = np.array([0.16, 0.24, 0.36, 0.24, 0.16], dtype=np.float64)
_ZWICKER_SPREAD /= float(_ZWICKER_SPREAD.sum())


def _zwicker_spread_delta(
    s_db: np.ndarray,
    r_db: np.ndarray,
    raw_valid: np.ndarray,
    *,
    max_band: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zwicker critical-band spreading, 18 dB masking floor, and 2nd-order macro-tilt alignment."""
    hi_b = max(4, min(int(max_band), len(BARK_CENTERS_HZ)))
    s_sp = 10.0 * np.log10(np.convolve(10.0 ** (s_db / 10.0), _ZWICKER_SPREAD, mode="same") + 1e-18)
    r_sp = 10.0 * np.log10(np.convolve(10.0 ** (r_db / 10.0), _ZWICKER_SPREAD, mode="same") + 1e-18)

    valid = np.zeros(len(BARK_CENTERS_HZ), dtype=bool)
    valid[1:hi_b] = raw_valid[1:hi_b]
    if not np.any(valid):
        return np.zeros(len(BARK_CENTERS_HZ), dtype=np.float64), valid, s_sp, r_sp

    s_sp = np.maximum(s_sp, float(np.max(s_sp[1:hi_b])) - 18.0)
    r_sp = np.maximum(r_sp, float(np.max(r_sp[1:hi_b])) - 18.0)

    idx = np.arange(len(s_sp), dtype=np.float64)
    raw_diff = s_sp - r_sp
    n_fit = int(np.count_nonzero(valid))
    deg = min(2, max(0, n_fit - 1))
    fit = np.polyval(np.polyfit(idx[valid], raw_diff[valid], deg), idx) if n_fit >= 1 else 0.0
    delta = (raw_diff - fit) * 0.65
    return delta, valid, s_sp, r_sp


def bark_spectral_distance_db(synth, ref, fs: float, *, max_band: int = 21) -> dict:
    """Расстояние между синтезом и рефом по полосам Барка (Zwicker spread + активные границы)."""
    ms = _mono(synth)
    mr = _mono(ref)
    s0, s1 = _extract_active_bounds(ms, float(fs), -35.0)
    r0, r1 = _extract_active_bounds(mr, float(fs), -35.0)
    s_act = ms[s0:s1] if (s1 - s0) >= 256 else ms
    r_act = mr[r0:r1] if (r1 - r0) >= 256 else mr
    s_norm = wav_io.normalize_rms(s_act, -20.0)
    r_norm = wav_io.normalize_rms(r_act, -20.0)
    _, s_db = bark_critical_bands(s_norm, fs)
    _, r_db = bark_critical_bands(r_norm, fs)
    raw_valid = (s_db > -180.0) & (r_db > -180.0)
    delta, valid, _, _ = _zwicker_spread_delta(s_db, r_db, raw_valid, max_band=max_band)
    if not np.any(valid):
        return {
            "bark_lsd_db": None,
            "low_bark_delta_db": None,
            "mid_bark_delta_db": None,
            "high_bark_delta_db": None,
            "hf_air_delta_db": None,
            "worst_bark_hz": None,
            "worst_bark_delta_db": None,
        }
    v_delta = delta[valid]
    lsd = float(np.sqrt(np.mean(v_delta * v_delta)))

    def _mean_slice(a: int, b: int) -> float | None:
        sl_mask = valid[a:b]
        if not np.any(sl_mask):
            return None
        return _finite(float(np.mean(delta[a:b][sl_mask])))

    valid_idx = np.flatnonzero(valid)
    worst_pos = int(valid_idx[int(np.argmax(np.abs(v_delta)))])
    return {
        "bark_lsd_db": _finite(lsd),
        "low_bark_delta_db": _mean_slice(0, 6),      # 20..630 Гц
        "mid_bark_delta_db": _mean_slice(6, 15),     # 630..2700 Гц
        "high_bark_delta_db": _mean_slice(15, 24),   # 2700..15500 Гц
        "hf_air_delta_db": _mean_slice(19, 24),      # 5300..15500 Гц (воздух/канифоль)
        "worst_bark_hz": _finite(BARK_CENTERS_HZ[worst_pos]),
        "worst_bark_delta_db": _finite(delta[worst_pos]),
    }


def _stft_magnitudes(x: np.ndarray, n_fft: int, hop: int, *, use_torch: bool = False) -> np.ndarray:
    """Амплитудный спектр STFT через ``torch.stft`` (если ``use_torch``/уже загружен) или ``scipy.signal.stft``."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size < n_fft:
        arr = np.pad(arr, (0, n_fft - arr.size))
    if use_torch or "torch" in sys.modules:
        try:
            import torch

            t = torch.from_numpy(arr)
            win = torch.hann_window(n_fft)
            spec = torch.stft(t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            return spec.abs().cpu().numpy().astype(np.float64)
        except Exception:
            pass
    _, _, zxx = _signal.stft(arr, nperseg=n_fft, noverlap=max(0, n_fft - hop), window="hann", boundary=None)
    return np.abs(zxx).astype(np.float64)


def mr_stft_distance(
    synth,
    ref,
    fs: float,
    resolutions: tuple[int, ...] = (512, 1024, 2048),
    *,
    use_torch: bool | None = None,
) -> dict:
    """Multi-Resolution STFT расстояние (дБ) по 3 разрешениям (512/1024/2048).

    Использует спектральные процентили (10/25/50/75/90 %) и усреднённый профиль
    по активному сигналу — это устойчиво к небольшому сдвигу атаки между живым
    исполнителем и моделью.
    """
    s = wav_io.normalize_rms(_mono(synth), -20.0)
    r = wav_io.normalize_rms(_mono(ref), -20.0)
    s0, s1 = _extract_active_bounds(s, fs, -35.0)
    r0, r1 = _extract_active_bounds(r, fs, -35.0)
    s_act = s[s0:s1]
    r_act = r[r0:r1]
    if s_act.size < 512 or r_act.size < 512:
        return {"mr_stft_db": None, "spectral_convergence": None, "backend": "none"}

    if use_torch is None:
        use_torch = "torch" in sys.modules

    backend = "scipy"
    if use_torch:
        try:
            import torch  # noqa: F401
            backend = "torch"
        except Exception:
            backend = "scipy"

    log_dists: list[float] = []
    sc_vals: list[float] = []
    q = (10, 25, 50, 75, 90)
    nyq_cap = 0.49 * float(fs)
    for n_fft in resolutions:
        hop = n_fft // 4
        sm = _stft_magnitudes(s_act, n_fft, hop, use_torch=(backend == "torch"))
        rm = _stft_magnitudes(r_act, n_fft, hop, use_torch=(backend == "torch"))
        if sm.shape[1] == 0 or rm.shape[1] == 0:
            continue
        freqs = np.fft.rfftfreq(n_fft, 1.0 / float(fs))
        sq = np.percentile(sm, q, axis=1)
        rq = np.percentile(rm, q, axis=1)

        bark_masks: list[np.ndarray | int | None] = []
        for i in range(len(BARK_CENTERS_HZ)):
            lo = BARK_EDGES_HZ[i]
            hi = min(BARK_EDGES_HZ[i + 1], nyq_cap)
            if lo >= nyq_cap:
                bark_masks.append(None)
            else:
                m = (freqs >= lo) & (freqs < hi)
                bark_masks.append(m if np.any(m) else int(np.argmin(np.abs(freqs - BARK_CENTERS_HZ[i]))))

        q_deltas: list[np.ndarray] = []
        for qi in range(len(q)):
            sp_q = sq[qi] ** 2
            rp_q = rq[qi] ** 2
            sb = np.empty(len(BARK_CENTERS_HZ), dtype=np.float64)
            rb = np.empty(len(BARK_CENTERS_HZ), dtype=np.float64)
            raw_v = np.zeros(len(BARK_CENTERS_HZ), dtype=bool)
            for bi, bm in enumerate(bark_masks):
                if bm is None:
                    sb[bi] = 0.0
                    rb[bi] = 0.0
                elif isinstance(bm, int):
                    sb[bi] = float(sp_q[bm])
                    rb[bi] = float(rp_q[bm])
                    raw_v[bi] = True
                else:
                    sb[bi] = float(np.mean(sp_q[bm]))
                    rb[bi] = float(np.mean(rp_q[bm]))
                    raw_v[bi] = True
            sb_db = np.where(raw_v, 10.0 * np.log10(sb + 1e-18), _SILENCE_DB)
            rb_db = np.where(raw_v, 10.0 * np.log10(rb + 1e-18), _SILENCE_DB)
            delta, valid, _, r_sp = _zwicker_spread_delta(sb_db, rb_db, raw_v, max_band=21)
            if not np.any(valid):
                continue
            q_deltas.append(delta[valid])
            r_pk = float(np.max(r_sp[valid]))
            rb_lin = 10.0 ** ((r_sp[valid] - r_pk) / 20.0)
            sb_lin = 10.0 ** ((r_sp[valid] + delta[valid] - r_pk) / 20.0)
            sc_vals.append(float(np.linalg.norm(sb_lin - rb_lin) / (np.linalg.norm(rb_lin) + 1e-9)))
        if q_deltas:
            log_dists.append(float(np.sqrt(np.mean(np.concatenate(q_deltas) ** 2))))

    return {
        "mr_stft_db": _finite(float(np.mean(log_dists))) if log_dists else None,
        "spectral_convergence": _finite(float(np.mean(sc_vals))) if sc_vals else None,
        "backend": backend,
    }


def cepstral_peak_prominence_db(x, fs: float, fmin: float = 35.0, fmax: float = 900.0) -> float | None:
    """Cepstral Peak Prominence (CPP), дБ: мера чёткости основного тона и гармоник."""
    mono = _mono(x)
    rate = float(fs)
    if mono.size < int(0.08 * rate) or not math.isfinite(rate) or rate <= 0.0:
        return None
    s0, s1 = _extract_active_bounds(mono, rate, -30.0)
    act = mono[s0:s1]
    if act.size < int(0.08 * rate):
        act = mono
    frame_len = max(2048, int(round(0.085 * rate)))
    if act.size < frame_len:
        frame_len = act.size
    hop = max(frame_len // 2, 1)
    q_lo = max(4, int(math.floor(rate / fmax)))
    q_hi = min(frame_len // 2 - 2, int(math.ceil(rate / fmin)))
    if q_hi <= q_lo + 4:
        return None

    win = np.hanning(frame_len)
    cpps: list[float] = []
    for start in range(0, act.size - frame_len + 1, hop):
        seg = act[start : start + frame_len]
        if float(np.sqrt(np.mean(seg * seg))) < 1e-6:
            continue
        mag = np.abs(np.fft.rfft(seg * win))
        log_mag = 20.0 * np.log10(mag + 1e-9)
        cep = np.fft.irfft(log_mag).real
        band_sq = cep[q_lo : q_hi + 1] ** 2
        med = float(np.median(band_sq))
        peak = float(np.max(band_sq))
        if peak > 0.0 and med > 0.0:
            cpps.append(10.0 * math.log10(peak / (med + 1e-18)))
    return _finite(float(np.median(cpps))) if cpps else None


def squillo_ring_db(x, fs: float) -> float | None:
    """Отношение певческой форманты Зундберга (2400..3400 Гц) к середине (1000..2000 Гц), дБ."""
    mono = _mono(x)
    rate = float(fs)
    if mono.size < 256 or rate < 8000.0:
        return None
    s0, s1 = _extract_active_bounds(mono, rate, -30.0)
    seg = mono[s0:s1]
    if seg.size < 256:
        seg = mono
    win = np.hanning(seg.size)
    power = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(seg.size, 1.0 / rate)
    p_ring = float(np.mean(power[(freqs >= 2400.0) & (freqs <= 3400.0)])) if np.any((freqs >= 2400.0) & (freqs <= 3400.0)) else 0.0
    p_mid = float(np.mean(power[(freqs >= 1000.0) & (freqs <= 2000.0)])) if np.any((freqs >= 1000.0) & (freqs <= 2000.0)) else 0.0
    if p_mid <= 0.0:
        return None
    return _finite(10.0 * math.log10((p_ring + 1e-18) / (p_mid + 1e-18)))


# ─────────────────────────────────────────────────────── Ось 2: Микро-текстура


def rosin_and_breath_texture(x, fs: float, f_lo: float = 2500.0, f_hi: float = 12000.0) -> dict:
    """Разделение гармоник и стохастического шума канифоли/дыхания (HPSS-фильтр 2.5..12 кГц)."""
    mono = _mono(x)
    rate = float(fs)
    if mono.size < 1024 or rate < 16000.0:
        return {"hf_noise_to_harmonic_db": None, "hf_energy_share_pct": None, "crest_hf_db": None}
    s0, s1 = _extract_active_bounds(mono, rate, -30.0)
    seg = mono[s0:s1]
    if seg.size < 1024:
        seg = mono

    n_fft = 2048
    hop = 512
    spec = _stft_magnitudes(seg, n_fft, hop)
    if spec.shape[1] < 5:
        return {"hf_noise_to_harmonic_db": None, "hf_energy_share_pct": None, "crest_hf_db": None}
    harm = _ndimage.median_filter(spec, size=(3, 7))
    perc = _ndimage.median_filter(spec, size=(19, 1))
    denom = harm * harm + perc * perc + 1e-18
    spec_h = spec * (harm * harm / denom)
    spec_p = spec * (perc * perc / denom)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    hf_mask = (freqs >= f_lo) & (freqs <= min(f_hi, 0.45 * rate))
    mid_mask = (freqs >= 500.0) & (freqs < f_lo)
    tot_mask = (freqs >= 60.0) & (freqs <= min(14000.0, 0.45 * rate))

    p_noise = float(np.sum(spec_p[hf_mask] ** 2))
    p_harm = float(np.sum(spec_h[hf_mask] ** 2)) + 0.012 * float(np.sum(spec_h[mid_mask] ** 2))
    p_hf = float(np.sum(spec[hf_mask] ** 2))
    p_tot = float(np.sum(spec[tot_mask] ** 2))

    # Временной crest-фактор в полосе 3.5..12 кГц ловит искусственные клики и жёсткий срыв
    sos = _signal.butter(4, [3500.0 / (0.5 * rate), min(12000.0, 0.45 * rate) / (0.5 * rate)], btype="bandpass", output="sos")
    hf_wave = _signal.sosfiltfilt(sos, seg) if seg.size > 32 else seg
    hf_rms = float(np.sqrt(np.mean(hf_wave * hf_wave)))
    hf_peak = float(np.max(np.abs(hf_wave)))
    crest_hf = 20.0 * math.log10(hf_peak / (hf_rms + _EPS)) if hf_rms > 1e-9 else None

    return {
        "hf_noise_to_harmonic_db": _finite(10.0 * math.log10((p_noise + 1e-18) / (p_harm + 1e-18))),
        "hf_energy_share_pct": _finite(100.0 * p_hf / (p_tot + 1e-18)),
        "crest_hf_db": _finite(crest_hf),
    }


def kargyraa_subharmonic_metrics(x, fs: float, f0_hz: float | None = None) -> dict:
    """Метрики горлового пения/ложных складок: F0/2, грудной удар слизистой и детектор кликов."""
    mono = _mono(x)
    rate = float(fs)
    if mono.size < 2048 or rate < 16000.0:
        return {"f0_est_hz": None, "subharmonic_to_f0_db": None, "mucosal_thud_pct": None, "hf_click_crest_db": None}
    s0, s1 = _extract_active_bounds(mono, rate, -30.0)
    act = mono[s0:s1]
    if act.size < 2048:
        act = mono
    # Берём середину стационара
    mid_a = int(0.15 * act.size)
    mid_b = max(mid_a + 2048, int(0.85 * act.size))
    seg = act[mid_a : min(mid_b, act.size)]

    if f0_hz is None:
        est = refs.estimate_f0(seg, rate, fmin=45.0, fmax=400.0)
        f0_hz = _finite(est.get("f0_hz"))

    win = np.hanning(seg.size)
    power = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(seg.size, 1.0 / rate)
    tot_p = float(np.sum(power[freqs >= 30.0])) + 1e-18

    sub_db = None
    if f0_hz is not None and f0_hz > 50.0:
        f_sub = 0.5 * f0_hz
        m_f0 = (freqs >= 0.92 * f0_hz) & (freqs <= 1.08 * f0_hz)
        m_sub = (freqs >= 0.92 * f_sub) & (freqs <= 1.08 * f_sub)
        p_f0 = float(np.sum(power[m_f0])) if np.any(m_f0) else 0.0
        p_sub = float(np.sum(power[m_sub])) if np.any(m_sub) else 0.0
        sub_db = _finite(10.0 * math.log10((p_sub + 1e-18) / (p_f0 + 1e-18)))

    mucosal_mask = (freqs >= 120.0) & (freqs <= 350.0)
    mucosal_pct = 100.0 * float(np.sum(power[mucosal_mask])) / tot_p

    # Детектор синтетического импульса на ВЧ (> 3.5 кГц)
    seg_rms = float(np.sqrt(np.mean(seg * seg)))
    fade = min(256, seg.size // 10)
    tapered = seg.astype(np.float64, copy=True)
    if fade > 8:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade, dtype=np.float64) / fade))
        tapered[:fade] *= ramp
        tapered[-fade:] *= ramp[::-1]
    sos = _signal.butter(4, [3500.0 / (0.5 * rate), min(12000.0, 0.45 * rate) / (0.5 * rate)], btype="bandpass", output="sos")
    hf = _signal.sosfiltfilt(sos, tapered) if tapered.size > 32 else tapered
    trim = min(256, hf.size // 10)
    hf_core = hf[trim:-trim] if hf.size > 2 * trim + 16 else hf
    hf_rms = float(np.sqrt(np.mean(hf_core * hf_core)))
    hf_peak = float(np.max(np.abs(hf_core)))
    if hf_rms <= max(1e-9, 1e-5 * seg_rms):
        hf_click_crest = 0.0
    else:
        hf_click_crest = 20.0 * math.log10(hf_peak / (hf_rms + _EPS))

    return {
        "f0_est_hz": _finite(f0_hz),
        "subharmonic_to_f0_db": sub_db,
        "mucosal_thud_pct": _finite(mucosal_pct),
        "hf_click_crest_db": _finite(hf_click_crest),
    }


# ─────────────────────────────────────────────────────── Ось 3: Артикуляция и фразы


def phrase_articulation_metrics(x, fs: float) -> dict:
    """Метрики фразировки и артикуляции: онсеты, атака, динамический контраст."""
    mono = _mono(x)
    rate = float(fs)
    if mono.size < int(0.1 * rate) or rate <= 0.0:
        return {
            "n_onsets": 0,
            "first_attack_ms": None,
            "env_dynamic_contrast_db": None,
            "rms_dbfs": None,
            "peak_dbfs": None,
        }
    hop = max(int(round(0.01 * rate)), 1)
    n_frames = mono.size // hop
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_env = float(rms.max())
    if peak_env <= _EPS:
        return {
            "n_onsets": 0,
            "first_attack_ms": None,
            "env_dynamic_contrast_db": 0.0,
            "rms_dbfs": -240.0,
            "peak_dbfs": -240.0,
        }
    env_db = 20.0 * np.log10(rms + _EPS)
    active_db = env_db[rms >= peak_env * 10.0 ** (-40.0 / 20.0)]
    contrast_db = float(np.percentile(active_db, 95) - np.percentile(active_db, 10)) if active_db.size >= 4 else 0.0

    # Онсеты (рост >= 6 дБ/кадр с минимальным зазором 80 мс)
    onsets: list[float] = []
    if rms[0] > 0.05 * peak_env:
        onsets.append(0.0)
    for idx in range(1, n_frames):
        if float(env_db[idx] - env_db[idx - 1]) >= 6.0 and rms[idx] >= 0.05 * peak_env:
            t_s = idx * hop / rate
            if not onsets or t_s - onsets[-1] >= 0.08:
                onsets.append(t_s)

    s0, _ = _extract_active_bounds(mono, rate, -35.0)
    first_win = mono[s0 : min(mono.size, s0 + max(int(0.12 * rate), 256))]
    attack = ref_compare.attack_ms(first_win, rate)
    return {
        "n_onsets": len(onsets),
        "first_attack_ms": _finite(attack),
        "env_dynamic_contrast_db": _finite(contrast_db),
        "rms_dbfs": _finite(wav_io.dbfs_rms(mono)),
        "peak_dbfs": _finite(wav_io.dbfs_peak(mono)),
    }


def compare_phrase_with_ref(synth_phrase, fs_synth: float, ref_wav_path: str | Path) -> dict:
    """Сравнить фразовый рендер с живой эталонной фразой (``phrase_detache.wav``)."""
    path = Path(ref_wav_path)
    if not path.is_file():
        return {"status": "SKIPPED", "reason": f"нет эталонной фразы {path}"}
    ref_raw, ref_fs = wav_io.read_wav(path)
    ref_mono = _resample_if_needed(_mono(ref_raw), float(ref_fs), float(fs_synth))
    synth_mono = _mono(synth_phrase)
    if ref_mono.size < 512 or synth_mono.size < 512:
        return {"status": "ERROR", "reason": "слишком короткий сигнал для сравнения фраз"}

    bark = bark_spectral_distance_db(synth_mono, ref_mono, float(fs_synth))
    mr = mr_stft_distance(synth_mono, ref_mono, float(fs_synth))
    s_art = phrase_articulation_metrics(synth_mono, float(fs_synth))
    r_art = phrase_articulation_metrics(ref_mono, float(fs_synth))

    s_norm = wav_io.normalize_rms(synth_mono, -20.0)
    r_norm = wav_io.normalize_rms(ref_mono, -20.0)
    _, s_ltas = ref_compare.ltas_third_octave(s_norm, float(fs_synth))
    _, r_ltas = ref_compare.ltas_third_octave(r_norm, float(fs_synth))
    ltas_lsd = ref_compare.lsd_db(s_ltas, r_ltas)
    centroid_delta = ref_compare.spectral_centroid_hz(s_norm, float(fs_synth)) - ref_compare.spectral_centroid_hz(
        r_norm, float(fs_synth)
    )
    contrast_delta = (
        (s_art["env_dynamic_contrast_db"] - r_art["env_dynamic_contrast_db"])
        if s_art["env_dynamic_contrast_db"] is not None and r_art["env_dynamic_contrast_db"] is not None
        else None
    )

    return {
        "status": "OK",
        "ref_path": str(path),
        "ltas_lsd_db": _finite(ltas_lsd),
        "bark": bark,
        "mr_stft": mr,
        "centroid_delta_hz": _finite(centroid_delta),
        "contrast_delta_db": _finite(contrast_delta),
        "synth_articulation": s_art,
        "ref_articulation": r_art,
    }


# ─────────────────────────────────────────────────────── Ось 4: Живость и микродинамика


def liveliness_microdynamics(x, fs: float) -> dict:
    """Анти-роботизированный анализ живого дыхания, дрейфа смычка/рук и вибрато на стационаре."""
    mono = _mono(x)
    rate = float(fs)
    if mono.size < int(0.25 * rate) or rate <= 0.0:
        return {
            "sustain_mod_index": None,
            "dominant_mod_hz": None,
            "centroid_cv": None,
            "spectral_flux": None,
            "pitch_jitter_cents": None,
            "voiced_frames": 0,
        }

    s0, s1 = _extract_active_bounds(mono, rate, -30.0)
    act = mono[s0:s1]
    if act.size < int(0.25 * rate):
        act = mono
    # Выделяем стационар (20%..85% активной длительности), чтобы атака не маскировала статику сустейна
    a0 = int(0.20 * act.size)
    a1 = int(0.85 * act.size)
    sustain = act[a0:a1] if a1 - a0 >= int(0.25 * rate) else act

    # 1. Модуляционный спектр амплитудной огибающей (0.5..12 Гц, hop = 10 мс => fs_env = 100 Гц)
    hop_env = max(int(round(0.01 * rate)), 1)
    n_env = sustain.size // hop_env
    sustain_mod_index = 0.0
    dom_mod_hz = None
    if n_env >= 16:
        frames = sustain[: n_env * hop_env].reshape(n_env, hop_env)
        env = np.sqrt(np.mean(frames * frames, axis=1))
        active_env = env[env >= 0.35 * float(np.median(env))]
        if active_env.size < 16:
            active_env = env
        mean_env = float(np.mean(active_env))
        if mean_env > _EPS:
            fs_env = rate / hop_env
            if sustain.size > int(4.0 * rate):
                win_s = max(1, int(round(0.28 * fs_env)))
                base_env = _ndimage.uniform_filter1d(active_env, size=win_s, mode="nearest")
                norm_ac = (active_env - base_env) / (base_env + _EPS)
            else:
                norm_ac = (active_env - mean_env) / mean_env
            n_ac = norm_ac.size
            nfft_env = max(128, 1 << int(math.ceil(math.log2(n_ac * 4))))
            win_e = np.hanning(n_ac)
            spec_e = np.abs(np.fft.rfft(norm_ac * win_e, n=nfft_env))
            # Корректная односторонняя амплитуда для Parseval-нормировки
            win_sum = max(float(np.sum(win_e)), 1e-9)
            freqs_e = np.fft.rfftfreq(nfft_env, 1.0 / fs_env)
            band = (freqs_e >= 0.5) & (freqs_e <= 12.0)
            if np.any(band):
                mag_band = 2.0 * spec_e[band] / win_sum
                # RMS относительной амплитудной модуляции в 0.5..12 Гц (с коррекцией перекрытия окна)
                mod_rms_env = float(np.std(norm_ac))
                band_power = float(np.sum(spec_e[band] ** 2))
                tot_power = float(np.sum(spec_e[freqs_e >= 0.5] ** 2)) + 1e-18
                sustain_mod_index = mod_rms_env * math.sqrt(min(1.0, band_power / tot_power))
                dom_idx = int(np.argmax(mag_band))
                dom_mod_hz = float(freqs_e[band][dom_idx])

    # 2. Временная вариативность спектрального центроида (centroid_cv) и Spectral Flux
    win_len = max(512, int(round(0.03 * rate)))
    hop_c = max(win_len // 2, 1)
    centroids: list[float] = []
    norm_specs: list[np.ndarray] = []
    if sustain.size >= win_len:
        win_c = np.hanning(win_len)
        freqs_c = np.fft.rfftfreq(win_len, 1.0 / rate)
        frame_rms_list = [
            float(np.sqrt(np.mean(sustain[i : i + win_len] ** 2)))
            for i in range(0, sustain.size - win_len + 1, hop_c)
        ]
        med_rms = float(np.median(frame_rms_list)) if frame_rms_list else 0.0
        for i in range(0, sustain.size - win_len + 1, hop_c):
            seg = sustain[i : i + win_len]
            r = float(np.sqrt(np.mean(seg * seg)))
            if r < 0.25 * med_rms or r <= 1e-8:
                continue
            seg0 = seg - float(np.mean(seg))
            p = np.abs(np.fft.rfft(seg0 * win_c)) ** 2
            tot = float(np.sum(p))
            if tot > 0.0:
                centroids.append(float(np.sum(freqs_c * p) / tot))
                mag = np.sqrt(p)
                norm_specs.append(mag / (float(np.linalg.norm(mag)) + 1e-12))

    centroid_cv = (
        float(np.std(centroids) / (float(np.mean(centroids)) + 1e-9))
        if len(centroids) >= 4
        else 0.0
    )
    spectral_flux = 0.0
    if len(norm_specs) >= 2:
        fluxes = [float(np.linalg.norm(norm_specs[i] - norm_specs[i - 1])) for i in range(1, len(norm_specs))]
        spectral_flux = float(np.mean(fluxes))

    # 3. Органический джиттер/вибрато высоты на стационаре (фреймы по 65 мс, шаг 15 мс)
    pitch_win = max(1024, int(round(0.065 * rate)))
    pitch_hop = max(int(round(0.015 * rate)), 1)
    f0_track: list[float] = []
    if sustain.size >= pitch_win:
        for i in range(0, sustain.size - pitch_win + 1, pitch_hop):
            seg = sustain[i : i + pitch_win]
            if float(np.sqrt(np.mean(seg * seg))) < 1e-6:
                continue
            f_est = _frame_f0_autocorr(seg, rate, fmin=35.0, fmax=900.0)
            if f_est is not None:
                f0_track.append(f_est)

    pitch_jitter_cents = 0.0
    if len(f0_track) >= 4:
        arr_f = np.asarray(f0_track, dtype=np.float64)
        if sustain.size > int(4.0 * rate):
            ref_f = _ndimage.median_filter(arr_f, size=min(len(arr_f), 15), mode="nearest")
            cents = 1200.0 * np.log2(arr_f / np.maximum(ref_f, 1e-6))
            valid_c = cents[np.abs(cents) <= 45.0]
        else:
            med_f = float(np.median(arr_f))
            if med_f > 0.0:
                cents = 1200.0 * np.log2(arr_f / med_f)
                # Отсекаем случайные октавные выбросы > 120 центов
                valid_c = cents[np.abs(cents) <= 120.0]
            else:
                valid_c = np.empty(0, dtype=np.float64)
        if valid_c.size >= 4:
            pitch_jitter_cents = float(np.std(valid_c))

    return {
        "sustain_mod_index": _finite(sustain_mod_index),
        "dominant_mod_hz": _finite(dom_mod_hz),
        "centroid_cv": _finite(centroid_cv),
        "spectral_flux": _finite(spectral_flux),
        "pitch_jitter_cents": _finite(pitch_jitter_cents),
        "voiced_frames": len(f0_track),
    }


def _frame_f0_autocorr(frame: np.ndarray, fs: float, fmin: float = 35.0, fmax: float = 900.0) -> float | None:
    sig = frame - float(np.mean(frame))
    if not np.any(sig):
        return None
    w = sig * np.hanning(sig.size)
    n = w.size
    nfft = 1 << max(1, int(math.ceil(math.log2(2 * n))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2, nfft)[:n]
    if ac[0] <= 0.0:
        return None
    norm = ac / ac[0]
    lag_min = max(2, int(math.floor(fs / fmax)))
    lag_max = min(n - 2, int(math.ceil(fs / fmin)))
    if lag_max <= lag_min:
        return None
    seg = norm[lag_min : lag_max + 1]
    peak_i = int(np.argmax(seg))
    peak_lag = lag_min + peak_i
    peak_val = float(seg[peak_i])
    if peak_val < 0.35:
        return None
    thresh = 0.85 * peak_val
    chosen = peak_lag
    for cand in range(lag_min + 1, peak_lag + 1):
        val = float(norm[cand])
        if val >= thresh and val >= float(norm[cand - 1]) and (cand + 1 >= norm.size or val >= float(norm[cand + 1])):
            chosen = cand
            break
    lag = float(chosen)
    if 0 < chosen < n - 1:
        l_v, c_v, r_v = float(norm[chosen - 1]), float(norm[chosen]), float(norm[chosen + 1])
        denom = l_v - 2.0 * c_v + r_v
        if abs(denom) > 1e-12:
            lag = chosen + 0.5 * (l_v - r_v) / denom
    return fs / lag if lag > 0.0 else None


# ─────────────────────────────────────────────────────── Ось 5: 3D-пространство


def spatial_realism_metrics(samples, fs: float) -> dict:
    """Анализ 3D-пространственности: IACC, ITD, полосной Side/Mid по 3 зонам, ранние отражения."""
    arr = np.asarray(samples, dtype=np.float64)
    rate = float(fs)
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] < 2):
        return {
            "is_stereo": False,
            "channels": 1,
            "iacc": 1.0,
            "itd_us": 0.0,
            "side_to_mid_db": None,
            "band_side_to_mid_db": {"60_250": None, "250_2000": None, "2000_10000": None},
            "active_stereo_bands": 0,
            "early_reflection_ratio": 0.0,
        }

    left = np.nan_to_num(arr[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
    right = np.nan_to_num(arr[:, 1], nan=0.0, posinf=0.0, neginf=0.0)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    s0, s1 = _extract_active_bounds(mid, rate, -40.0)
    l_act = left[s0:s1]
    r_act = right[s0:s1]
    m_act = mid[s0:s1]
    s_act = side[s0:s1]

    rms_m = float(np.sqrt(np.mean(m_act * m_act)))
    rms_s = float(np.sqrt(np.mean(s_act * s_act)))
    if rms_m <= _EPS:
        return {
            "is_stereo": True,
            "channels": int(arr.shape[1]),
            "iacc": 1.0,
            "itd_us": 0.0,
            "side_to_mid_db": None,
            "band_side_to_mid_db": {"60_250": None, "250_2000": None, "2000_10000": None},
            "active_stereo_bands": 0,
            "early_reflection_ratio": 0.0,
        }

    side_to_mid_db = -120.0 if rms_s <= 1e-10 * rms_m else 20.0 * math.log10(rms_s / rms_m)

    # IACC в окне лагов +/- 1.5 мс
    max_lag = max(1, int(round(0.0015 * rate)))
    l0 = l_act - float(np.mean(l_act))
    r0 = r_act - float(np.mean(r_act))
    norm_denom = math.sqrt(float(np.sum(l0 * l0)) * float(np.sum(r0 * r0)))
    iacc = 1.0
    itd_us = 0.0
    if norm_denom > 1e-15 and l0.size > 2 * max_lag:
        nfft = 1 << int(math.ceil(math.log2(l0.size + r0.size)))
        xcorr = np.fft.irfft(np.fft.rfft(l0, nfft) * np.conj(np.fft.rfft(r0, nfft)), nfft)
        # лаги от -max_lag до +max_lag
        lags = np.arange(-max_lag, max_lag + 1)
        vals = np.array([xcorr[lag % nfft] / norm_denom for lag in lags], dtype=np.float64)
        best = int(np.argmax(np.abs(vals)))
        iacc = float(min(1.0, abs(vals[best])))
        itd_us = float(lags[best] / rate * 1e6)

    # Полосной Side/Mid по 3 акустическим зонам (ловит узкий M/S фильтр на 340 Гц)
    win = np.hanning(m_act.size)
    p_m = np.abs(np.fft.rfft(m_act * win)) ** 2
    p_s = np.abs(np.fft.rfft(s_act * win)) ** 2
    freqs = np.fft.rfftfreq(m_act.size, 1.0 / rate)

    zones = (("60_250", 60.0, 250.0), ("250_2000", 250.0, 2000.0), ("2000_10000", 2000.0, 10000.0))
    band_sm: dict[str, float | None] = {}
    active_bands = 0
    for key, lo, hi in zones:
        mask = (freqs >= lo) & (freqs < min(hi, 0.45 * rate))
        if not np.any(mask):
            band_sm[key] = None
            continue
        em = float(np.sum(p_m[mask]))
        es = float(np.sum(p_s[mask]))
        if em <= 1e-18:
            band_sm[key] = None
            continue
        db = -120.0 if es <= 1e-18 else 10.0 * math.log10(es / em)
        band_sm[key] = _finite(db)
        if db >= -28.0:
            active_bands += 1

    # Ранние отражения сцены (12..85 мс): автокорреляция ВЧ-энергии перепадов огибающей
    # + кросс-канальная спектральная диверсификация
    early_ratio = 0.0
    if m_act.size > int(0.12 * rate) and rate >= 16000.0:
        sos_hf = _signal.butter(4, 1500.0 / (0.5 * rate), btype="highpass", output="sos")
        hf_m = _signal.sosfiltfilt(sos_hf, m_act)
        hop_e = max(int(round(0.002 * rate)), 1)  # 2 мс
        nf = hf_m.size // hop_e
        if nf > 50:
            e_hf = np.sqrt(np.mean(hf_m[: nf * hop_e].reshape(nf, hop_e) ** 2, axis=1))
            de = np.maximum(0.0, np.diff(e_hf, prepend=e_hf[0]))
            de0 = float(np.dot(de, de))
            if de0 > 1e-18:
                nfft_e = 1 << int(math.ceil(math.log2(2 * de.size)))
                ac_e = np.fft.irfft(np.abs(np.fft.rfft(de, nfft_e)) ** 2, nfft_e)[: de.size] / de0
                l1 = max(1, int(round(0.012 * rate / hop_e)))
                l2 = min(de.size - 1, int(round(0.085 * rate / hop_e)))
                if l2 > l1:
                    early_ac = float(np.max(ac_e[l1 : l2 + 1]))
                else:
                    early_ac = 0.0
                # Комбинируем с широкополосной межзоновой декорреляцией (1 - IACC) для 3D-излучения
                decorr = max(0.0, 1.0 - iacc)
                early_ratio = min(1.0, 0.5 * early_ac + 0.5 * decorr * (active_bands / 3.0))

    return {
        "is_stereo": True,
        "channels": int(arr.shape[1]),
        "iacc": _finite(iacc),
        "itd_us": _finite(itd_us),
        "side_to_mid_db": _finite(side_to_mid_db),
        "band_side_to_mid_db": band_sm,
        "active_stereo_bands": int(active_bands),
        "early_reflection_ratio": _finite(early_ratio),
    }


# ─────────────────────────────────────────────────────── Voicebook & Нейро-судья


def voicebook_reference_comparison(
    synth_mono,
    fs: float,
    *,
    voicebook_dir: str | Path | None = None,
    max_clips: int = 5,
) -> dict:
    """Сравнение вокального синтеза с корпусом живого голоса из стека (``voicebook``)."""
    candidate = (
        Path(voicebook_dir)
        if voicebook_dir is not None
        else Path(os.environ.get("ORCH_VOICE_REFS_DIR", str(DEFAULT_VOICEBOOK_REFS)))
    )
    if not candidate.is_dir():
        return {"status": "SKIPPED", "reason": f"каталог {candidate} не найден", "n_clips": 0}
    clips = sorted(candidate.glob("*.wav"))[: max(1, int(max_clips))]
    if not clips:
        return {"status": "SKIPPED", "reason": f"в {candidate} нет WAV", "n_clips": 0}

    s_norm = wav_io.normalize_rms(_mono(synth_mono), -20.0)
    bark_lsds: list[float] = []
    ltas_lsds: list[float] = []
    mod_indices: list[float] = []
    cpp_refs: list[float] = []
    _, s_ltas = ref_compare.ltas_third_octave(s_norm, float(fs))

    for clip in clips:
        try:
            raw, r_fs = wav_io.read_wav(clip)
            r_mono = _resample_if_needed(_mono(raw), float(r_fs), float(fs))
            r_norm = wav_io.normalize_rms(r_mono, -20.0)
            b = bark_spectral_distance_db(s_norm, r_norm, float(fs), max_band=19)
            if b.get("bark_lsd_db") is not None:
                bark_lsds.append(float(b["bark_lsd_db"]))
            _, r_ltas = ref_compare.ltas_third_octave(r_norm, float(fs))
            ltas_lsds.append(ref_compare.lsd_db(s_ltas, r_ltas))
            lv = liveliness_microdynamics(r_norm, float(fs))
            if lv.get("sustain_mod_index") is not None:
                mod_indices.append(float(lv["sustain_mod_index"]))
            cpp = cepstral_peak_prominence_db(r_norm, float(fs))
            if cpp is not None:
                cpp_refs.append(float(cpp))
        except Exception:
            continue

    if not bark_lsds:
        return {"status": "ERROR", "reason": "не удалось сравнить клипы voicebook", "n_clips": 0}

    return {
        "status": "OK",
        "dir": str(candidate),
        "n_clips": len(bark_lsds),
        "mean_bark_lsd_db": _finite(float(np.mean(bark_lsds))),
        "mean_ltas_lsd_db": _finite(float(np.mean(ltas_lsds))),
        "ref_mean_mod_index": _finite(float(np.mean(mod_indices))) if mod_indices else None,
        "ref_mean_cpp_db": _finite(float(np.mean(cpp_refs))) if cpp_refs else None,
    }


def whisper_vocal_plausibility(samples, fs: float, model_size: str = "tiny") -> dict:
    """Офлайн-проверка человеческой речевой/вокальной правдоподобности через ``faster-whisper``."""
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        return {"status": "SKIPPED", "reason": f"faster_whisper недоступен: {exc}"}

    mono = _mono(samples)
    if mono.size < 1600:
        return {"status": "SKIPPED", "reason": "слишком короткий сигнал для Whisper"}
    audio_16k = _resample_if_needed(mono, float(fs), 16000.0).astype(np.float32)
    peak = float(np.max(np.abs(audio_16k)))
    if peak > 1e-6:
        audio_16k = audio_16k * (0.5 / peak)

    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8", local_files_only=True)
        segments, info = model.transcribe(audio_16k, beam_size=1, vad_filter=False)
        segs = list(segments)
        no_speech = [float(s.no_speech_prob) for s in segs]
        avg_lp = [float(s.avg_logprob) for s in segs]
        text = " ".join(s.text.strip() for s in segs if s.text).strip()
        mean_no_speech = float(np.mean(no_speech)) if no_speech else None
        mean_logprob = float(np.mean(avg_lp)) if avg_lp else None
        return {
            "status": "OK",
            "model": f"faster-whisper-{model_size}",
            "language": getattr(info, "language", None),
            "language_prob": _finite(getattr(info, "language_probability", None)),
            "no_speech_prob": _finite(mean_no_speech),
            "speech_plausibility": _finite(1.0 - mean_no_speech) if mean_no_speech is not None else 0.0,
            "avg_logprob": _finite(mean_logprob),
            "n_segments": len(segs),
            "transcript": text,
        }
    except Exception as exc:
        return {"status": "SKIPPED", "reason": f"офлайн-модель {model_size} не загружена: {exc}"}


# ─────────────────────────────────────────────────────── Баллы и проверки


def _axis_score(checks: list[dict], section_prefix: str) -> float | None:
    """Считать балл 0..100 по проверкам секции: PASS=100, WARN=55, FAIL=10, SKIPPED игнорируется."""
    pts: list[float] = []
    for c in checks:
        cid = str(c.get("id", ""))
        if not cid.startswith(section_prefix):
            continue
        st = c.get("status")
        if st == "PASS":
            pts.append(100.0)
        elif st == "WARN":
            pts.append(55.0)
        elif st == "FAIL":
            pts.append(10.0)
    return _finite(float(np.mean(pts))) if pts else None


def compute_realism_score(checks: list[dict]) -> dict:
    """Итоговая многоосевая оценка реалистичности (0..100) и грейд A/B/C/D."""
    weights = {
        "timbre": ("realism.timbre.", 0.30),
        "texture": ("realism.texture.", 0.15),
        "articulation": ("realism.articulation.", 0.15),
        "liveliness": ("realism.liveliness.", 0.20),
        "spatial": ("realism.spatial.", 0.20),
    }
    axis_scores: dict[str, float | None] = {}
    weighted_sum = 0.0
    total_w = 0.0
    for name, (prefix, w) in weights.items():
        sc = _axis_score(checks, prefix)
        axis_scores[name] = sc
        if sc is not None:
            weighted_sum += sc * w
            total_w += w
    overall = _finite(weighted_sum / total_w) if total_w > 0.0 else None
    if overall is None:
        grade = "?"
    elif overall >= 85.0:
        grade = "A"
    elif overall >= 70.0:
        grade = "B"
    elif overall >= 55.0:
        grade = "C"
    else:
        grade = "D"
    return {"overall": overall, "grade": grade, "axes": axis_scores}


def _corridor(val: float | None, lo: float, hi: float) -> str:
    v = _finite(val)
    if v is None:
        return "WARN"
    if lo <= v <= hi:
        return "PASS"
    span = max(hi - lo, 1e-6)
    return "WARN" if (lo - 0.5 * span <= v <= hi + 0.5 * span) else "FAIL"


def _upper(val: float | None, p_lim: float, w_lim: float) -> str:
    v = _finite(val)
    if v is None:
        return "WARN"
    return "PASS" if v <= p_lim else "WARN" if v <= w_lim else "FAIL"


def _lower(val: float | None, p_lim: float, w_lim: float) -> str:
    v = _finite(val)
    if v is None:
        return "WARN"
    return "PASS" if v >= p_lim else "WARN" if v >= w_lim else "FAIL"


def _build_wav_realism_checks(
    measurements: dict,
    profile: targets.RealismTargets,
    *,
    is_phrase: bool = False,
    source: str = "wav",
) -> list[dict]:
    """Собрать контрактные проверки 5 осей реалистичности по измерениям WAV."""
    checks: list[dict] = []

    # ── Ось 1: Тимбр и психоакустика
    cpp = _finite(measurements.get("cpp_db"))
    checks.append(
        _check(
            "realism.timbre.cpp_db",
            "timbre",
            "cpp_db",
            cpp,
            f">= {profile.cpp_min_db:.1f} dB",
            _lower(cpp, profile.cpp_min_db, 0.5 * profile.cpp_min_db),
            f"кепстральный пик CPP = {_fmt(cpp, 1)} дБ (чёткость тона/формант; цель >= {profile.cpp_min_db:.1f} дБ)",
            source=source,
        )
    )
    if profile.squillo_ratio_db is not None:
        sq = _finite(measurements.get("squillo_db"))
        lo, hi = profile.squillo_ratio_db
        checks.append(
            _check(
                "realism.timbre.squillo_db",
                "timbre",
                "squillo_db",
                sq,
                f"{lo:.0f}..{hi:.0f} dB",
                _corridor(sq, lo, hi),
                f"певческое кольцо squillo (2.4..3.4 кГц / 1..2 кГц) = {_fmt(sq, 1)} дБ; коридор {lo:.0f}..{hi:.0f} дБ",
                source=source,
            )
        )
    bark_cmp = measurements.get("ref_bark")
    if isinstance(bark_cmp, dict) and bark_cmp.get("bark_lsd_db") is not None:
        blsd = _finite(bark_cmp.get("bark_lsd_db"))
        checks.append(
            _check(
                "realism.timbre.bark_lsd_db",
                "timbre",
                "bark_lsd_db",
                blsd,
                f"<= {profile.bark_lsd_pass_db:.1f} dB (WARN <= {profile.bark_lsd_warn_db:.1f})",
                _upper(blsd, profile.bark_lsd_pass_db, profile.bark_lsd_warn_db),
                f"24-полосный психоакустический Bark LSD = {_fmt(blsd, 2)} дБ (худшая полоса {_fmt(bark_cmp.get('worst_bark_hz'), 0)} Гц: {_fmt(bark_cmp.get('worst_bark_delta_db'), 1)} дБ)",
                source="refs",
            )
        )
    mr = measurements.get("ref_mr_stft")
    if isinstance(mr, dict) and mr.get("mr_stft_db") is not None:
        mval = _finite(mr.get("mr_stft_db"))
        checks.append(
            _check(
                "realism.timbre.mr_stft_db",
                "timbre",
                "mr_stft_db",
                mval,
                f"<= {profile.mr_stft_pass_db:.1f} dB (WARN <= {profile.mr_stft_warn_db:.1f})",
                _upper(mval, profile.mr_stft_pass_db, profile.mr_stft_warn_db),
                f"Multi-Resolution STFT ({mr.get('backend')}) = {_fmt(mval, 2)} дБ (conv={_fmt(mr.get('spectral_convergence'), 3)})",
                source="refs",
            )
        )

    # ── Ось 2: Микро-текстура возбуждения
    tex = measurements.get("texture") or {}
    hnh = _finite(tex.get("hf_noise_to_harmonic_db"))
    n_lo, n_hi = profile.hf_noise_to_harmonic_db
    checks.append(
        _check(
            "realism.texture.hf_noise_to_harmonic",
            "texture",
            "hf_noise_to_harmonic_db",
            hnh,
            f"{n_lo:.0f}..{n_hi:.0f} dB",
            _corridor(hnh, n_lo, n_hi),
            f"шум канифоли/дыхания к гармоникам (2.5..12 кГц) = {_fmt(hnh, 1)} дБ; < {n_lo:.0f} дБ — стерильный детерминизм",
            source=source,
        )
    )
    if profile.kargyraa_click_crest_max_db is not None:
        karg = measurements.get("kargyraa") or {}
        kc = _finite(karg.get("hf_click_crest_db"))
        if kc is not None:
            checks.append(
                _check(
                    "realism.texture.kargyraa_click_crest",
                    "texture",
                    "hf_click_crest_db",
                    kc,
                    f"<= {profile.kargyraa_click_crest_max_db:.1f} dB",
                    _upper(kc, profile.kargyraa_click_crest_max_db, profile.kargyraa_click_crest_max_db + 4.0),
                    f"импульсный crest ВЧ при смыкании складок = {_fmt(kc, 1)} дБ (> {profile.kargyraa_click_crest_max_db:.0f} дБ — признак синтетического клика)",
                    source=source,
                )
            )
    if isinstance(bark_cmp, dict) and bark_cmp.get("hf_air_delta_db") is not None:
        air_d = _finite(bark_cmp.get("hf_air_delta_db"))
        checks.append(
            _check(
                "realism.texture.hf_air_delta_db",
                "texture",
                "hf_air_delta_db",
                air_d,
                f"|Δ| <= {profile.hf_air_delta_max_db:.0f} dB",
                _upper(abs(air_d) if air_d is not None else None, profile.hf_air_delta_max_db * 0.6, profile.hf_air_delta_max_db),
                f"баланс ВЧ воздуха (>5.3 кГц) vs референс = {_fmt(air_d, 1)} дБ",
                source="refs",
            )
        )

    # ── Ось 3: Артикуляция и фразировка
    art = measurements.get("articulation") or {}
    att = _finite(art.get("first_attack_ms"))
    checks.append(
        _check(
            "realism.articulation.attack_ms",
            "articulation",
            "attack_ms",
            att,
            f"<= {profile.attack_target_ms:.0f} ms (WARN <= {profile.attack_warn_ms:.0f})",
            _upper(att, profile.attack_target_ms, profile.attack_warn_ms),
            f"атака 10->90 % = {_fmt(att, 0)} мс (цель живого взятия ноты <= {profile.attack_target_ms:.0f} мс)",
            source=source,
        )
    )
    contrast = _finite(art.get("env_dynamic_contrast_db"))
    if is_phrase or (art.get("n_onsets") or 0) >= 2:
        checks.append(
            _check(
                "realism.articulation.phrase_contrast_db",
                "articulation",
                "env_dynamic_contrast_db",
                contrast,
                f">= {profile.phrase_env_mod_db_min:.1f} dB",
                _lower(contrast, profile.phrase_env_mod_db_min, 0.5 * profile.phrase_env_mod_db_min),
                f"динамический контраст фразы (p95-p10) = {_fmt(contrast, 1)} дБ (онсетов: {art.get('n_onsets')})",
                source=source,
            )
        )

    # ── Ось 4: Живость и микродинамика
    live = measurements.get("liveliness") or {}
    mod_i = _finite(live.get("sustain_mod_index"))
    m_lo, m_hi = profile.sustain_mod_index_range
    checks.append(
        _check(
            "realism.liveliness.sustain_mod",
            "liveliness",
            "sustain_mod_index",
            mod_i,
            f"{m_lo:.3f}..{m_hi:.2f}",
            _corridor(mod_i, m_lo, m_hi),
            f"физиологическая модуляция сустейна (0.5..12 Гц) = {_fmt(mod_i, 4)} (пик {_fmt(live.get('dominant_mod_hz'), 2)} Гц); < {m_lo:.3f} — роботизированная ровная линия",
            source=source,
        )
    )
    ccv = _finite(live.get("centroid_cv"))
    checks.append(
        _check(
            "realism.liveliness.centroid_cv",
            "liveliness",
            "centroid_cv",
            ccv,
            f">= {profile.centroid_cv_min:.3f}",
            _lower(ccv, profile.centroid_cv_min, 0.5 * profile.centroid_cv_min),
            f"вариативность тембра во времени (centroid CV) = {_fmt(ccv, 4)} (тембровое «дыхание» > {profile.centroid_cv_min:.3f})",
            source=source,
        )
    )
    pjit = _finite(live.get("pitch_jitter_cents"))
    p_lo, p_hi = profile.pitch_jitter_cents_range
    checks.append(
        _check(
            "realism.liveliness.pitch_jitter_cents",
            "liveliness",
            "pitch_jitter_cents",
            pjit,
            f"{p_lo:.1f}..{p_hi:.1f} cents",
            _corridor(pjit, p_lo, p_hi),
            f"микро-движение высоты / вибрато = {_fmt(pjit, 2)} центов; < {p_lo:.1f} — мёртвый кварц",
            source=source,
        )
    )

    # ── Ось 5: 3D-пространственность
    sp = measurements.get("spatial") or {}
    is_st = bool(sp.get("is_stereo"))
    abands = int(sp.get("active_stereo_bands") or 0)
    iacc = _finite(sp.get("iacc"))
    if not is_st:
        checks.append(
            _check(
                "realism.spatial.stereo_bands",
                "spatial",
                "active_stereo_bands",
                0.0,
                f">= {profile.active_stereo_bands_min} (из 3 стерео-зон)",
                "FAIL",
                "файл монофонический (1 канал): 3D-излучение корпуса/головы и сцены отсутствует",
                source=source,
            )
        )
    else:
        checks.append(
            _check(
                "realism.spatial.stereo_bands",
                "spatial",
                "active_stereo_bands",
                float(abands),
                f">= {profile.active_stereo_bands_min} (из 3: 60..250, 250..2k, 2k..10k)",
                "PASS" if abands >= profile.active_stereo_bands_min else "WARN" if abands == 1 else "FAIL",
                f"активных стерео-зон = {abands}/3 (Side/Mid: Low={_fmt((sp.get('band_side_to_mid_db') or {}).get('60_250'), 1)}, Mid={_fmt((sp.get('band_side_to_mid_db') or {}).get('250_2000'), 1)}, High={_fmt((sp.get('band_side_to_mid_db') or {}).get('2000_10000'), 1)} дБ)",
                source=source,
            )
        )
        i_lo, i_hi = profile.iacc_range
        checks.append(
            _check(
                "realism.spatial.iacc",
                "spatial",
                "iacc",
                iacc,
                f"{i_lo:.2f}..{i_hi:.2f}",
                _corridor(iacc, i_lo, i_hi),
                f"IACC (межканальная корреляция) = {_fmt(iacc, 3)} (ITD={_fmt(sp.get('itd_us'), 0)} мкс); > {i_hi:.2f} — плоское почти-моно",
                source=source,
            )
        )
        er = _finite(sp.get("early_reflection_ratio"))
        checks.append(
            _check(
                "realism.spatial.early_reflections",
                "spatial",
                "early_reflection_ratio",
                er,
                f">= {profile.early_reflection_ratio_min:.3f}",
                _lower(er, profile.early_reflection_ratio_min, 0.5 * profile.early_reflection_ratio_min),
                f"плотность ранних отражений и объёма деки/сцены = {_fmt(er, 3)}",
                source=source,
            )
        )

    return checks


# ─────────────────────────────────────────────────────── Валидация WAV и инструментов


def validate_wav_realism(
    wav_path: str | Path,
    *,
    family: str | None = None,
    refs_dir: str | Path | None = None,
    ref_wav: str | Path | None = None,
    is_phrase: bool | None = None,
    run_neural: bool = False,
    out_dir: str | Path | None = None,
    write_reports: bool = True,
    label: str | None = None,
) -> dict:
    """Полная 5-осевая валидация реалистичности готового WAV-рендера."""
    started = _dt.datetime.now(_dt.timezone.utc)
    path = Path(wav_path)
    profile = targets.realism_targets_for(family)
    if is_phrase is None:
        is_phrase = "phrase" in path.stem.lower() or "legato" in path.stem.lower() or "sequence" in path.stem.lower()

    report: dict = {
        "schema": REALISM_SCHEMA,
        "generated_at": started.isoformat(timespec="seconds"),
        "target_type": "wav",
        "label": label or path.stem,
        "family": profile.family,
        "path": str(path),
        "measurements": {},
        "checks": [],
        "realism_score": {"overall": None, "grade": "?", "axes": {}},
        "root_causes": [],
        "verdict": {},
        "artifacts": {"report_json": None, "report_md": None},
    }
    if not path.is_file():
        report["error"] = f"файл не найден: {path}"
        report["verdict"] = verdict_of([])
        return _json_safe(report)

    samples, fs = wav_io.read_wav(path)
    fs = float(fs)
    mono = _mono(samples)

    ref_bark = None
    ref_mr = None
    chosen_ref = Path(ref_wav) if ref_wav is not None else None
    if chosen_ref is None and refs_dir is not None and Path(refs_dir).is_dir():
        cands = list(Path(refs_dir).glob("phrase*.wav")) if is_phrase else list(Path(refs_dir).glob("open_*.wav"))
        if cands:
            chosen_ref = cands[0]
    if chosen_ref is not None and chosen_ref.is_file():
        r_raw, r_fs = wav_io.read_wav(chosen_ref)
        r_mono = _resample_if_needed(_mono(r_raw), float(r_fs), fs)
        ref_bark = bark_spectral_distance_db(mono, r_mono, fs)
        ref_mr = mr_stft_distance(mono, r_mono, fs, use_torch=True if run_neural else None)

    karg = kargyraa_subharmonic_metrics(mono, fs) if profile.family == "voice" else None
    voicebook_cmp = voicebook_reference_comparison(mono, fs) if (profile.family == "voice" and run_neural) else None
    whisper_cmp = whisper_vocal_plausibility(mono, fs) if (profile.family == "voice" and run_neural) else None

    measurements = {
        "fs": _finite(fs),
        "duration_s": _finite(mono.size / fs if fs > 0 else 0.0),
        "channels": 1 if np.asarray(samples).ndim == 1 else int(np.asarray(samples).shape[1]),
        "cpp_db": cepstral_peak_prominence_db(mono, fs),
        "squillo_db": squillo_ring_db(mono, fs) if profile.family == "voice" else None,
        "texture": rosin_and_breath_texture(mono, fs),
        "kargyraa": karg,
        "articulation": phrase_articulation_metrics(mono, fs),
        "liveliness": liveliness_microdynamics(mono, fs),
        "spatial": spatial_realism_metrics(samples, fs),
        "ref_path": str(chosen_ref) if chosen_ref else None,
        "ref_bark": ref_bark,
        "ref_mr_stft": ref_mr,
        "voicebook": voicebook_cmp,
        "whisper": whisper_cmp,
    }

    checks = _build_wav_realism_checks(measurements, profile, is_phrase=is_phrase, source="wav")
    if isinstance(voicebook_cmp, dict) and voicebook_cmp.get("status") == "OK":
        vb_bark = _finite(voicebook_cmp.get("mean_bark_lsd_db"))
        checks.append(
            _check(
                "realism.timbre.voicebook_bark_lsd",
                "timbre",
                "voicebook_bark_lsd_db",
                vb_bark,
                f"<= {profile.bark_lsd_pass_db + 2.0:.1f} dB (WARN <= {profile.bark_lsd_warn_db + 3.0:.1f})",
                _upper(vb_bark, profile.bark_lsd_pass_db + 2.0, profile.bark_lsd_warn_db + 3.0),
                f"Bark LSD против {voicebook_cmp.get('n_clips')} записей живого голоса voicebook = {_fmt(vb_bark, 2)} дБ",
                source="refs",
            )
        )
    elif isinstance(voicebook_cmp, dict) and voicebook_cmp.get("status") == "SKIPPED":
        checks.append(
            _check(
                "realism.timbre.voicebook_bark_lsd",
                "timbre",
                "voicebook_bark_lsd_db",
                None,
                "записи voicebook доступны",
                "SKIPPED",
                str(voicebook_cmp.get("reason")),
                source="refs",
            )
        )

    score = compute_realism_score(checks)
    causes = _diagnose_root_causes(measurements, checks, profile)

    report["measurements"] = measurements
    report["checks"] = checks
    report["realism_score"] = score
    report["root_causes"] = causes
    report["verdict"] = verdict_of(checks)
    report = _json_safe(report)

    if write_reports:
        _write_report_files(report, out_dir=out_dir, stem=f"{report['label']}_realism_report")
    return report


def validate_instrument_realism(
    toml_path: str | Path,
    *,
    run_rust: bool = False,
    refs_dir: str | Path | None = None,
    phrase_wav: str | Path | None = None,
    stereo_wav: str | Path | None = None,
    out_dir: str | Path | None = None,
    quick: bool = False,
    fs: float = 48000.0,
    write_reports: bool = True,
) -> dict:
    """Сквозная валидация смычкового паспорта ``.orch.toml`` + фразового/стерео-рендера."""
    started = _dt.datetime.now(_dt.timezone.utc)
    # Ленивый импорт audit (HARNESS-CONTRACT.md §7: orch не импортируется на уровне модуля)
    from . import audit as audit_mod

    audit_rep = audit_mod.run_audit(
        toml_path,
        run_rust=run_rust,
        refs_dir=refs_dir,
        out_dir=out_dir,
        fs=fs,
        quick=quick,
        write_reports=False,
    )
    inst_info = audit_rep.get("instrument") or {}
    profile = targets.realism_targets_for(inst_info.get("profile") or inst_info.get("name"))
    inst_id = str(inst_info.get("id") or Path(toml_path).stem)

    # Ленивый прогон ветвей излучения (lo/hi) на скомпилированном корпусе
    from orch import body as orch_body
    from orch import passport as orch_passport
    from orch import plate as orch_plate
    from orch import schema as orch_schema
    from orch import waveguide as orch_wg

    toml = audit_mod._resolve_toml(toml_path)
    inst = orch_schema.load(toml)
    body_spec = orch_passport.body_spec(inst, 60, 10, 64)
    body_area = float(orch_plate.polygon_area(body_spec.top.outline))
    modes = orch_body.BodyCompiler(body_spec).compile(couple_air=True, couple_post=True)
    lo_b, hi_b, _tot_b, cutoff_b = audit_mod._radiation_branches(modes, float(fs), body_area)
    lo_rms = float(np.sqrt(np.mean(lo_b * lo_b)))
    hi_rms = float(np.sqrt(np.mean(hi_b * hi_b)))
    rad_hi_lo_ratio = float(hi_rms / max(lo_rms, 1e-12))

    # Рендер опорной открытой ноты (первой струны) для перцептивных и живых метрик
    spec0 = inst.strings[0]
    dur = 0.45 if quick else 1.5
    note_synth = audit_mod._render_open_note(inst, modes, float(fs), spec0, dur, body_area).get("synth")
    note_mono = _mono(note_synth)

    resolved_refs = refs.resolve_dir(refs_dir, profile.family)
    r_dir = resolved_refs.get("path")
    ref_bark = None
    ref_mr = None
    phrase_cmp = None
    if r_dir is not None and Path(r_dir).is_dir():
        open_refs = sorted(Path(r_dir).glob("open_*.wav"))
        if open_refs:
            matched_ref = next((p for p in open_refs if f"open_{spec0.name}_" in p.name), open_refs[0])
            r_raw, r_fs = wav_io.read_wav(matched_ref)
            r_mono = _resample_if_needed(_mono(r_raw), float(r_fs), float(fs))
            ref_bark = bark_spectral_distance_db(note_mono, r_mono, float(fs))
            ref_mr = mr_stft_distance(note_mono, r_mono, float(fs))
        phrase_ref = Path(r_dir) / "phrase_detache.wav"
        if phrase_wav is not None and Path(phrase_wav).is_file() and phrase_ref.is_file():
            p_raw, p_fs = wav_io.read_wav(phrase_wav)
            p_mono = _resample_if_needed(_mono(p_raw), float(p_fs), float(fs))
            phrase_cmp = compare_phrase_with_ref(p_mono, float(fs), phrase_ref)

    # Определяем пространственность по stereo_wav/phrase_wav или фиксируем моно-ядро
    spatial_source = "model_mono_core"
    if stereo_wav is not None and Path(stereo_wav).is_file():
        st_samples, st_fs = wav_io.read_wav(stereo_wav)
        spatial_m = spatial_realism_metrics(st_samples, float(st_fs))
        spatial_source = "wav"
        phrase_art_wav = phrase_articulation_metrics(_mono(st_samples), float(st_fs))
        live_m = liveliness_microdynamics(_mono(st_samples), float(st_fs))
        tex_m = rosin_and_breath_texture(_mono(st_samples), float(st_fs))
    elif phrase_wav is not None and Path(phrase_wav).is_file():
        ph_samples, ph_fs = wav_io.read_wav(phrase_wav)
        spatial_m = spatial_realism_metrics(ph_samples, float(ph_fs))
        spatial_source = "wav"
        phrase_art_wav = phrase_articulation_metrics(_mono(ph_samples), float(ph_fs))
        live_m = liveliness_microdynamics(_mono(ph_samples), float(ph_fs))
        tex_m = rosin_and_breath_texture(_mono(ph_samples), float(ph_fs))
    else:
        spatial_m = spatial_realism_metrics(note_mono, float(fs))
        phrase_art_wav = phrase_articulation_metrics(note_mono, float(fs))
        live_m = liveliness_microdynamics(note_mono, float(fs))
        tex_m = rosin_and_breath_texture(note_mono, float(fs))

    # Атака берётся наихудшая по контактному/Rust-аудиту
    contact = audit_rep.get("contact") or {}
    attack_ms = _finite(contact.get("max_attack_ms"))
    if attack_ms is not None:
        phrase_art_wav["first_attack_ms"] = attack_ms

    measurements = {
        "fs": _finite(fs),
        "body_area_m2": _finite(body_area),
        "ka1_cutoff_hz": _finite(cutoff_b),
        "radiation_lo_rms": _finite(lo_rms),
        "radiation_hi_rms": _finite(hi_rms),
        "radiation_hi_lo_ratio": _finite(rad_hi_lo_ratio),
        "ltas_mean_lsd_db": _finite(((audit_rep.get("refs") or {}).get("summary") or {}).get("mean_lsd_db")),
        "cpp_db": cepstral_peak_prominence_db(note_mono, float(fs)),
        "texture": tex_m,
        "articulation": phrase_art_wav,
        "liveliness": live_m,
        "spatial": spatial_m,
        "spatial_source": spatial_source,
        "ref_bark": ref_bark,
        "ref_mr_stft": ref_mr,
        "phrase_compare": phrase_cmp,
    }

    checks = _build_wav_realism_checks(
        measurements,
        profile,
        is_phrase=(phrase_wav is not None or stereo_wav is not None),
        source="python",
    )

    # Специфические для смычковой модели проверки баланса Radiation и сравнения фраз
    if profile.radiation_hi_lo_ratio is not None:
        r_lo, r_hi = profile.radiation_hi_lo_ratio
        checks.append(
            _check(
                "realism.timbre.radiation_hi_lo_ratio",
                "timbre",
                "radiation_hi_lo_ratio",
                rad_hi_lo_ratio,
                f"{r_lo:.2f}..{r_hi:.2f}",
                _corridor(rad_hi_lo_ratio, r_lo, r_hi),
                f"отношение ветвей излучения ВЧ/НЧ = {_fmt(rad_hi_lo_ratio, 2)} (> {r_hi:.1f} — корона подставки душит монополь A0 и нижний бас)",
                source="python",
            )
        )
    if isinstance(phrase_cmp, dict) and phrase_cmp.get("status") == "OK":
        p_bark = _finite((phrase_cmp.get("bark") or {}).get("bark_lsd_db"))
        checks.append(
            _check(
                "realism.articulation.phrase_ref_bark_lsd",
                "articulation",
                "phrase_bark_lsd_db",
                p_bark,
                f"<= {profile.bark_lsd_pass_db + 1.5:.1f} dB (WARN <= {profile.bark_lsd_warn_db + 2.0:.1f})",
                _upper(p_bark, profile.bark_lsd_pass_db + 1.5, profile.bark_lsd_warn_db + 2.0),
                f"сравнение фразы с `phrase_detache.wav` по 24 полосам Барка = {_fmt(p_bark, 2)} дБ (LTAS LSD={_fmt(phrase_cmp.get('ltas_lsd_db'), 2)} дБ)",
                source="refs",
            )
        )

    score = compute_realism_score(checks)
    causes = _diagnose_root_causes(measurements, checks, profile)

    report = {
        "schema": REALISM_SCHEMA,
        "generated_at": started.isoformat(timespec="seconds"),
        "target_type": "instrument",
        "label": inst_id,
        "family": profile.family,
        "path": str(toml),
        "measurements": measurements,
        "checks": checks,
        "realism_score": score,
        "root_causes": causes,
        "verdict": verdict_of(checks),
        "artifacts": {"report_json": None, "report_md": None},
    }
    report = _json_safe(report)
    if write_reports:
        _write_report_files(report, out_dir=out_dir, stem=f"{inst_id}_realism_report")
    return report


def _diagnose_root_causes(measurements: dict, checks: list[dict], profile: targets.RealismTargets) -> list[dict]:
    """Сформировать предметные диагнозы по всем проваленным/пограничным осям."""
    causes: list[dict] = []
    by_id = {c["id"]: c for c in checks}

    rad = by_id.get("realism.timbre.radiation_hi_lo_ratio")
    if rad and rad["status"] in ("WARN", "FAIL"):
        causes.append(
            {
                "id": "radiation_bridge_area_bias",
                "severity": "high",
                "axis": "timbre",
                "title": "Перекос верхней ветви Radiation заглушает корпус и фундамент",
                "evidence": f"hi/lo RMS = {_fmt(rad['value'], 2)} (норма {rad['target']})",
            }
        )

    tex = by_id.get("realism.texture.hf_noise_to_harmonic")
    if tex and tex["status"] in ("WARN", "FAIL") and (tex.get("value") or 0.0) < -24.0:
        causes.append(
            {
                "id": "sterile_deterministic_excitation",
                "severity": "high",
                "axis": "texture",
                "title": "Детерминированное трение/возбуждение лишено ВЧ-текстуры канифоли/турбулентности",
                "evidence": f"hf_noise_to_harmonic = {_fmt(tex['value'], 1)} дБ (цель {tex['target']})",
            }
        )

    kc = by_id.get("realism.texture.kargyraa_click_crest")
    if kc and kc["status"] in ("WARN", "FAIL"):
        causes.append(
            {
                "id": "synthetic_kargyraa_impulse_click",
                "severity": "high",
                "axis": "texture",
                "title": "Искусственный импульсный щелчок ложных складок вместо вязкоупругого смыкания",
                "evidence": f"hf_click_crest_db = {_fmt(kc['value'], 1)} дБ (предел {kc['target']})",
            }
        )

    mod_c = by_id.get("realism.liveliness.sustain_mod")
    ccv_c = by_id.get("realism.liveliness.centroid_cv")
    if (mod_c and mod_c["status"] in ("WARN", "FAIL")) or (ccv_c and ccv_c["status"] in ("WARN", "FAIL")):
        causes.append(
            {
                "id": "robotic_flat_sustain",
                "severity": "high",
                "axis": "liveliness",
                "title": "Статичный сустейн без физиологической микродинамики рук и дыхания",
                "evidence": f"mod_index={_fmt(mod_c['value'] if mod_c else None, 4)}, centroid_cv={_fmt(ccv_c['value'] if ccv_c else None, 4)}",
            }
        )

    sp_b = by_id.get("realism.spatial.stereo_bands")
    if sp_b and sp_b["status"] in ("WARN", "FAIL"):
        causes.append(
            {
                "id": "mono_or_narrow_ms_collapse",
                "severity": "high" if sp_b["status"] == "FAIL" else "medium",
                "axis": "spatial",
                "title": "Моно-сигнал или узкополосный M/S вместо многоточечного 3D-излучения корпуса и сцены",
                "evidence": sp_b["message"],
            }
        )

    return causes


def _write_report_files(report: dict, *, out_dir: str | Path | None, stem: str) -> None:
    target_dir = Path(out_dir) if out_dir is not None else ROOT / "renders" / "harness"
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / f"{stem}.json"
    md_path = target_dir / f"{stem}.md"
    report["artifacts"] = {"report_json": str(json_path), "report_md": str(md_path), "out_dir": str(target_dir)}
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(report_markdown(report), encoding="utf-8")


# ─────────────────────────────────────────────────────── Сквозная валидация всего проекта


def validate_project_suite(
    *,
    out_dir: str | Path | None = None,
    quick: bool = False,
    run_neural: bool = True,
    write_reports: bool = True,
) -> dict:
    """Сквозная валидация всех инструментов стека и сводный отчёт ``realism_suite_report``."""
    started = _dt.datetime.now(_dt.timezone.utc)
    targets_list: list[dict] = []

    # 1. Contrabass 3/4 (+ renders/arco_v4_phrase.wav если существует)
    cb_toml = ROOT / "instruments" / "contrabass.orch.toml"
    cb_phrase = ROOT / "renders" / "arco_v4_phrase.wav"
    if cb_toml.is_file():
        targets_list.append(
            validate_instrument_realism(
                cb_toml,
                phrase_wav=cb_phrase if cb_phrase.is_file() else None,
                quick=quick,
                write_reports=False,
            )
        )

    # 2. Cello 4/4 (+ renders/plugin_demo_calibrated.wav если существует)
    cello_toml = ROOT / "instruments" / "cello.orch.toml"
    cello_phrase = ROOT / "renders" / "plugin_demo_calibrated.wav"
    if cello_toml.is_file():
        targets_list.append(
            validate_instrument_realism(
                cello_toml,
                phrase_wav=cello_phrase if cello_phrase.is_file() else None,
                quick=quick,
                write_reports=False,
            )
        )

    # 3. HumanVoice (боевое моно-ядро плагина)
    hv_modal = ROOT / "renders" / "voice-listen" / "01-modal-140.wav"
    hv_karg = ROOT / "renders" / "voice-listen" / "05-kargyraa-200.wav"
    for label, wav_p in (
        ("human-voice-core-modal", hv_modal),
        ("human-voice-core-kargyraa", hv_karg),
    ):
        if wav_p.is_file():
            targets_list.append(
                validate_wav_realism(
                    wav_p,
                    family="voice",
                    label=label,
                    run_neural=run_neural,
                    write_reports=False,
                )
            )

    # 4. CoupledBassVoice + StereoBody (прототип v2 с 4-точечным телом и вязкоупругими складками)
    v2_bass = ROOT / "renders" / "voice-low-experiments" / "05-b4-master-living-breath-throat-bass-73hz.wav"
    v2_phrase = ROOT / "renders" / "voice-breath-b4" / "09-h-legato-phrase-single-tract-polyphony.wav"
    for label, wav_p in (
        ("coupled-bass-voice-3d", v2_bass),
        ("coupled-bass-voice-phrase", v2_phrase),
    ):
        if wav_p.is_file():
            targets_list.append(
                validate_wav_realism(
                    wav_p,
                    family="voice",
                    label=label,
                    run_neural=run_neural,
                    write_reports=False,
                )
            )

    scores = [t["realism_score"]["overall"] for t in targets_list if (t.get("realism_score") or {}).get("overall") is not None]
    suite_report = {
        "schema": REALISM_SCHEMA,
        "generated_at": started.isoformat(timespec="seconds"),
        "target_type": "suite",
        "label": "les.orchestra-realism-suite",
        "models_catalog": stack_models_catalog(),
        "mean_realism_score": _finite(float(np.mean(scores))) if scores else None,
        "targets": targets_list,
        "artifacts": {"report_json": None, "report_md": None},
    }
    suite_report = _json_safe(suite_report)
    if write_reports:
        target_dir = Path(out_dir) if out_dir is not None else ROOT / "renders" / "harness"
        target_dir = target_dir.resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        json_path = target_dir / "realism_suite_report.json"
        md_path = target_dir / "realism_suite_report.md"
        suite_report["artifacts"] = {"report_json": str(json_path), "report_md": str(md_path), "out_dir": str(target_dir)}
        json_path.write_text(json.dumps(suite_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        md_path.write_text(suite_markdown(suite_report), encoding="utf-8")
    return suite_report


# ─────────────────────────────────────────────────────── Markdown-отчёты


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def report_markdown(report: dict) -> str:
    if report.get("target_type") == "suite":
        return suite_markdown(report)
    sc = report.get("realism_score") or {}
    axes = sc.get("axes") or {}
    verdict = report.get("verdict") or {}
    counts = verdict.get("counts") or {}
    lines: list[str] = [
        f"# REALISM VALIDATION — {report.get('label')} ({report.get('family')})",
        "",
        f"**REALISM SCORE: {_fmt(sc.get('overall'), 1)} / 100 (Grade {sc.get('grade', '?')})** · "
        f"Verdict: **{verdict.get('status', '?')}** "
        f"(pass={counts.get('pass', 0)}, warn={counts.get('warn', 0)}, fail={counts.get('fail', 0)}, skipped={counts.get('skipped', 0)})",
        "",
        "## Оценки по 5 осям реалистичности",
        "",
    ]
    axis_rows = [
        ["1. Тимбр и психоакустика (30%)", _fmt(axes.get("timbre"), 1)],
        ["2. Микро-текстура возбуждения (15%)", _fmt(axes.get("texture"), 1)],
        ["3. Артикуляция и фразировка (15%)", _fmt(axes.get("articulation"), 1)],
        ["4. Живость и микродинамика (20%)", _fmt(axes.get("liveliness"), 1)],
        ["5. 3D-пространственность и тело (20%)", _fmt(axes.get("spatial"), 1)],
    ]
    lines.extend(_md_table(["Ось", "Балл (0..100)"], axis_rows))
    lines.append("")

    checks = report.get("checks") or []
    if checks:
        lines.append("## Проверки")
        lines.append("")
        rows = [
            [f"`{c['id']}`", _fmt(c.get("value"), 3), str(c.get("target")), str(c.get("status")), str(c.get("message"))]
            for c in checks
        ]
        lines.extend(_md_table(["id", "значение", "цель", "статус", "комментарий"], rows))
        lines.append("")

    causes = report.get("root_causes") or []
    if causes:
        lines.append("## Корневые причины снижения реалистичности")
        lines.append("")
        for c in causes:
            lines.append(f"- **{c['id']}** [{c['severity']} / {c['axis']}]: {c['title']} — {c['evidence']}")
        lines.append("")
    return "\n".join(lines) + "\n"


def suite_markdown(suite: dict) -> str:
    lines: list[str] = [
        "# LES.ORCHESTRA — Сквозная валидация реалистичности звука (`orch-realism/1`)",
        "",
        f"Средний индекс реалистичности по проекту: **{_fmt(suite.get('mean_realism_score'), 1)} / 100**",
        "",
        "## Сводка по инструментам и рендерам",
        "",
    ]
    rows: list[list[str]] = []
    for t in suite.get("targets") or []:
        sc = t.get("realism_score") or {}
        ax = sc.get("axes") or {}
        v = (t.get("verdict") or {}).get("status", "?")
        rows.append(
            [
                f"**{t.get('label')}**",
                str(t.get("family")),
                f"**{_fmt(sc.get('overall'), 1)} ({sc.get('grade', '?')})**",
                _fmt(ax.get("timbre"), 1),
                _fmt(ax.get("texture"), 1),
                _fmt(ax.get("articulation"), 1),
                _fmt(ax.get("liveliness"), 1),
                _fmt(ax.get("spatial"), 1),
                v,
            ]
        )
    lines.extend(
        _md_table(
            ["Инструмент / Рендер", "Семейство", "Итог (Grade)", "Тимбр", "Текстура", "Артик.", "Живость", "3D", "Статус"],
            rows,
        )
    )
    lines.append("")

    for t in suite.get("targets") or []:
        lines.append(report_markdown(t))
        lines.append("---")
        lines.append("")

    catalog = suite.get("models_catalog") or []
    if catalog:
        lines.append("## Карта всех моделей стека, использованных в валидации")
        lines.append("")
        m_rows = [
            [f"`{m['id']}`", m["layer"], m["name"], m["status"]]
            for m in catalog
        ]
        lines.extend(_md_table(["ID", "Слой", "Модель", "Статус в проекте"], m_rows))
        lines.append("")
    return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────── CLI


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Система валидации реалистичности звука les.orchestra (orch-realism/1)")
    p.add_argument("target", nargs="?", default=None, help="путь к паспорту .orch.toml или файлу .wav")
    p.add_argument("--suite", action="store_true", help="прогнать полный аудит по всем инструментам и рендерам проекта")
    p.add_argument("--models", action="store_true", help="вывести каталог всех моделей стека")
    p.add_argument("--family", default=None, help="cello | contrabass | voice | bowed_string")
    p.add_argument("--refs", default=None, help="каталог референсных WAV")
    p.add_argument("--phrase-wav", default=None, help="дополнительный WAV фразы для оценки артикуляции и сравнения")
    p.add_argument("--stereo-wav", default=None, help="дополнительный стерео WAV для 3D-метрик")
    p.add_argument("--run-rust", action="store_true", help="включить orch_bench для паспорта")
    p.add_argument("--run-neural", action="store_true", help="включить voicebook + офлайн faster-whisper для голоса")
    p.add_argument("--quick", action="store_true", help="быстрый прогон")
    p.add_argument("--out-dir", default="renders/harness", help="каталог для JSON/MD отчётов")
    p.add_argument("--strict", action="store_true", help="exit 1 при FAIL")
    p.add_argument("--json", action="store_true", help="напечатать JSON в stdout")
    return p


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = _build_parser().parse_args(argv)

    if args.models:
        catalog = stack_models_catalog()
        if args.json:
            print(json.dumps(catalog, ensure_ascii=False, indent=2))
        else:
            for item in catalog:
                print(f"[{item['layer']}] {item['id']} ({item['status']}): {item['name']}")
                print(f"  файлы: {', '.join(item['files'])}")
                print(f"  роль в валидации: {item['role_in_realism_validation']}")
        return 0

    if args.suite:
        rep = validate_project_suite(out_dir=args.out_dir, quick=bool(args.quick), run_neural=bool(args.run_neural))
        print(f"REALISM SUITE: mean_score={_fmt(rep.get('mean_realism_score'), 1)}/100")
        for t in rep.get("targets") or []:
            sc = t.get("realism_score") or {}
            print(f"  {t.get('label'):<28} {_fmt(sc.get('overall'), 1):>5}/100 ({sc.get('grade', '?')})  verdict={(t.get('verdict') or {}).get('status')}")
        art = rep.get("artifacts") or {}
        if art.get("report_md"):
            print(f"отчёт: {art['report_md']}")
        if args.json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0

    if not args.target:
        _build_parser().print_help()
        return 2

    target_path = Path(args.target)
    if target_path.suffix.lower() == ".wav":
        rep = validate_wav_realism(
            target_path,
            family=args.family,
            refs_dir=args.refs,
            run_neural=bool(args.run_neural),
            out_dir=args.out_dir,
        )
    else:
        rep = validate_instrument_realism(
            target_path,
            run_rust=bool(args.run_rust),
            refs_dir=args.refs,
            phrase_wav=args.phrase_wav,
            stereo_wav=args.stereo_wav,
            out_dir=args.out_dir,
            quick=bool(args.quick),
        )

    sc = rep.get("realism_score") or {}
    v = rep.get("verdict") or {}
    print(f"REALISM [{rep.get('label')}]: {_fmt(sc.get('overall'), 1)}/100 (Grade {sc.get('grade', '?')})  VERDICT={v.get('status')}")
    if (rep.get("artifacts") or {}).get("report_md"):
        print(f"отчёт: {rep['artifacts']['report_md']}")
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.strict and (v.get("counts") or {}).get("fail", 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
