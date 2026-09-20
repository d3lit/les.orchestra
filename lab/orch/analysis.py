"""Измерения по синтезированному сигналу — тем же способом, каким потом будут
обрабатываться записи реального инструмента (M6). Тесты сравнивают результат
с физической моделью, а не с «золотым» файлом.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, signal


def partial_frequencies(
    x: np.ndarray,
    fs: float,
    f_expected: np.ndarray,
    spacing: float | None = None,
    search_frac: float = 0.35,
) -> np.ndarray:
    """Точные частоты обертонов: пик в спектре + параболическая интерполяция.

    Окно Ханна и интерполяция по логарифму магнитуды дают точность порядка
    тысячных долей бина — этого хватает, чтобы измерять инармоничность B ~ 1e-5.

    spacing — расстояние между соседними обертонами (обычно f0). Задаёт ширину
    окна поиска: шире половины расстояния — и пик соседа будет пойман как свой.
    """
    if spacing is None:
        spacing = float(f_expected[0])
    half = max(3.0, search_frac * spacing)
    n = len(x)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    df = freqs[1] - freqs[0]

    out = np.empty(len(f_expected))
    for k, fe in enumerate(f_expected):
        lo = max(1, int((fe - half) / df))
        hi = min(len(spec) - 2, int((fe + half) / df))
        if hi <= lo:
            out[k] = np.nan
            continue
        j = lo + int(np.argmax(spec[lo : hi + 1]))
        a, b, c = (np.log(spec[j - 1] + 1e-300), np.log(spec[j] + 1e-300), np.log(spec[j + 1] + 1e-300))
        denom = a - 2.0 * b + c
        delta = 0.0 if abs(denom) < 1e-30 else 0.5 * (a - c) / denom
        out[k] = (j + delta) * df
    return out


def fit_inharmonicity(f_meas: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Подгонка f_n = n f0 sqrt(1 + B n^2). Возвращает (f0, B)."""
    ok = np.isfinite(f_meas)
    n = n[ok].astype(float)
    f = f_meas[ok]

    def model(nn, f0, B):
        return nn * f0 * np.sqrt(1.0 + B * nn * nn)

    p0 = (f[0], 1e-5)
    popt, _ = optimize.curve_fit(model, n, f, p0=p0, maxfev=20000)
    return float(popt[0]), float(popt[1])


def partial_envelope(
    x: np.ndarray, fs: float, f: float, spacing: float, periods: float = 12.0
) -> tuple[np.ndarray, np.ndarray]:
    """Огибающая одного обертона: кратковременный DFT точно на его частоте.

    Окно берётся кратным периоду ОСНОВНОГО тона, поэтому соседние обертоны
    отстоят на целое число бинов и с окном Ханна не протекают.
    Сдвиг окна на dt умножает интеграл на exp(-alpha dt), так что наклон
    логарифма огибающей даёт alpha без смещения, даже если окно длиннее
    характерного времени спада.
    """
    w_len = int(round(periods * fs / spacing))
    w_len = max(w_len, 64)
    if w_len >= len(x):
        return np.array([]), np.array([])

    hop = max(w_len // 4, 1)
    win = np.hanning(w_len)
    ref = np.exp(-2j * math.pi * f * np.arange(w_len) / fs) * win

    starts = np.arange(0, len(x) - w_len, hop)
    mags = np.empty(len(starts))
    for i, s in enumerate(starts):
        mags[i] = abs(np.dot(x[s : s + w_len], ref))
    t = (starts + w_len / 2.0) / fs
    return t, mags


def decay_rate(
    x: np.ndarray,
    fs: float,
    f: float,
    spacing: float | None = None,
    drop_db: float = 30.0,
) -> float:
    """Скорость затухания alpha [1/с] одного обертона.

    spacing — расстояние между соседними обертонами (обычно f0). Нужно, чтобы
    подобрать длину окна, разделяющую обертоны.
    """
    t, env = partial_envelope(x, fs, f, spacing if spacing else f)
    if len(env) < 4:
        return float("nan")

    peak_i = int(np.argmax(env))
    peak = env[peak_i]
    if peak <= 0.0:
        return float("nan")

    floor = peak * 10 ** (-drop_db / 20.0)
    below = np.nonzero(env[peak_i:] < floor)[0]
    i1 = peak_i + (int(below[0]) if len(below) else len(env) - peak_i)
    if i1 - peak_i < 4:
        return float("nan")

    slope = np.polyfit(t[peak_i:i1], np.log(env[peak_i:i1]), 1)[0]
    return float(-slope)


def band_energy(x: np.ndarray, fs: float, f_lo: float) -> float:
    """Энергия выше f_lo — детектор щелчков при модуляции задержки."""
    sos = signal.butter(8, f_lo / (fs / 2.0), btype="highpass", output="sos")
    y = signal.sosfilt(sos, x)
    return float(np.sum(y * y))
