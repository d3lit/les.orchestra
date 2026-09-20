"""Физика струны: связи между строем, натяжением, жёсткостью и затуханием.

Всё в СИ. Ссылки на модель — в docs/ARCHITECTURE.md §2.
"""

from __future__ import annotations

import math

import numpy as np

# ─────────────────────────────── строй ↔ натяжение ↔ погонная масса


def f0_ideal(tension: float, mu: float, length: float) -> float:
    """Частота идеальной (гибкой) струны, Гц."""
    return math.sqrt(tension / mu) / (2.0 * length)


def tension_for(f0: float, mu: float, length: float) -> float:
    """Натяжение, дающее заданный строй, Н."""
    return 4.0 * length**2 * f0**2 * mu


def mu_for(f0: float, tension: float, length: float) -> float:
    """Погонная масса, дающая заданный строй, кг/м."""
    return tension / (4.0 * length**2 * f0**2)


# ─────────────────────────────── жёсткость → инармоничность


def inharmonicity(EI: float, tension: float, length: float) -> float:
    """Коэффициент инармоничности B = pi^2 EI / (T L^2), безразмерный.

    Частоты обертонов: f_n = n f0 sqrt(1 + B n^2).
    """
    return math.pi**2 * EI / (tension * length**2)


def partial_freqs(f0: float, B: float, n: np.ndarray | int) -> np.ndarray:
    """Частоты обертонов жёсткой струны."""
    n = np.asarray(n, dtype=float)
    return n * f0 * np.sqrt(1.0 + B * n * n)


def n_partials_below(f0: float, B: float, f_max: float) -> int:
    """Сколько обертонов укладывается ниже f_max."""
    n = 1
    while partial_freqs(f0, B, n + 1) < f_max and n < 4096:
        n += 1
    return n


# ─────────────────────────────── затухание


def alpha(
    f: np.ndarray | float, damp_air: float, damp_int: float, q_floor: float | None = None
) -> np.ndarray:
    """Скорость затухания обертона, 1/с.

    Упрощённая модель Валетта–Куэсты: вязкое сопротивление воздуха (почти
    постоянное) плюс внутренние потери материала, растущие как f^2.
    Амплитуда обертона идёт как exp(-alpha(f) t).

    `q_floor` ограничивает добротность СНИЗУ. Чистый закон f^2 даёт Q ~ 1/f,
    то есть добротность обваливается с частотой без предела: на 5 кГц петлевое
    усиление выходит 0.18, и под смычком верх умирает, не успев прозвучать —
    энергия выше 1 кГц падает до нуля. У реальных струн так не происходит:
    вклады воздушного трения (~sqrt(f)) и термоупругих потерь не дают
    добротности падать как 1/f. Порог — грубая, но честная заплата на это,
    подлежит замене полной моделью Валетта при калибровке в M6.
    """
    f = np.asarray(f, dtype=float)
    a = damp_air + damp_int * f * f
    if q_floor is not None and q_floor > 0.0:
        a = np.minimum(a, math.pi * np.maximum(f, 1.0) / q_floor)
    return a


def t60(f: np.ndarray | float, damp_air: float, damp_int: float) -> np.ndarray:
    """Время спада на 60 дБ, с."""
    return math.log(1000.0) / alpha(f, damp_air, damp_int)


def loop_gain(
    f: np.ndarray | float, f0: float, damp_air: float, damp_int: float, q_floor: float | None = None
) -> np.ndarray:
    """Модуль петлевого усиления за один обход волновода.

    Обход длится 1/f0 секунд, за это время амплитуда падает в exp(-alpha/f0) раз.
    Это и есть целевая АЧХ фильтра потерь.
    """
    return np.exp(-alpha(f, damp_air, damp_int, q_floor) / f0)


# ─────────────────────────────── возбуждение


def pluck_modal_amplitudes(n: np.ndarray, beta: float, width: float, nail: float) -> np.ndarray:
    """Амплитуды мод при щипке в точке beta (доля длины от гайки).

    Идеальный щипок — треугольное начальное смещение: A_n ~ sin(n pi beta)/n^2.
    Отсюда бесплатно берутся гребёнчатые нули: щипок в 1/5 длины гасит 5-ю моду.
    Конечная ширина пальца сглаживает угол треугольника и режет верх;
    ноготь (nail -> 1) делает контакт острее и возвращает верх.
    """
    n = np.asarray(n, dtype=float)
    denom = math.pi**2 * beta * (1.0 - beta)
    amp = 2.0 * np.sin(n * math.pi * beta) / (denom * n * n)
    w_eff = width * (1.0 - 0.85 * nail)
    if w_eff > 0.0:
        amp = amp * np.exp(-0.5 * (n * math.pi * w_eff) ** 2)
    return amp
