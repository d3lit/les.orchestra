"""Смычок: нелинейное трение в точке контакта.

Единственное нелинейное место во всём движке. Всё остальное — линейные моды,
посчитанные один раз при компиляции; смычок работает во времени, по отсчётам.

Устройство решателя (построение Фридлендера). Скорость струны в точке контакта
на отсчёте k складывается из свободного движения и отклика на силу ТОГО ЖЕ
отсчёта — у модального банка есть прямой проход:

    v[k] = v_free[k] + f[k] * Y,      Y = sum_k psi_k^2 / fs

`Y` — мгновенная проводимость в точке контакта, считается один раз. Дальше
нужно пересечь прямую нагрузки с характеристикой трения. Для гиперболического
закона Штрибека это пересечение сводится к КВАДРАТНОМУ уравнению и берётся
точно, без итераций: ~6 операций на отсчёт вместо тридцати шагов бисекции.

Движение Гельмгольца, срыв в скрип при перегрузке, поверхностный звук при
недостатке силы, разница sul tasto и sul ponticello — ничего из этого не
запрограммировано. Всё это следствия пересечения двух кривых.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .instrument import CompiledInstrument


@dataclass
class Rosin:
    """Канифоль: характеристика трения волоса о струну.

    mu_s   — коэффициент покоя (сцепление)
    mu_d   — коэффициент скольжения на большой скорости
    v0     — характерная скорость перехода, м/с
    """

    mu_s: float = 0.85
    mu_d: float = 0.28
    v0: float = 0.10

    def mu(self, v_rel: np.ndarray | float) -> np.ndarray:
        """Коэффициент трения от относительной скорости (закон Штрибека)."""
        v = np.abs(np.asarray(v_rel, dtype=float))
        return self.mu_d + (self.mu_s - self.mu_d) / (1.0 + v / self.v0)


DARK_BASS = Rosin(mu_s=0.85, mu_d=0.28, v0=0.10)


@dataclass
class BowGesture:
    """Жест смычка. Всё, что музыкант делает руками."""

    force: float = 1.6  # Н, прижим
    velocity: float = 0.22  # м/с, знак = направление смычка
    beta: float = 0.075  # позиция x/L: 0.04 sul pont … 0.18 sul tasto
    width: float = 0.014  # м, ширина ленты волоса
    rosin: Rosin = None
    sigma_taper: bool = False  # сглаживать обрыв модального ряда (размен, см. ниже)

    def __post_init__(self) -> None:
        if self.rosin is None:
            self.rosin = DARK_BASS



def solve_friction(
    dv: float, force_n: float, admittance: float, rosin: Rosin, prev_v_rel: float = 0.0
) -> tuple[float, float, bool]:
    """Пересечение прямой нагрузки с кривой трения. Возвращает (сила, v_отн, прилипание).

    Не зависит от того, как представлена струна: работает и с модальным банком,
    и с волноводом. У волновода `admittance` равна 1/(2Z) точно.
    """
    y = admittance
    f_stick = dv / y if y > 0.0 else 0.0
    if abs(f_stick) <= rosin.mu_s * force_n:
        return f_stick, 0.0, True

    s = 1.0 if dv >= 0.0 else -1.0
    d = abs(dv)

    # Подстановка u = 1 + x/v0 сводит пересечение к квадратному уравнению:
    #   v0 u^2 + u (Y F mu_d - D - v0) + Y F (mu_s - mu_d) = 0
    v0 = rosin.v0
    a = v0
    b = y * force_n * rosin.mu_d - d - v0
    c = y * force_n * (rosin.mu_s - rosin.mu_d)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        x = d
    else:
        root = math.sqrt(disc)
        cand = [u for u in ((-b + root) / (2.0 * a), (-b - root) / (2.0 * a)) if u >= 1.0]
        if not cand:
            x = d
        else:
            xs = [v0 * (u - 1.0) for u in cand]
            x = min(xs, key=lambda v: abs(v - abs(prev_v_rel)))

    x = min(max(x, 0.0), d)
    return (dv - s * x) / y, s * x, False


class Bow:
    """Смычок, приложенный к скомпилированному инструменту."""

    def __init__(
        self,
        inst: CompiledInstrument,
        fs: float,
        string: int = 0,
        gesture: BowGesture | None = None,
    ) -> None:
        self.inst = inst
        self.fs = float(fs)
        self.string = string
        self.gesture = gesture or BowGesture()

        self.bank, self.keep = inst.bank(fs)
        self.omega = 2.0 * math.pi * self.bank.freqs
        self._set_position(self.gesture.beta, self.gesture.width)

        self._sticking = True
        self._v_rel = 0.0

    # ─────────────────────────────── геометрия контакта

    def _set_position(self, beta: float, width: float) -> None:
        """Форма мод в точке контакта и мгновенная проводимость.

        Проводимость — самое тонкое место всей вехи. У идеальной струны точечная
        сила порождает две бегущие волны, и скорость в точке приложения равна
        f/(2Z), где Z = sqrt(T*mu) — волновое сопротивление. Усечённый модальный
        банк столько НЕ НАБИРАЕТ: суммы psi^2/fs хватает лишь на часть, потому
        что короткие волны в банк не попали.

        Усечение мод занижает проводимость: отношение
        `admittance / ideal_admittance` показывает, насколько банк не добрал
        коротких волн. Полный набор до Найквиста даёт отношение около единицы.
        """
        spec = self.inst.specs[self.string]
        psi = self.inst.contact_shape(self.string, beta, width)[self.keep]
        self.psi = psi
        self.psi_omega = psi * self.omega

        if self.gesture.sigma_taper:
            # Сигма-множители Ланцоша. Резкий обрыв модального ряда даёт Гиббс:
            # сила контакта начинает звенеть на самых верхних модах банка
            # (измерено: 16.4 и 19.6 кГц при обрыве на 21 кГц), и это звяканье
            # дробит фазу скольжения на ложные микросрывы. Плавный обрыв убирает
            # его примерно в шесть раз. Цена — проводимость падает до ~0.7
            # от 1/(2Z), то есть контакт становится мягче реального.
            psi = psi * np.sinc(self.bank.freqs / self.bank.freqs.max())
            self.psi = psi
            self.psi_omega = psi * self.omega

        theta = self.omega / self.fs
        self.drive_re = psi * np.sin(theta) / self.omega**2
        self.drive_im = psi * (1.0 - np.cos(theta)) / self.omega**2

        z_wave = math.sqrt(spec.tension * spec.mu)
        self.wave_impedance = z_wave
        self.ideal_admittance = 1.0 / (2.0 * z_wave)
        # Та же величина, что и в считывании скорости — схема самосогласована.
        self.admittance = float(np.dot(self.psi_omega, self.drive_re))

    # ─────────────────────────────── решатель трения

    def _friction_force(self, dv: float, force_n: float) -> float:
        """Сила трения при заданной разнице скоростей `dv = v_смычка - v_free`.

        Прилипание: относительная скорость нулевая, сила — сколько нужно, но не
        больше mu_s*F. Скольжение: точный корень квадратного уравнения.
        """
        f, v_rel, sticking = solve_friction(
            dv, force_n, self.admittance, self.gesture.rosin, self._v_rel
        )
        self._sticking = sticking
        self._v_rel = v_rel
        return f

    # ─────────────────────────────── прогон

    def render(
        self,
        n_samples: int,
        force: np.ndarray | float | None = None,
        velocity: np.ndarray | float | None = None,
        pickup: str = "radiation",
    ) -> np.ndarray:
        """Провести смычком n_samples отсчётов.

        `force` и `velocity` могут быть массивами — это огибающие жеста
        (атака, смена направления, добор).
        """
        g = self.gesture
        fn = np.full(n_samples, g.force) if np.isscalar(force or g.force) else np.asarray(force)
        if force is not None and not np.isscalar(force):
            fn = np.asarray(force, dtype=float)
        elif force is not None:
            fn = np.full(n_samples, float(force))

        vb = np.full(n_samples, g.velocity)
        if velocity is not None:
            vb = (
                np.asarray(velocity, dtype=float)
                if not np.isscalar(velocity)
                else np.full(n_samples, float(velocity))
            )

        w_out = (
            self.inst.radiation_weights() if pickup == "radiation" else self.inst.bridge_weights()
        )[self.keep]

        z = self.bank.z
        p = self.bank.p
        psi_omega = self.psi_omega
        drive_re = self.drive_re
        drive_im = self.drive_im

        out = np.empty(n_samples)
        self.contact_force = np.empty(n_samples)
        self.contact_slip = np.empty(n_samples)

        for i in range(n_samples):
            z *= p
            v_free = float(np.dot(psi_omega, z.real))
            f = self._friction_force(vb[i] - v_free, fn[i])
            z.real += drive_re * f
            z.imag += drive_im * f
            out[i] = float(np.dot(w_out, z.imag))
            self.contact_force[i] = f
            self.contact_slip[i] = self._v_rel

        self.bank.z = z
        if pickup == "radiation":
            out = np.gradient(np.gradient(out)) * self.fs * self.fs
        return out


# ─────────────────────────────── измерения по контакту


def slips_per_period(slip: np.ndarray, fs: float, f0: float, skip: float = 0.3) -> float:
    """Сколько срывов приходится на период основного тона.

    Движение Гельмгольца — ровно один срыв за период. Два и больше — двойной
    срыв (тот самый «поверхностный» или сорванный звук), дробное число —
    нерегулярность, то есть скрип.
    """
    i0 = int(skip * len(slip))
    s = slip[i0:]
    if len(s) < 100:
        return float("nan")

    sticking = np.abs(s) < 1e-9
    onsets = np.flatnonzero(sticking[:-1] & ~sticking[1:])
    if len(onsets) < 2:
        return 0.0 if sticking.all() else float(len(onsets))

    duration = len(s) / fs
    return float(len(onsets)) / (duration * f0)


def helmholtz_period(slip: np.ndarray, fs: float, skip: float = 0.3) -> float:
    """Период движения по интервалам между срывами, с."""
    i0 = int(skip * len(slip))
    s = slip[i0:]
    sticking = np.abs(s) < 1e-9
    onsets = np.flatnonzero(sticking[:-1] & ~sticking[1:])
    if len(onsets) < 3:
        return float("nan")
    return float(np.median(np.diff(onsets)) / fs)


def spectral_centroid(x: np.ndarray, fs: float, skip: float = 0.3) -> float:
    """Спектральный центроид, Гц — мера яркости тембра."""
    i0 = int(skip * len(x))
    seg = x[i0:]
    if len(seg) < 256:
        return float("nan")
    win = np.hanning(len(seg))
    mag = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / fs)
    total = mag.sum()
    return float(np.dot(mag, freqs) / total) if total > 0 else float("nan")


def attack_time(x: np.ndarray, fs: float, target: float = 0.9) -> float:
    """Время выхода на установившийся режим, с."""
    env = np.abs(x)
    n = max(int(0.005 * fs), 8)
    env = np.convolve(env, np.ones(n) / n, mode="same")
    steady = float(np.median(env[int(0.6 * len(env)) :]))
    if steady <= 0.0:
        return float("nan")
    above = np.flatnonzero(env >= target * steady)
    return float(above[0] / fs) if len(above) else float("nan")
