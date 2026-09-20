"""Струна как набор мод жёсткой закреплённой струны.

Моды: f_n = n f0 sqrt(1 + B n^2),  форма phi_n(x) = sin(n pi x / L).
Затухание каждой моды берётся из физической модели потерь, а не подгоняется.

Почему модальная форма, а не цифровой волновод — см. docs/DECISIONS.md #1:
коротко, для контрабаса B ~ 1e-5, и нужный частотно-зависимый провал задержки
лежит в узкой полосе у нуля, где каскад всепропускающих звеньев даёт ошибку
по частотам обертонов ~1 % при допуске 0.05 %.

Точка подключения смычка (M3) есть: velocity_at/inject_at работают через
формы мод, поэтому позиция и КОНЕЧНАЯ ШИРИНА контакта задаются честно.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import physics
from .resonator import ModalBank


@dataclass
class StringSpec:
    """Физический паспорт одной струны."""

    name: str
    tuning_hz: float
    mu: float
    tension: float
    EI: float
    damp_air: float
    damp_int: float
    length: float
    q_floor: float | None = None  # нижний порог добротности, см. physics.alpha
    radius: float | None = None  # м, эффективный радиус струны (для кручения)
    shear_modulus: float | None = None  # Па, эффективный модуль сдвига
    torsion_q: float = 100.0  # добротность торсионных мод — она низкая
    #: Кручение включается только если заданы radius и shear_modulus.
    #: По умолчанию ВЫКЛЮЧЕНО, и это сознательно: оно радикально ускоряет
    #: атаку (захват Гельмгольца за 1.1 периода вместо 27), но при этом сужает
    #: играбельную область по Шелленгу до 1.2x против 1.2–3.8x без него.
    #: Помирить это может только калибровка по измерениям — см. DECISIONS #9.

    @property
    def rho_eff(self) -> float:
        """Эффективная плотность из погонной массы и радиуса."""
        if not self.radius:
            return float("nan")
        return self.mu / (math.pi * self.radius**2)

    @property
    def torsion_speed(self) -> float:
        """Скорость торсионной волны sqrt(G/rho) — в десятки раз выше поперечной."""
        return math.sqrt(self.shear_modulus / self.rho_eff)

    @property
    def torsion_impedance(self) -> float:
        """Торсионный импеданс, приведённый к ПОВЕРХНОСТИ струны.

        Z_theta = sqrt(I_p * GJ) для круглого сечения; приведение к поверхности
        делит на a^2, потому что сила = момент/a, а скорость поверхности = a*omega.
        """
        a = self.radius
        return (math.pi * a**2 / 2.0) * math.sqrt(self.rho_eff * self.shear_modulus)

    @property
    def f0(self) -> float:
        return physics.f0_ideal(self.tension, self.mu, self.length)

    @property
    def B(self) -> float:
        return physics.inharmonicity(self.EI, self.tension, self.length)


class ModalString:
    def __init__(
        self,
        spec: StringSpec,
        fs: float = 48000.0,
        f_max: float = 10000.0,
        max_modes: int = 256,
    ) -> None:
        self.spec = spec
        self.fs = float(fs)

        f0 = spec.f0
        B = spec.B
        limit = min(f_max, 0.45 * fs)
        n_modes = min(max_modes, physics.n_partials_below(f0, B, limit))
        if n_modes < 1:
            raise ValueError("ни одна мода не помещается ниже предела полосы")

        self.n = np.arange(1, n_modes + 1, dtype=float)
        self._stop_ratio = 1.0  # доля длины, которая звучит (прижим пальца)
        self.bank = ModalBank(*self._modal_set(f0), fs)

        # Веса съёма: поперечная сила на подставке F = T * dy/dx |_{x=L}.
        # Отсюда знакочередование и множитель n — спектр силы падает как 1/n
        # при щипковых амплитудах 1/n^2, что и наблюдается на реальной струне.
        self.bridge_weights = ((-1.0) ** (self.n + 1)) * self.n * math.pi * spec.tension / spec.length
        self.bridge_weights = self.bridge_weights / np.max(np.abs(self.bridge_weights))

        # Модальная масса sin-мод: m_n = mu * L / 2 (одинакова для всех).
        self.modal_mass = spec.mu * spec.length / 2.0

    # ─────────────────────────────── набор мод

    def _modal_set(self, f0: float) -> tuple[np.ndarray, np.ndarray]:
        freqs = physics.partial_freqs(f0, self.spec.B, self.n)
        alphas = physics.alpha(freqs, self.spec.damp_air, self.spec.damp_int)
        return freqs, alphas

    @property
    def f0_current(self) -> float:
        return float(self.bank.freqs[0]) / math.sqrt(1.0 + self.spec.B)

    def set_frequency(self, f0: float) -> None:
        """Перестроить струну (глиссандо, смена прижима).

        Приближение медленно меняющихся параметров: амплитуды мод сохраняются,
        частоты и декременты пересчитываются. Для скоростей глиссандо, которые
        встречаются в игре, это физически адекватно.
        """
        freqs, alphas = self._modal_set(f0)
        keep = freqs < 0.49 * self.fs
        if not np.all(keep):
            freqs = np.where(keep, freqs, 0.49 * self.fs)
            alphas = np.where(keep, alphas, 1e5)  # заглушить ушедшие за Найквист
        self.bank.retune(freqs, alphas)

    # ─────────────────────────────── формы мод

    def shape(self, beta: float) -> np.ndarray:
        """phi_n(beta) — смещение моды n в точке beta (доля длины от гайки)."""
        return np.sin(self.n * math.pi * beta)

    def shape_window(self, beta: float, width: float) -> np.ndarray:
        """Форма мод, усреднённая по пятну контакта ширины width (доли длины).

        Это и есть «смычок конечной ширины»: широкий контакт сам по себе
        не может возбудить моды с длиной волны меньше пятна.
        """
        if width <= 0.0:
            return self.shape(beta)
        k = self.n * math.pi
        return np.sin(k * beta) * np.sinc(k * width / (2.0 * math.pi))

    # ─────────────────────────────── возбуждение

    def pluck(self, beta: float = 0.12, width: float = 0.018, nail: float = 0.0, amp: float = 1.0) -> None:
        """Щипок: треугольное начальное смещение с вершиной в beta."""
        w_rel = width / self.spec.length
        a = physics.pluck_modal_amplitudes(self.n, beta, w_rel, nail) * amp
        self.bank.excite_displacement(a)

    def inject_at(self, beta: float, force: float, width: float = 0.0) -> None:
        """Сила в точке beta, разложенная по модам — вход для смычка в M3."""
        phi = self.shape_window(beta, width / self.spec.length if width else 0.0)
        omega = 2.0 * math.pi * self.bank.freqs
        self.bank.add_drive(phi * force / (self.modal_mass * omega * self.fs))

    def velocity_at(self, beta: float, width: float = 0.0) -> float:
        """Поперечная скорость струны в точке контакта — вход решателя трения."""
        phi = self.shape_window(beta, width / self.spec.length if width else 0.0)
        omega = 2.0 * math.pi * self.bank.freqs
        return float(np.dot(self.bank.z.real * omega, phi))

    def displacement_at(self, beta: float) -> float:
        return float(np.dot(self.bank.displacement(), self.shape(beta)))

    # ─────────────────────────────── прогон

    def render(self, n_samples: int, glide_to: float | None = None, block: int = 8) -> np.ndarray:
        """Сгенерировать сигнал силы на подставке.

        glide_to — конечная частота глиссандо (экспоненциальное по высоте).
        Перестройка идёт блоками по block сэмплов: у комплексного резонатора
        смена полюса не рвёт амплитуду, поэтому щелчков это не даёт.
        """
        if glide_to is None:
            return self.bank.render(n_samples, self.bridge_weights)

        f_start = self.f0_current
        ratio = math.log(glide_to / f_start)
        out = np.empty(n_samples, dtype=np.float64)
        done = 0
        while done < n_samples:
            k = min(block, n_samples - done)
            # Частота блока берётся по его концу, чтобы последний блок пришёл
            # ровно в цель, а не остановился на шаг раньше.
            t = (done + k - 1) / max(n_samples - 1, 1)
            self.set_frequency(f_start * math.exp(ratio * t))
            out[done : done + k] = self.bank.render(k, self.bridge_weights)
            done += k
        return out
