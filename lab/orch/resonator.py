"""Банк модальных резонаторов — общий решатель для струн (M1) и корпуса (M2).

Каждая мода — комплексный полюс p = exp((-alpha + i*2*pi*f)/fs), состояние z.
Шаг: z <- p*z + drive. Смещение моды q = Im(z).

Почему комплексная форма, а не биквад в прямой форме:
  • частота и декремент задаются ТОЧНО, без ошибки билинейного преобразования;
  • перестройка p на ходу (глиссандо, прижим) не рвёт амплитуду и фазу —
    это просто поворот вектора, тогда как у биквада смена коэффициентов
    даёт скачок состояния;
  • одинаково работает для струны и для корпуса.
"""

from __future__ import annotations

import numpy as np


class ModalBank:
    def __init__(self, freqs: np.ndarray, alphas: np.ndarray, fs: float) -> None:
        self.fs = float(fs)
        self.freqs = np.asarray(freqs, dtype=float).copy()
        self.alphas = np.asarray(alphas, dtype=float).copy()
        if np.any(self.freqs >= fs / 2.0):
            raise ValueError("мода выше Найквиста — обрежьте набор мод при компиляции")
        self.z = np.zeros(len(self.freqs), dtype=np.complex128)
        self._update_poles()

    # ─────────────────────────────── состояние

    def _update_poles(self) -> None:
        self.p = np.exp((-self.alphas + 2j * np.pi * self.freqs) / self.fs)

    def retune(self, freqs: np.ndarray, alphas: np.ndarray | None = None) -> None:
        """Перестроить моды, сохранив энергию (глиссандо, смена прижима)."""
        self.freqs = np.asarray(freqs, dtype=float)
        if alphas is not None:
            self.alphas = np.asarray(alphas, dtype=float)
        self._update_poles()

    def reset(self) -> None:
        self.z[:] = 0.0

    def excite_displacement(self, amplitudes: np.ndarray) -> None:
        """Начальное смещение без начальной скорости (щипок, удар).

        z0 = i*A даёт q[k] = Im(p^k * i*A) = A * r^k * cos(theta*k).
        """
        self.z[:] = 1j * np.asarray(amplitudes, dtype=float)

    def add_drive(self, drive: np.ndarray) -> None:
        """Импульс силы в модальных координатах (точка подключения смычка)."""
        self.z += drive

    # ─────────────────────────────── прогон

    def displacement(self) -> np.ndarray:
        return self.z.imag

    def step(self) -> None:
        self.z *= self.p

    def render(self, n_samples: int, weights: np.ndarray) -> np.ndarray:
        """Свободный прогон: выход = сумма мод с заданными весами съёма."""
        out = np.empty(n_samples, dtype=np.float64)
        z = self.z
        p = self.p
        w = np.asarray(weights, dtype=float)
        for i in range(n_samples):
            out[i] = float(np.dot(z.imag, w))
            z *= p
        self.z = z
        return out
