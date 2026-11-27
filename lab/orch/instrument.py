"""Инструмент целиком: струны + подставка + корпус как ОДНА связанная система.

Ключевое решение M2. Струны не подключаются к корпусу петлёй обратной связи во
времени — вся конструкция собирается в одну задачу на собственные значения и
решается один раз при компиляции. Отсюда:

  • волчья нота получается сама: когда собственная частота струны подходит к
    сильному резонансу корпуса, две моды гибридизуются, расщепляются по частоте
    и обмениваются энергией — фундаментальная гармоника начинает затухать
    заметно быстрее и биться;
  • симпатический резонанс открытых струн получается сам: все струны сидят на
    общей подставке, значит в собственных модах они перемешаны;
  • устойчивость гарантирована: нет петли, нет и самовозбуждения.

Связь струны с подставкой сделана методом связующей моды (Крейг–Бэмптон):
    u(x) = sum_n q_n sin(n pi x / L) + y_br * (x / L)
Второе слагаемое — квазистатическая форма, следящая за подставкой. В потенциальной
энергии перекрёстных членов не возникает (интеграл от cos по периоду нулевой),
связь чисто инерционная — это классический результат, и он же объясняет, почему
подвижность подставки влияет на струну сильнее всего вблизи резонансов.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from . import physics
from .body import BodyCompiler, BodySpec
from .resonator import ModalBank
from .string import StringSpec


@dataclass
class CompiledInstrument:
    """Скомпилированный инструмент: моды, из которых строится модальный банк."""

    freqs: np.ndarray
    alphas: np.ndarray
    vectors: np.ndarray  # (n_dof, n_modes), M-ортонормированы
    mass: np.ndarray  # матрица масс системы
    idx: dict
    string_slices: list[slice]
    specs: list[StringSpec]
    n_string_modes: int

    # ── выходы

    def radiation_weights(self) -> np.ndarray:
        """Вес съёма: объёмное смещение корпуса — монопольное излучение.

        Возвращает вклад каждой МОДЫ в объёмное смещение. Давление в дальнем
        поле пропорционально второй производной, поэтому при рендере спектр
        получает наклон +12 дБ/окт — это учитывается в `render`.
        """
        vol = np.zeros(self.vectors.shape[0])
        body_vol = self.idx["volume"]
        vol[-len(body_vol) :] = body_vol
        return self.vectors.T @ vol

    def bridge_weights(self) -> np.ndarray:
        """Вес съёма в точке опоры струн — то, что меряют молотком по подставке."""
        sel = np.zeros(self.vectors.shape[0])
        sel[self._body_offset() + self.idx["bridge"]] = 1.0
        return self.vectors.T @ sel

    def _body_offset(self) -> int:
        return self.n_string_modes * len(self.specs)

    # ── возбуждение

    def pluck_state(self, string: int, beta: float, width: float, nail: float = 0.0) -> np.ndarray:
        """Начальные амплитуды связанных мод при щипке одной струны.

        Щипок задаётся в физических координатах, а потом проецируется на
        связанные моды: a_k = phi_k^T M x0. Поэтому энергия сразу распределяется
        по корпусу и остальным струнам так, как диктует связь.
        """
        spec = self.specs[string]
        n = np.arange(1, self.n_string_modes + 1, dtype=float)
        amp = physics.pluck_modal_amplitudes(n, beta, width / spec.length, nail)

        x0 = np.zeros(self.vectors.shape[0])
        x0[self.string_slices[string]] = amp
        return self.vectors.T @ (self.mass @ x0)

    def contact_shape(self, string: int, beta: float, width: float = 0.0) -> np.ndarray:
        """Смещение каждой СВЯЗАННОЙ моды в точке контакта на струне.

        Это точка подключения смычка. Ширина ленты волоса усредняет форму моды
        по пятну контакта, поэтому широкий смычок физически не может возбудить
        моды с длиной волны меньше ленты — отдельного фильтра для этого не нужно.
        """
        spec = self.specs[string]
        n = np.arange(1, self.n_string_modes + 1, dtype=float)
        k = n * math.pi
        phi = np.sin(k * beta)
        if width > 0.0:
            phi = phi * np.sinc(k * (width / spec.length) / (2.0 * math.pi))
        return phi @ self.vectors[self.string_slices[string]]

    def string_energy_fraction(self, string: int) -> np.ndarray:
        """Доля энергии каждой связанной моды, сидящая в заданной струне."""
        sl = self.string_slices[string]
        kin = self.vectors**2 * np.diag(self.mass)[:, None]
        return kin[sl].sum(axis=0) / np.maximum(kin.sum(axis=0), 1e-300)

    # ── рендер

    def bank(self, fs: float) -> ModalBank:
        keep = self.freqs < 0.45 * fs
        return ModalBank(self.freqs[keep], self.alphas[keep], fs), keep

    def render_pluck(
        self,
        fs: float,
        n_samples: int,
        string: int = 0,
        beta: float = 0.12,
        width: float = 0.018,
        pickup: str = "radiation",
    ) -> np.ndarray:
        bank, keep = self.bank(fs)
        amps = self.pluck_state(string, beta, width)[keep]
        w = (self.radiation_weights() if pickup == "radiation" else self.bridge_weights())[keep]
        bank.excite_displacement(amps)
        out = bank.render(n_samples, w)
        if pickup == "radiation":
            # монопольное излучение: давление ~ вторая производная объёма
            out = np.gradient(np.gradient(out)) * fs * fs
        return out


class InstrumentCompiler:
    def __init__(
        self,
        strings: list[StringSpec],
        body: BodySpec,
        n_string_modes: int = 60,
        f_max: float = 4000.0,
    ) -> None:
        self.strings = strings
        self.body_compiler = BodyCompiler(body)
        self.n_string_modes = n_string_modes
        self.f_max = f_max

    def compile(
        self,
        tunings: list[float] | None = None,
        couple_bridge: bool = True,
        couple_air: bool = True,
        couple_post: bool = True,
    ) -> CompiledInstrument:
        """Собрать и решить систему.

        `couple_bridge=False` разрывает связь струн с корпусом — контрольный
        режим для тестов: без него волчьей ноты быть не должно.
        """
        m_body, k_body, idx = self.body_compiler.assemble(couple_air, couple_post)
        n_body = idx["n"]
        i_br_body = idx["bridge"]

        ns = self.n_string_modes
        n_str = len(self.strings)
        n = ns * n_str + n_body
        off = ns * n_str
        i_br = off + i_br_body

        m = np.zeros((n, n))
        k = np.zeros((n, n))
        m[off:, off:] = m_body
        k[off:, off:] = k_body

        slices = []
        string_tension_k = 0.0
        for s_i, spec in enumerate(self.strings):
            f0 = tunings[s_i] if tunings else spec.f0
            sl = slice(s_i * ns, (s_i + 1) * ns)
            slices.append(sl)

            nn = np.arange(1, ns + 1, dtype=float)
            freqs = physics.partial_freqs(f0, spec.B, nn)
            omega = 2.0 * math.pi * freqs
            mu_l = spec.mu * spec.length

            # диагональ струны в её собственных модальных координатах
            m[sl, sl] = np.diag(np.full(ns, mu_l / 2.0))
            k[sl, sl] = np.diag((mu_l / 2.0) * omega**2)

            if couple_bridge:
                # инерционная связь с квазистатической формой x/L
                cross = mu_l * ((-1.0) ** (nn + 1)) / (nn * math.pi)
                m[sl, i_br] += cross
                m[i_br, sl] += cross
                m[i_br, i_br] += mu_l / 3.0
                k[i_br, i_br] += spec.tension / spec.length
                string_tension_k += spec.tension / spec.length

        m = 0.5 * (m + m.T)
        k = 0.5 * (k + k.T)

        evals, evecs = linalg.eigh(k, m)
        evals = np.maximum(evals, 0.0)
        freqs = np.sqrt(evals) / (2.0 * math.pi)

        keep = freqs < self.f_max
        freqs = freqs[keep]
        evecs = evecs[:, keep]
        alphas = self._modal_damping(
            evecs, k, freqs, slices, off, idx, string_tension_k
        )

        return CompiledInstrument(
            freqs=freqs,
            alphas=alphas,
            vectors=evecs,
            mass=m,
            idx=idx,
            string_slices=slices,
            specs=self.strings,
            n_string_modes=ns,
        )

    def _modal_damping(
        self, evecs, k, freqs, slices, off, idx, string_tension_k: float = 0.0
    ) -> np.ndarray:
        """Потери связанной моды — средневзвешенное по потенциальной энергии.

        Каждая подсистема приносит свой коэффициент потерь eta; мода, сидящая
        наполовину в струне и наполовину в деке, получает среднее. Отсюда и
        берётся резкий рост затухания струны на волчьей ноте: мода уходит
        энергией в корпус, а у корпуса потери на порядок выше.
        """
        spec = self.body_compiler.spec
        k_diag = np.diag(k)

        e_strings = []
        e_str_sum = np.zeros(len(freqs))
        for sl in slices:
            es = np.sum((evecs[sl] ** 2) * k_diag[sl, None], axis=0)
            e_strings.append(es)
            e_str_sum += es

        body_vecs = evecs[off:]
        nt, nb = idx["n_top"], idx["n_back"]
        qt = idx["st"] * (idx["ut"].T @ body_vecs[:nt])
        qb = idx["sb"] * (idx["ub"].T @ body_vecs[nt : nt + nb])
        e_top = np.sum((idx["wt"][:, None] * qt) ** 2, axis=0)
        e_back = np.sum((idx["wb"][:, None] * qb) ** 2, axis=0)
        e_air = idx["k_air"] * (idx["vol_coupled"] @ body_vecs) ** 2
        e_post = idx["post_k"] * (idx["gap"] @ body_vecs) ** 2
        e_br = idx["br_k"] * (idx["rel"] @ body_vecs) ** 2 + (
            string_tension_k * (body_vecs[idx["bridge"]] ** 2)
        )

        total = np.maximum(
            e_str_sum + e_top + e_back + e_air + e_post + e_br, 1e-300
        )

        eta = np.zeros(len(freqs))
        for s_i, es in enumerate(e_strings):
            st = self.strings[s_i]
            alpha_n = physics.alpha(np.maximum(freqs, 1.0), st.damp_air, st.damp_int)
            eta_string = alpha_n / (math.pi * np.maximum(freqs, 1.0))
            eta += (es / total) * eta_string

        eta_box = 0.011
        eta_shear = 0.022 * (freqs / 1000.0)
        eta_top = spec.top.material.loss_factor(freqs) + eta_box + eta_shear
        eta_back = spec.back.material.loss_factor(freqs) + eta_box + eta_shear
        eta += ((e_top + 0.5 * e_post) / total) * eta_top
        eta += ((e_back + 0.5 * e_post) / total) * eta_back
        eta += (e_air / total) * 0.032
        eta += (e_br / total) * (0.095 + 1.5 * eta_shear)

        return math.pi * freqs * eta
