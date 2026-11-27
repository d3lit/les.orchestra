"""Волноводная струна для смычка — вторая половина гибрида (M3).

Почему для arco нужен именно волновод, а не модальный банк: в петле обратной
связи стоит ЧИСТАЯ ЗАДЕРЖКА. Угол Гельмгольца уходит от смычка, отражается от
подставки и возвращается ровно через период — его приход и запускает следующий
срыв. Модальная сумма содержит эту задержку неявно, но при усечении ряда край
банка звенит и дробит фазу скольжения (docs/DECISIONS.md #4, #5).

Второе преимущество здесь решающее: проводимость в точке смычка равна ровно
1/(2Z) по построению, без усечения и без поправок. Именно её модальная схема
не могла набрать.

Схема:

    гайка |<--- участок A, (1-beta)L --->| смычок |<--- участок B, beta L --->| подставка

`beta` отсчитывается ОТ ПОДСТАВКИ: beta = 0.04 это sul ponticello, 0.18 — sul tasto.

Четыре линии задержки: по две бегущие волны на участок. Стыки:
  • смычок    — нелинейный, решается тем же `Bow._friction_force`, что и раньше;
  • подставка — линейный стык со связанным корпусом, решается алгебраически;
  • гайка     — почти жёсткое отражение с фильтром потерь.

Инармоничность волновод передаёт плохо (это и была причина отказа от него в M1),
но под смычком её нет: нелинейность трения фазирует обертоны в точно
гармонический ряд. Для пиццикато остаётся модальная струна.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .string import StringSpec

# Жёсткость ленты как одной пружины, Н/м. Обратный Эйлер даёт добавку к
# проводимости Y_h = 1/(k dt) ≈ 0.019 при 48 кГц — мягче струны (Y ≈ 0.14),
# но не настолько, чтобы доля прилипания уехала с 1 − beta. На точке это
# ускоряет захват Гельмгольца примерно вдвое по lock_time.
HAIR_STIFFNESS = 2.5e6


def hair_load(v_bow: float, v_free: float, z: float, k: float, dt: float, y: float) -> tuple[float, float]:
    """Прямая нагрузки Фридлендера с безынерционной пружиной волоса.

    Стержень смычка идёт со скоростью v_bow, волос тянется на z, f = k z.
    Обратный Эйлер: v_rel = (v_bow - v_free + z/dt) - f (Y + 1/(k dt)).
    k <= 0 — волос жёсткий, как раньше.
    """
    if k <= 0.0:
        return v_bow - v_free, y
    return v_bow - v_free + z / dt, y + 1.0 / (k * dt)


class DelayLine:
    """Линия задержки с дробным считыванием (интерполяция Лагранжа 3-го порядка).

    Лагранж, а не всепропускающий: при плавном изменении длины (глиссандо,
    смена позиции смычка) всепропускающий даёт переходные выбросы.
    """

    def __init__(self, max_delay: float) -> None:
        self.n = int(math.ceil(max_delay)) + 8
        self.buf = np.zeros(self.n, dtype=np.float64)
        self.w = 0

    def push(self, x: float) -> None:
        self.w += 1
        if self.w >= self.n:
            self.w = 0
        self.buf[self.w] = x

    def read(self, delay: float) -> float:
        base = int(math.floor(delay)) - 1
        d = delay - base
        h0 = -(d - 1.0) * (d - 2.0) * (d - 3.0) / 6.0
        h1 = d * (d - 2.0) * (d - 3.0) / 2.0
        h2 = -d * (d - 1.0) * (d - 3.0) / 2.0
        h3 = d * (d - 1.0) * (d - 2.0) / 6.0
        n, b, w = self.n, self.buf, self.w
        return (
            h0 * b[(w - base) % n]
            + h1 * b[(w - base - 1) % n]
            + h2 * b[(w - base - 2) % n]
            + h3 * b[(w - base - 3) % n]
        )

    def reset(self) -> None:
        self.buf[:] = 0.0


class LoopLoss:
    """Потери за один обход петли — линейно-фазовый КИХ по всей полосе.

    Однополюсного фильтра здесь категорически НЕ ХВАТАЕТ, и это стоило вехи:
    у басовой струны петлевое усиление падает с 0.993 на основном тоне до 0.33
    на 4 кГц и практически до нуля на 20 кГц. Однополюсный, подогнанный по двум
    низким точкам, даёт на Найквисте 0.98 — то есть верх в петле не умирает
    вовсе, скорость в точке смычка дребезжит на метры в секунду, и единая фаза
    скольжения рассыпается на десятки микросрывов.

    КИХ повторяет exp(-alpha(f)/f0) по всей полосе. Его групповая задержка
    (N-1)/2 вычитается из длины линии, иначе строй уедет.

    Порядок — компромисс, и его нельзя занижать. При 65 отводах усиление на
    основном тоне выходит 0.903 вместо 0.993: струна теряет за обход вдесятеро
    больше положенного. При 257 ошибка падает до 0.6 %. Но задержка (N-1)/2
    съедает саму петлю, а у верхних струн период всего несколько сотен
    отсчётов, поэтому порядок подбирается под период — см. `taps_for_loop`.
    """

    def __init__(
        self,
        fs: float,
        f0: float,
        damp_air: float,
        damp_int: float,
        numtaps: int = 257,
        q_floor: float | None = None,
    ) -> None:
        from scipy import signal

        from . import physics

        if numtaps % 2 == 0:
            numtaps += 1
        grid = np.linspace(0.0, fs / 2.0, 2048)
        norm_f = grid / (fs / 2.0)
        target = physics.loop_gain(grid, f0, damp_air, damp_int, q_floor)
        target = np.clip(target, 0.0, 0.9995)
        target[-1] = 0.0

        c = (numtaps - 1) // 2
        m = np.arange(1, c + 1, dtype=np.float64)
        cos_grid = np.cos(np.pi * np.outer(norm_f[:-1], m))

        corr = target.copy()
        taps = signal.firwin2(numtaps, norm_f, corr, window="hamming")
        for _ in range(2):
            h0 = taps[c] + 2.0 * (cos_grid @ taps[c + 1 :])
            corr[:-1] = np.clip(corr[:-1] + (target[:-1] - h0), 0.0, 0.9999)
            corr[-1] = 0.0
            taps = signal.firwin2(numtaps, norm_f, corr, window="hamming")

        chk_x = np.linspace(0.0, 1.0, 4096)
        chk_h = taps[c] + 2.0 * (np.cos(np.pi * np.outer(chk_x, m)) @ taps[c + 1 :])
        peak = float(np.max(np.abs(chk_h)))
        if peak >= 0.9999:  # петля обязана быть пассивной
            taps = taps * (0.9995 / peak)
        self.taps = taps

        self.delay = (numtaps - 1) / 2.0
        self._n = numtaps
        self._hist = np.zeros(2 * numtaps)
        self._p = numtaps - 1

    def __call__(self, x: float) -> float:
        p = self._p - 1
        if p < 0:
            p = self._n - 1
        self._p = p
        self._hist[p] = x
        self._hist[p + self._n] = x
        return float(np.dot(self.taps, self._hist[p : p + self._n]))

    def reset(self) -> None:
        self._hist[:] = 0.0


def taps_for_loop(round_trip: float, max_share: float = 0.22, cap: int = 513) -> int:
    """Сколько отводов взять под фильтр потерь при данном периоде петли."""
    budget = int(max_share * round_trip)
    n = min(2 * budget + 1, cap)
    n = max(n, 33)
    return n if n % 2 else n - 1


@dataclass
class BridgeTermination:
    """Стык струны с корпусом.

    `admittance` — мгновенная проводимость корпуса в точке опоры струн, м/с на Н.
    Ноль даёт жёсткую подставку (коэффициент отражения −1) — режим для проверок.
    """

    admittance: float = 0.0

    def reflect(self, v_in: float, z_string: float, v_body_free: float = 0.0) -> float:
        """Отражённая волна скорости.

        Непрерывность скорости:  v_подставки = v_in + v_out
        Сила от струны на корпус: f = Z (v_in − v_out)
        Корпус:                   v_подставки = v_body_free + Y f
        Отсюда одна строчка ниже. При Y = 0 получается v_out = −v_in.
        """
        yz = self.admittance * z_string
        return (v_body_free + v_in * (yz - 1.0)) / (1.0 + yz)


class BowedWaveguide:
    """Струна между гайкой и подставкой со смычком в точке beta от подставки."""

    def __init__(
        self,
        spec: StringSpec,
        fs: float,
        beta: float = 0.075,
        bridge: BridgeTermination | None = None,
        torsion: bool = True,
    ) -> None:
        self.spec = spec
        self.fs = float(fs)
        self.z_string = math.sqrt(spec.tension * spec.mu)
        #: Поперечная проводимость — ровно 1/(2Z), без усечения и поправок.
        self.admittance = 1.0 / (2.0 * self.z_string)
        self.bridge = bridge or BridgeTermination()

        self._round_trip = self.fs / spec.f0
        self.set_position(beta)

        half = self._round_trip / 2.0
        self.a_right = DelayLine(half)
        self.a_left = DelayLine(half)
        self.b_right = DelayLine(half)
        self.b_left = DelayLine(half)

        self.loss = LoopLoss(
            self.fs,
            spec.f0,
            spec.damp_air,
            spec.damp_int,
            numtaps=taps_for_loop(self._round_trip),
            q_floor=spec.q_floor,
        )
        self.set_position(beta)  # пересчёт длин с учётом задержки фильтра

        # Кручение: сила трения не только тянет струну вбок, но и крутит её.
        # Даёт демпфер прямо в точке контакта и ускоряет захват Гельмгольца.
        self.torsion = (
            TorsionalLine(spec, fs, self.beta)
            if torsion and spec.radius and spec.shear_modulus
            else None
        )
        #: Проводимость, которую видит РЕШАТЕЛЬ ТРЕНИЯ: поверхность струны
        #: движется и поперечно, и от кручения, поэтому ветви складываются.
        self.contact_admittance = self.admittance + (
            self.torsion.admittance if self.torsion else 0.0
        )

    def set_position(self, beta: float) -> None:
        """beta отсчитывается от подставки.

        Задержка фильтра потерь вычитается ТОЛЬКО из участка у гайки, где сам
        фильтр и стоит. Делить по beta остаток нельзя: путь смычок→подставка
        физический, фильтра на нём нет, и если отнять задержку до деления,
        эффективная позиция смычка станет beta*(1 − задержка/период).

        Это ошибка со следствием: длительность фазы скольжения равна 2*len_b,
        поэтому доля прилипания уезжает с 1 − beta на 1 − beta*(1 − задержка/период).
        При коротком фильтре это 2–3 % и прячется под допуском, при длинном —
        22 % и видно сразу.
        """
        self.beta = float(np.clip(beta, 0.01, 0.45))
        filt = getattr(self, "loss", None)
        extra = filt.delay if filt is not None else 0.0
        n_hair = getattr(self, "_hair_n", 1)
        shrink = n_hair / 2.0 if n_hair > 1 else 0.0
        self.len_b = max(self.beta * self._round_trip / 2.0 - shrink, 2.0)
        self.len_a = max((self._round_trip - extra) / 2.0 - 2.0 * shrink - self.len_b, 2.0)

    def set_frequency(self, f0: float) -> None:
        self._round_trip = self.fs / f0
        self.set_position(self.beta)

    def reset(self) -> None:
        for line in (self.a_right, self.a_left, self.b_right, self.b_left):
            line.reset()
        self.loss.reset()
        if self.torsion is not None:
            self.torsion.reset()

    # ─────────────────────────────── один отсчёт

    def free_velocity(self) -> tuple[float, float, float]:
        """Скорость ПОВЕРХНОСТИ струны в точке смычка без приложенной силы.

        Возвращает (полная свободная скорость, волна от гайки, волна от подставки).
        Торсионный вклад входит в первую компоненту, а свои волны хранит сам.
        """
        v_a = self.a_right.read(self.len_a)  # пришла от гайки
        v_b = self.b_left.read(self.len_b)  # пришла от подставки
        if self.torsion is None:
            return v_a + v_b, v_a, v_b
        v_t, self._t_a, self._t_b = self.torsion.free_velocity()
        return v_a + v_b + v_t, v_a, v_b

    def step(self, bow_force: float, v_a: float, v_b: float, v_body_free: float = 0.0) -> float:
        """Продвинуть на отсчёт с уже найденной силой смычка. Возвращает силу на подставке."""
        half = bow_force * self.admittance
        self.b_right.push(v_a + half)
        self.a_left.push(v_b + half)
        if self.torsion is not None:
            self.torsion.step(bow_force, self._t_a, self._t_b)

        v_in = self.b_right.read(self.len_b)
        v_out = self.bridge.reflect(v_in, self.z_string, v_body_free)
        self.b_left.push(v_out)

        v_nut_in = self.a_left.read(self.len_a)
        self.a_right.push(-self.loss(v_nut_in))

        return self.z_string * (v_in - v_out)


class BowedString:
    """Смычок на волноводной струне — рабочая связка M3.

    Собирает вместе решатель трения из `bow.py` и волновод. Корпус
    подключается через `BridgeTermination.admittance`; при нулевой проводимости
    подставка жёсткая — это режим для проверок физики струны.
    """

    def __init__(self, spec: StringSpec, fs: float, gesture, bridge: BridgeTermination | None = None, stiffness: float | None = None):
        self.wg = BowedWaveguide(spec, fs, beta=gesture.beta, bridge=bridge)
        self.gesture = gesture
        self.fs = float(fs)
        self.spec = spec
        self.stiffness = HAIR_STIFFNESS if stiffness is None else float(stiffness)

    @property
    def admittance(self) -> float:
        return self.wg.admittance

    def render(self, n_samples: int, force=None, velocity=None) -> np.ndarray:
        """Провести смычком. Возвращает силу на подставке.

        Попутно заполняет `contact_slip` и `contact_force` — те же поля, что у
        модального смычка, поэтому вся диагностика из `bow.py` работает как есть.
        """
        from .bow import solve_friction

        g = self.gesture
        fn = np.full(n_samples, g.force) if force is None else np.asarray(force, dtype=float)
        if fn.ndim == 0:
            fn = np.full(n_samples, float(fn))
        vb = np.full(n_samples, g.velocity) if velocity is None else np.asarray(velocity, dtype=float)
        if vb.ndim == 0:
            vb = np.full(n_samples, float(vb))

        out = np.empty(n_samples)
        self.contact_slip = np.empty(n_samples)
        self.contact_force = np.empty(n_samples)

        wg = self.wg
        y = wg.contact_admittance
        rosin = g.rosin
        prev = 0.0
        k = self.stiffness
        dt = 1.0 / self.fs
        z = 0.0
        for i in range(n_samples):
            # ПЕРВОЕ значение — полная свободная скорость ПОВЕРХНОСТИ, вместе с
            # торсионным вкладом. Складывать только v_a + v_b нельзя: тогда
            # кручение получает силу, но его возвратные волны решатель не видит.
            v_free, v_a, v_b = wg.free_velocity()
            dv, y_eff = hair_load(vb[i], v_free, z, k, dt, y)
            f, v_rel, _ = solve_friction(dv, fn[i], y_eff, rosin, prev)
            prev = v_rel
            if k > 0.0:
                z = f / k
            self.contact_slip[i] = v_rel
            self.contact_force[i] = f
            out[i] = wg.step(f, v_a, v_b)
        return out


def stick_fraction(slip: np.ndarray, skip: float = 0.5) -> float:
    """Доля времени в прилипании. При движении Гельмгольца равна 1 − beta."""
    s = slip[int(skip * len(slip)) :]
    return float(np.mean(np.abs(s) < 1e-12))


def periodicity(slip: np.ndarray, fs: float, skip: float = 0.5) -> tuple[float, float]:
    """Частота и коэффициент автокорреляции движения — устойчивы к микросрывам."""
    s = slip[int(skip * len(slip)) :]
    seg = s - s.mean()
    ac = np.correlate(seg, seg, "full")[len(seg) - 1 :]
    if ac[0] <= 0:
        return float("nan"), 0.0
    ac = ac / ac[0]
    lo, hi = int(fs / 400), int(fs / 20)
    lag = lo + int(np.argmax(ac[lo:hi]))
    return fs / lag, float(ac[lag])


class ModalBodyTermination:
    """Подставка, нагруженная скомпилированным корпусом M2.

    Стык решается алгебраически, ровно как контакт смычка: у корпуса есть
    мгновенная проводимость (прямой проход) и свободная скорость. Волновод и
    корпус обмениваются на каждом отсчёте, без задержки и без петли —
    поэтому волчья нота получается и под смычком тоже.

        v_подставки = v_in + v_out          (струна)
        f = Z (v_in − v_out)                 (сила струны на корпус)
        v_подставки = v_free + Y f           (корпус)
    """

    def __init__(self, body_modes, fs: float) -> None:
        from .resonator import ModalBank

        fs = float(fs)
        keep = body_modes.freqs < 0.45 * fs
        self.bank = ModalBank(body_modes.freqs[keep], body_modes.alphas[keep], fs)
        self.fs = fs

        psi = body_modes.bridge_amp[keep]
        omega = 2.0 * math.pi * self.bank.freqs
        theta = omega / fs
        self.psi_omega = psi * omega
        self.drive_re = psi * np.sin(theta) / omega**2
        self.drive_im = psi * (1.0 - np.cos(theta)) / omega**2
        self.admittance = float(np.dot(self.psi_omega, self.drive_re))

        # Монопольное излучение: объёмное смещение корпуса.
        self.radiation = body_modes.volume_weight[keep] if hasattr(body_modes, "volume_weight") else psi

    def advance(self) -> float:
        """Свободный ход корпуса на отсчёт. Возвращает скорость подставки без силы."""
        self.bank.z *= self.bank.p
        return float(np.dot(self.psi_omega, self.bank.z.real))

    def reflect(self, v_in: float, z_string: float, v_body_free: float = 0.0) -> float:
        yz = self.admittance * z_string
        return (v_body_free + v_in * (yz - 1.0)) / (1.0 + yz)

    def drive(self, force: float) -> None:
        self.bank.z.real += self.drive_re * force
        self.bank.z.imag += self.drive_im * force

    def output(self) -> float:
        """Объёмное смещение корпуса — монопольная составляющая излучения."""
        return float(np.dot(self.radiation, self.bank.z.imag))

    def bridge_velocity(self) -> float:
        """Скорость подставки — прямое излучение дек выше ka = 1."""
        return float(np.dot(self.psi_omega, self.bank.z.real))


class BowedInstrument:
    """Смычок + волноводная струна + модальный корпус — полная связка arco."""

    def __init__(self, spec: StringSpec, body_modes, fs: float, gesture, body_area: float | None = None) -> None:
        self.fs = float(fs)
        self.spec = spec
        self.gesture = gesture
        self.body = ModalBodyTermination(body_modes, fs)
        self.wg = BowedWaveguide(spec, fs, beta=gesture.beta, bridge=self.body)

        from .body import Radiation

        self.radiation = Radiation(fs, body_area) if body_area else None

    def render(self, n_samples: int, force=None, velocity=None, pickup: str = "body") -> np.ndarray:
        from .bow import solve_friction

        g = self.gesture
        fn = np.full(n_samples, g.force) if force is None else np.asarray(force, dtype=float)
        if fn.ndim == 0:
            fn = np.full(n_samples, float(fn))
        vb = np.full(n_samples, g.velocity) if velocity is None else np.asarray(velocity, dtype=float)
        if vb.ndim == 0:
            vb = np.full(n_samples, float(vb))

        out = np.empty(n_samples)
        bridge_v = np.empty(n_samples)
        self.contact_slip = np.empty(n_samples)
        self.contact_force = np.empty(n_samples)
        self.bridge_force = np.empty(n_samples)

        wg = self.wg
        body = self.body
        y = wg.contact_admittance
        rosin = g.rosin
        prev = 0.0
        k = HAIR_STIFFNESS
        dt = 1.0 / self.fs
        z = 0.0

        for i in range(n_samples):
            v_body_free = body.advance()
            # ПЕРВОЕ значение — полная свободная скорость ПОВЕРХНОСТИ, вместе с
            # торсионным вкладом. Складывать только v_a + v_b нельзя: тогда
            # кручение получает силу, но его возвратные волны решатель не видит.
            v_free, v_a, v_b = wg.free_velocity()
            dv, y_eff = hair_load(vb[i], v_free, z, k, dt, y)
            f, v_rel, _ = solve_friction(dv, fn[i], y_eff, rosin, prev)
            prev = v_rel
            if k > 0.0:
                z = f / k
            self.contact_slip[i] = v_rel
            self.contact_force[i] = f
            f_bridge = wg.step(f, v_a, v_b, v_body_free)
            body.drive(f_bridge)
            self.bridge_force[i] = f_bridge
            bridge_v[i] = body.bridge_velocity()
            out[i] = body.output() if pickup == "body" else f_bridge

        self.body_volume = out.copy()
        self.bridge_velocity = bridge_v
        if pickup == "body":
            if self.radiation is not None:
                out = self.radiation.process(out, bridge_v)
            else:
                out = np.gradient(np.gradient(out)) * self.fs * self.fs
        return out


class WideBow:
    """Взаимное (пассивное) распределённое пятно смычка конечной ширины.

    N точек задержки с симметричным окном w_i ~ sin(pi*(i+1)/(N+1)).
    Чистые линии задержки без внутренней паразитной обратной связи.
    """

    def __init__(
        self,
        n_points: int,
        admittance: float,
        fs: float,
        stiffness: float = HAIR_STIFFNESS,
    ) -> None:
        self.n = max(1, int(n_points))
        idx = np.arange(1, self.n + 1, dtype=np.float64)
        w = np.sin(math.pi * idx / (self.n + 1.0))
        self.w = w / float(np.sum(w))
        self.w2 = float(np.sum(self.w * self.w))
        self.y = admittance
        self.push_gain = admittance  # доля, уходящая в поперечную петлю
        self.fs = float(fs)
        self.k = float(stiffness)
        self.r = np.zeros(self.n)
        self.l = np.zeros(self.n)
        self.p_hist = np.zeros(self.n)
        self.v_rel = np.zeros(self.n)
        self.force = np.zeros(self.n)
        self.z = 0.0

    def reset(self) -> None:
        self.r[:] = 0.0
        self.l[:] = 0.0
        self.p_hist[:] = 0.0
        self.v_rel[:] = 0.0
        self.force[:] = 0.0
        self.z = 0.0

    def step(self, v_from_nut: float, v_from_bridge: float, v_bow: float, force_n: float, rosin):
        """Один отсчёт. Возвращает (волна к подставке, волна к гайке, полная сила)."""
        from .bow import solve_friction

        n = self.n
        if n > 1:
            self.r[1:] = self.r[:-1]
            self.l[:-1] = self.l[1:]
            self.p_hist[1:] = self.p_hist[:-1]
        self.r[0] = v_from_nut
        self.l[n - 1] = v_from_bridge

        v_free = float(np.dot(self.w, self.r + self.l))
        dt = 1.0 / self.fs
        if self.k <= 0.0:
            dv = v_bow - v_free
            y_eff = self.y
        else:
            dv = v_bow - v_free + self.z / dt
            y_eff = self.y + 1.0 / (self.k * dt)

        total, vr, _ = solve_friction(dv, force_n, y_eff, rosin, float(self.v_rel[0]))
        self.v_rel[:] = vr
        if self.k > 0.0:
            self.z = total / self.k

        self.force[:] = total * self.w
        self.p_hist[0] = total * self.push_gain
        push_smooth = float(np.dot(self.w, self.p_hist))

        to_bridge = float(self.r[n - 1]) + push_smooth
        to_nut = float(self.l[0]) + push_smooth
        return to_bridge, to_nut, total

def _attach_wide_bow(wg: BowedWaveguide, spec: StringSpec, fs: float, width: float, stiffness: float) -> WideBow:
    """Пятно на волноводе: N точек и укорочение участков, чтобы строй не уехал.

    У одной точки задержки пятна нет — длины не трогаем, иначе N=1 разъедется
    с точечным смычком на пол-отсчёта с каждой стороны.
    """
    c = math.sqrt(spec.tension / spec.mu)
    n = max(1, int(round(width / c * fs))) if width > 0.0 else 1
    wg._hair_n = n
    wg.set_position(wg.beta)
    patch = WideBow(n, wg.contact_admittance, fs, stiffness=stiffness)
    patch.push_gain = wg.admittance
    return patch


class WideBowedString:
    """Лента волоса на волноводной струне, без корпуса.

    Нужна, чтобы кинематику Гельмгольца на той же ленте, что играет плагин,
    мерить без компиляции мод дек (docs/DECISIONS.md #20).
    """

    def __init__(
        self,
        spec: StringSpec,
        fs: float,
        gesture,
        bridge: BridgeTermination | None = None,
        stiffness: float | None = None,
    ) -> None:
        self.fs = float(fs)
        self.spec = spec
        self.gesture = gesture
        self.stiffness = HAIR_STIFFNESS if stiffness is None else float(stiffness)
        self.wg = BowedWaveguide(spec, fs, beta=gesture.beta, bridge=bridge)
        self.bow_patch = _attach_wide_bow(self.wg, spec, fs, gesture.width, self.stiffness)

    def render(self, n_samples: int, force=None, velocity=None) -> np.ndarray:
        g = self.gesture
        fn = np.full(n_samples, g.force) if force is None else np.asarray(force, dtype=float)
        if fn.ndim == 0:
            fn = np.full(n_samples, float(fn))
        vb = np.full(n_samples, g.velocity) if velocity is None else np.asarray(velocity, dtype=float)
        if vb.ndim == 0:
            vb = np.full(n_samples, float(vb))

        out = np.empty(n_samples)
        self.contact_slip = np.empty(n_samples)
        self.contact_force = np.empty(n_samples)
        self.contact_stick = np.empty(n_samples)

        wg = self.wg
        patch = self.bow_patch
        for i in range(n_samples):
            v_a = wg.a_right.read(wg.len_a)
            v_b = wg.b_left.read(wg.len_b)
            v_t = wg.torsion.free_velocity()[0] if wg.torsion is not None else 0.0
            to_bridge, to_nut, total_f = patch.step(v_a, v_b + v_t, vb[i], fn[i], g.rosin)
            self.contact_stick[i] = float(np.mean(np.abs(patch.v_rel) < 1e-12))
            self.contact_slip[i] = float(np.mean(patch.v_rel))
            self.contact_force[i] = total_f
            wg.b_right.push(to_bridge - v_t)
            wg.a_left.push(to_nut)
            if wg.torsion is not None:
                wg.torsion.step(total_f, wg.torsion._t_a, wg.torsion._t_b)
            v_in = wg.b_right.read(wg.len_b)
            v_out = wg.bridge.reflect(v_in, wg.z_string)
            wg.b_left.push(v_out)
            wg.a_right.push(-wg.loss(wg.a_left.read(wg.len_a)))
            out[i] = wg.z_string * (v_in - v_out)
        return out


class WideBowedInstrument:
    """Смычок конечной ширины + волновод + модальный корпус."""

    def __init__(self, spec: StringSpec, body_modes, fs: float, gesture, body_area=None) -> None:
        self.fs = float(fs)
        self.spec = spec
        self.gesture = gesture
        self.body = ModalBodyTermination(body_modes, fs)

        self.wg = BowedWaveguide(spec, fs, beta=gesture.beta, bridge=self.body)
        self.bow_patch = _attach_wide_bow(self.wg, spec, fs, gesture.width, HAIR_STIFFNESS)
        self.n_points = self.bow_patch.n

        from .body import Radiation

        self.radiation = Radiation(fs, body_area) if body_area else None

    def render(self, n_samples: int, force=None, velocity=None, pickup: str = "body") -> np.ndarray:
        g = self.gesture
        fn = np.full(n_samples, g.force) if force is None else np.asarray(force, dtype=float)
        if fn.ndim == 0:
            fn = np.full(n_samples, float(fn))
        vb = np.full(n_samples, g.velocity) if velocity is None else np.asarray(velocity, dtype=float)
        if vb.ndim == 0:
            vb = np.full(n_samples, float(vb))

        out = np.empty(n_samples)
        bridge_v = np.empty(n_samples)
        self.contact_slip = np.empty(n_samples)
        self.contact_force = np.empty(n_samples)
        self.contact_stick = np.empty(n_samples)

        wg = self.wg
        body = self.body
        patch = self.bow_patch

        for i in range(n_samples):
            v_body_free = body.advance()
            v_a = wg.a_right.read(wg.len_a)
            v_b = wg.b_left.read(wg.len_b)
            v_t = wg.torsion.free_velocity()[0] if wg.torsion is not None else 0.0

            to_bridge, to_nut, total_f = patch.step(v_a, v_b + v_t, vb[i], fn[i], g.rosin)
            # Для ленты конечной ширины «прилипание» — это ДОЛЯ прилипших точек.
            # Требовать, чтобы липли все разом, бессмысленно: они по построению
            # срываются вразнобой, и такая метрика занижает результат на треть.
            self.contact_stick[i] = float(np.mean(np.abs(patch.v_rel) < 1e-12))
            self.contact_slip[i] = float(np.mean(patch.v_rel))
            self.contact_force[i] = total_f

            wg.b_right.push(to_bridge - v_t)
            wg.a_left.push(to_nut)
            if wg.torsion is not None:
                wg.torsion.step(total_f, wg.torsion._t_a, wg.torsion._t_b)

            v_in = wg.b_right.read(wg.len_b)
            v_out = body.reflect(v_in, wg.z_string, v_body_free)
            wg.b_left.push(v_out)
            f_bridge = wg.z_string * (v_in - v_out)
            body.drive(f_bridge)

            wg.a_right.push(-wg.loss(wg.a_left.read(wg.len_a)))
            bridge_v[i] = body.bridge_velocity()
            out[i] = body.output() if pickup == "body" else f_bridge

        self.body_volume = out.copy()
        self.bridge_velocity = bridge_v
        if pickup == "body" and self.radiation is not None:
            out = self.radiation.process(out, bridge_v)
        return out


def stick_fraction_wide(inst, skip: float = 0.5) -> float:
    """Доля прилипания для смычка конечной ширины: усреднение по точкам ленты."""
    s = inst.contact_stick[int(skip * len(inst.contact_stick)) :]
    return float(np.mean(s))


def lock_time(slip: np.ndarray, fs: float, f0: float, window: float = 0.15, thresh: float = 0.8) -> float:
    """Время выхода на устойчивый периодический режим, с.

    Меряется по автокорреляции скользящим окном, а не по огибающей амплитуды:
    амплитуда выходит на полку раньше, чем движение становится периодическим,
    и даёт разброс, не связанный с физикой атаки.
    """
    w = int(window * fs)
    hop = max(int(0.01 * fs), 1)
    if len(slip) < 2 * w:
        return float("nan")
    lo, hi = int(fs / (4.0 * f0)), int(fs / (0.5 * f0))
    for start in range(0, len(slip) - w, hop):
        seg = slip[start : start + w]
        seg = seg - seg.mean()
        denom = float(np.dot(seg, seg))
        if denom <= 0.0:
            continue
        ac = np.correlate(seg, seg, "full")[len(seg) - 1 :] / denom
        if len(ac) > hi and float(np.max(ac[lo:hi])) > thresh:
            return (start + w / 2.0) / fs
    return float("nan")


class TorsionalLine:
    """Торсионная волна струны — ключ к расторопной атаке.

    Сила трения не только тянет струну вбок, но и КРУТИТ её. Кручение бежит по
    струне со скоростью sqrt(G/rho) — у баса это километры в секунду против
    восьмидесяти метров у поперечной волны, то есть торсионный основной тон
    лежит в районе килогерца. Добротность кручения низкая (десятки), поэтому
    торсионные волны быстро гаснут и работают как демпфер прямо в точке контакта.

    Именно этого демпфера не хватало: без него захват движения Гельмгольца
    занимал 340–1000 мс вместо десятков (docs/DECISIONS.md #8).

    ВАЖНО: заменить кручение просто резистором нельзя. У резистора нет
    возвращающей силы, смычок бесконечно «уезжает» в кручение, и струна вообще
    перестаёт срываться — проверено, docs/DECISIONS.md #7. Нужна именно петля.
    """

    def __init__(self, spec: StringSpec, fs: float, beta: float) -> None:
        self.fs = float(fs)
        self.impedance = spec.torsion_impedance
        self.admittance = 1.0 / (2.0 * self.impedance)

        f0_t = spec.torsion_speed / (2.0 * spec.length)
        self.f0 = f0_t
        round_trip = self.fs / f0_t
        half = round_trip / 2.0
        self.len_b = max(beta * half, 2.0)
        self.len_a = max(half - self.len_b, 2.0)

        self.a_right = DelayLine(half)
        self.a_left = DelayLine(half)
        self.b_right = DelayLine(half)
        self.b_left = DelayLine(half)

        # Потери за обход из добротности: g = exp(-pi f0 / (Q f0)) = exp(-pi/Q).
        self.loop_gain = math.exp(-math.pi / max(spec.torsion_q, 1.0))

    def free_velocity(self) -> tuple[float, float, float]:
        self._t_a = self.a_right.read(self.len_a)
        self._t_b = self.b_left.read(self.len_b)
        return self._t_a + self._t_b, self._t_a, self._t_b

    def step(self, force: float, v_a: float, v_b: float) -> None:
        """Сила трения даёт момент; в петлю уходит скорость поверхности."""
        half = force * self.admittance
        self.b_right.push(v_a + half)
        self.a_left.push(v_b + half)
        # Терминации ЗАЩЕМЛЁННЫЕ: у гайки струна намотана на колок, у подставки
        # прижата — кручение на концах заблокировано, значит отражение со знаком
        # минус, как у поперечной волны на жёсткой опоре. Со знаком плюс (концы
        # свободны) струна бесконечно закручивается и вообще перестаёт срываться.
        self.b_left.push(-self.loop_gain * self.b_right.read(self.len_b))
        self.a_right.push(-self.loop_gain * self.a_left.read(self.len_a))

    def reset(self) -> None:
        for line in (self.a_right, self.a_left, self.b_right, self.b_left):
            line.reset()
