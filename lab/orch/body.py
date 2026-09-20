"""Корпус: дека + дно + воздушная полость + душка + подставка.

Собирается как одна связанная система, а не как цепочка фильтров. Из связи
сами собой выходят A0 (воздушная мода Гельмгольца), B1− и B1+ (две пластинчатые
моды, расщеплённые душкой и воздухом) — их не задают, их получают.

Степени свободы:
    q_t[i]  модальные координаты деки
    q_b[j]  модальные координаты дна
    x_a     смещение воздушной пробки в эфах (наружу положительно)
    y_br    смещение верха подставки (там, где лежат струны)

Связи:
    воздух ↔ пластины  — через объёмное смещение каждой моды
    дека ↔ дно         — через душку, точечная пружина
    подставка ↔ дека   — через жёсткость качания подставки на ногах
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .plate import PlateModes, PlateSpec, PlateSolver

RHO_AIR = 1.2041  # кг/м³ при 20 °C
C_AIR = 343.0  # м/с


def speed_of_sound(temp_c: float) -> float:
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)


@dataclass
class CavitySpec:
    """Воздушная полость корпуса."""

    volume: float  # м³
    hole_area: float  # м², суммарная площадь эфов
    wall_thickness: float  # м, толщина деки в районе эфов
    temp_c: float = 20.0
    hole_shape: str = "f-slot"  # "circle" | "f-slot"
    end_correction: float | None = None  # None — взять по форме отверстия
    wall_compliance: float = 1.0  # >1 — стенки податливее жёстких, A0 ниже

    #: Концевая поправка воздушной пробки, в единицах эквивалентного радиуса.
    #: Для фланцевого КРУГЛОГО отверстия 0.85 — точный классический результат.
    #: У эфов узкая длинная прорезь: проводимость определяется скорее периметром,
    #: чем площадью, и поправка заметно меньше. Значение 0.39 получено обратным
    #: счётом из ИЗМЕРЕННОЙ A0 скрипки (~275 Гц) при её же геометрии — то есть
    #: это калибровка одного коэффициента по эталонному инструменту, а не подгонка
    #: под каждый корпус. Подлежит перепроверке на измерениях в M6.
    END_CORRECTION = {"circle": 0.85, "f-slot": 0.39}

    @property
    def c(self) -> float:
        return speed_of_sound(self.temp_c)

    @property
    def effective_length(self) -> float:
        """Длина воздушной пробки: толщина стенки плюс концевые поправки.

        Концевая поправка зависит от формы отверстия — см. END_CORRECTION.
        """
        corr = self.end_correction
        if corr is None:
            corr = self.END_CORRECTION[self.hole_shape]
        a_eq = math.sqrt(self.hole_area / math.pi)
        return self.wall_thickness + 2.0 * corr * a_eq

    @property
    def plug_mass(self) -> float:
        return RHO_AIR * self.hole_area * self.effective_length

    @property
    def stiffness(self) -> float:
        """Жёсткость воздушной пружины на единицу изменения объёма, Па/м³."""
        return RHO_AIR * self.c**2 / (self.volume * self.wall_compliance)

    @property
    def helmholtz_rigid(self) -> float:
        """A0 при абсолютно жёстких стенках — опорное значение."""
        return (self.c / (2.0 * math.pi)) * math.sqrt(
            self.hole_area / (self.volume * self.wall_compliance * self.effective_length)
        )


@dataclass
class SoundpostSpec:
    """Душка: стержень между декой и дном."""

    x: float
    y: float
    diameter: float
    young: float
    rib_height: float

    @property
    def stiffness(self) -> float:
        area = math.pi * (self.diameter / 2.0) ** 2
        return self.young * area / self.rib_height


@dataclass
class BridgeSpec:
    """Подставка: одна степень свободы — качание, самая слышимая.

    `rocking_hz` можно задать явно или вывести из массы и геометрии.
    Ноги стоят на деке, верх держит струны.
    """

    mass: float
    height: float
    foot_spacing: float
    waist_width: float
    material_E: float
    foot_x: tuple[float, float] = (-0.055, 0.055)
    foot_y: float = 0.0

    @property
    def effective_mass(self) -> float:
        """Приведённая к верху масса при качании — примерно треть полной."""
        return self.mass / 3.0

    @property
    def rocking_hz(self) -> float:
        """Частота качания из жёсткости талии на изгиб.

        Подставка — пластина с вырезами; талия работает как короткая консоль
        высотой в половину подставки. Грубо, но даёт верный масштаб и верную
        зависимость от массы, высоты и ширины талии.
        """
        t = 0.012  # толщина подставки, м
        i_waist = self.waist_width * t**3 / 12.0
        arm = self.height / 2.0
        k = 3.0 * self.material_E * i_waist / arm**3
        return math.sqrt(k / self.effective_mass) / (2.0 * math.pi)

    @property
    def stiffness(self) -> float:
        return self.effective_mass * (2.0 * math.pi * self.rocking_hz) ** 2


@dataclass
class BodySpec:
    top: PlateSpec
    back: PlateSpec
    cavity: CavitySpec
    soundpost: SoundpostSpec
    bridge: BridgeSpec
    n_plate_modes: int = 12
    plate_order: int = 9
    plate_quad: int = 64


@dataclass
class BodyModes:
    """Скомпилированный корпус."""

    freqs: np.ndarray
    alphas: np.ndarray
    bridge_amp: np.ndarray  # амплитуда моды в точке опоры струн
    modal_mass: np.ndarray
    air_fraction: np.ndarray  # доля энергии моды в воздухе: A0 ≈ 1, пластинчатые ≈ 0
    vectors: np.ndarray
    labels: list[str]
    volume_weight: np.ndarray = None  # объёмное смещение моды — монопольное излучение

    def a0(self) -> float:
        """Частота моды с наибольшей долей воздуха."""
        return float(self.freqs[int(np.argmax(self.air_fraction))])

    def strongest_plate_modes(self, count: int = 2) -> np.ndarray:
        """Самые «подставочные» моды — кандидаты в B1− / B1+."""
        weight = self.bridge_amp**2 / np.maximum(self.modal_mass, 1e-30)
        idx = np.argsort(weight)[::-1][:count]
        return np.sort(self.freqs[idx])


class BodyCompiler:
    """«Быстрый» компилятор корпуса: геометрия и материалы → моды."""

    def __init__(self, spec: BodySpec) -> None:
        self.spec = spec
        self.top_solver = PlateSolver(spec.top, spec.plate_order, spec.plate_quad)
        self.back_solver = PlateSolver(spec.back, spec.plate_order, spec.plate_quad)
        self.top_modes: PlateModes | None = None
        self.back_modes: PlateModes | None = None

    def assemble(self, couple_air: bool = True, couple_post: bool = True):
        """Матрицы масс и жёсткости корпуса плюс карта степеней свободы.

        Вынесено отдельно, потому что струны в `instrument.py` пристраиваются
        к ТЕМ ЖЕ матрицам: степень свободы подставки общая, и связь «струна ↔
        корпус» получается из одной задачи на собственные значения, а не из
        петли обратной связи во времени.
        """
        s = self.spec
        top = self.top_solver.solve(s.n_plate_modes)
        back = self.back_solver.solve(s.n_plate_modes)
        self.top_modes, self.back_modes = top, back

        nt, nb = len(top.freqs), len(back.freqs)
        n = nt + nb + 2  # + воздух + подставка
        i_air = nt + nb
        i_br = nt + nb + 1

        m = np.zeros((n, n))
        k = np.zeros((n, n))

        # ── пластины: в модальных координатах диагональны
        wt = 2.0 * math.pi * top.freqs
        wb = 2.0 * math.pi * back.freqs
        m[:nt, :nt] = np.diag(top.modal_mass)
        k[:nt, :nt] = np.diag(top.modal_mass * wt**2)
        m[nt : nt + nb, nt : nt + nb] = np.diag(back.modal_mass)
        k[nt : nt + nb, nt : nt + nb] = np.diag(back.modal_mass * wb**2)

        # ── воздушная пробка
        cav = s.cavity
        m[i_air, i_air] = cav.plug_mass
        k_air = cav.stiffness  # Па/м³

        if couple_air:
            # Энергия сжатия воздуха: U = 1/2 k_air (dV)^2,
            # dV = sum_i V_i q_i (деки и дна) + A x_a.
            vol = np.zeros(n)
            vol[:nt] = top.volume
            vol[nt : nt + nb] = back.volume
            vol[i_air] = cav.hole_area
            k += k_air * np.outer(vol, vol)
        else:
            k[i_air, i_air] += k_air * cav.hole_area**2

        # ── душка: пружина между декой и дном в точке (x, y)
        post = s.soundpost
        phi_t_post = top.at(post.x, post.y)
        phi_b_post = back.at(post.x, post.y)
        if couple_post:
            gap = np.zeros(n)
            gap[:nt] = phi_t_post
            gap[nt : nt + nb] = phi_b_post  # внешние нормали противоположны
            k += post.stiffness * np.outer(gap, gap)

        # ── подставка: масса на верху, пружина качания до ног на деке
        br = s.bridge
        m[i_br, i_br] = br.effective_mass
        feet = np.zeros(n)
        feet[:nt] = 0.5 * (top.at(br.foot_x[0], br.foot_y) + top.at(br.foot_x[1], br.foot_y))
        rel = np.zeros(n)
        rel[i_br] = 1.0
        rel -= feet
        k += br.stiffness * np.outer(rel, rel)

        m = 0.5 * (m + m.T)
        k = 0.5 * (k + k.T)
        idx = {"n_top": nt, "n_back": nb, "air": i_air, "bridge": i_br, "n": n}
        vol_all = np.zeros(n)
        vol_all[:nt] = top.volume
        vol_all[nt : nt + nb] = back.volume
        vol_all[i_air] = cav.hole_area
        idx["volume"] = vol_all
        return m, k, idx

    def compile(self, couple_air: bool = True, couple_post: bool = True) -> BodyModes:
        m, k, idx = self.assemble(couple_air, couple_post)
        nt, nb, i_air = idx["n_top"], idx["n_back"], idx["air"]
        i_br = idx["bridge"]
        evals, evecs = linalg.eigh(k, m)
        evals = np.maximum(evals, 0.0)
        freqs = np.sqrt(evals) / (2.0 * math.pi)

        modal_mass = np.einsum("ik,ij,jk->k", evecs, m, evecs)
        volume_weight = evecs.T @ idx["volume"]

        # ── потери: материал по вкладу в энергию моды плюс излучение
        alphas = self._modal_damping(
            evecs, k, freqs, nt, nb, i_air, modal_mass, volume_weight
        )

        # доля кинетической энергии в воздушной степени свободы
        kin = evecs**2 * np.diag(m)[:, None]
        air_fraction = kin[i_air] / np.maximum(kin.sum(axis=0), 1e-300)
        labels = (
            [f"top{i}" for i in range(nt)] + [f"back{j}" for j in range(nb)] + ["air", "bridge"]
        )
        return BodyModes(
            freqs=freqs,
            alphas=alphas,
            bridge_amp=evecs[i_br],
            modal_mass=modal_mass,
            air_fraction=air_fraction,
            vectors=evecs,
            labels=labels,
            volume_weight=volume_weight,
        )

    def _modal_damping(
        self,
        evecs: np.ndarray,
        k: np.ndarray,
        freqs: np.ndarray,
        nt: int,
        nb: int,
        i_air: int,
        modal_mass: np.ndarray,
        volume_weight: np.ndarray,
    ) -> np.ndarray:
        """alpha моды: потери в материалах плюс потери на излучение.

        Потери в древесине задаются коэффициентом eta: доля энергии, теряемая за
        радиан. Отсюда alpha = pi f eta. Для моды со смешанным составом eta
        берётся как средневзвешенное по потенциальной энергии подсистем.

        Излучение — не регулировка, а закон сохранения: что прозвучало, то из
        моды ушло. Монополь в свободном поле излучает P = rho c k^2 |U|^2 / 4pi,
        где U = omega V q — объёмная скорость моды. Деля на удвоенную энергию
        моды E = M omega^2 q^2 / 2, получаем затухание амплитуды
        alpha = rho omega^2 V^2 / (4 pi c M). Без этого члена корпус копил
        энергию с добротностями за сотню и «орёл» секундами после смычка.

        Оговорка по точности: выше ka ~ 1 корпус перестаёт быть компактным
        источником, и формула завышает член раза в два. Низкие моды — те, что
        и звенят, — описаны честно; окончательная калибровка за M6.
        """
        s = self.spec
        eta_top = s.top.material.loss_factor(freqs)
        eta_back = s.back.material.loss_factor(freqs)
        eta_air = 0.02  # потери воздушной моды: вязкость краёв эфов

        energy = evecs**2 * np.diag(k)[:, None]
        total = np.maximum(energy.sum(axis=0), 1e-300)
        w_top = energy[:nt].sum(axis=0) / total
        w_back = energy[nt : nt + nb].sum(axis=0) / total
        w_air = energy[i_air] / total
        w_rest = np.maximum(1.0 - w_top - w_back - w_air, 0.0)

        eta = w_top * eta_top + w_back * eta_back + w_air * eta_air + w_rest * eta_top
        alpha_material = math.pi * freqs * eta

        rho0 = 1.2  # кг/м³, плотность воздуха
        omega = 2.0 * math.pi * freqs
        alpha_radiation = (
            rho0
            * omega**2
            * volume_weight**2
            / (4.0 * math.pi * s.cavity.c * np.maximum(modal_mass, 1e-30))
        )
        return alpha_material + alpha_radiation


class Radiation:
    """Излучение корпуса в дальнее поле — две полосы с переходом на ka = 1.

    Ниже ka = 1 корпус компактен и работает монополем: давление пропорционально
    ОБЪЁМНОМУ ускорению. Выше — источник перестаёт быть компактным, деки
    излучают напрямую локальной скоростью, и объёмная компенсация (у высоких мод
    знакопеременная форма почти не меняет объём) больше не действует.

    Учитывать только монополь — ровно та ошибка, из-за которой модель звучала
    глухо: энергия выше 1 кГц падала в ноль при ЛЮБОМ числе мод корпуса, потому
    что высокие моды объёма не смещают. Частота перехода задана геометрией:
    c / (2 pi a_eff), у контрабаса это около 130 Гц, то есть почти весь рабочий
    диапазон лежит ВЫШЕ перехода.

    Это по-прежнему грубая модель: настоящая направленность приходит из
    измерений (M6) либо из решения внешней задачи по формам мод.
    """

    def __init__(self, fs: float, body_area: float, c: float = C_AIR) -> None:
        self.fs = float(fs)
        a_eff = math.sqrt(body_area / math.pi)
        self.cutoff = c / (2.0 * math.pi * a_eff)
        self._a = math.exp(-2.0 * math.pi * self.cutoff / self.fs)
        # Приведение верхней ветви к нижней задано геометрией, а не сигналом.
        #
        # Размерность тут и решает: нижняя ветвь — объёмное ускорение, м³/с²,
        # верхняя — скорость подставки, м/с. Переводит одно в другое ПЛОЩАДЬ,
        # умноженная на частоту: Q = A·v, значит Q̇ = A·ω·v, а на стыке ω = ω_c.
        #
        # Площади тут не было, и верхняя ветвь шла вдвое горячее нижней. Ветви
        # складываются с разной фазой, так что лишний вес верхней не просто
        # задирал верх — он ГАСИЛ основной тон на стыке (DECISIONS.md #18).
        self._scale = 2.0 * math.pi * self.cutoff * body_area
        self.reset()

    def reset(self) -> None:
        self._lo = 0.0
        self._hi = 0.0
        self._hi_in = 0.0
        self._v1 = 0.0
        self._v2 = 0.0

    def process(self, volume: np.ndarray, bridge_velocity: np.ndarray | None = None) -> np.ndarray:
        """Объёмное смещение (и скорость подставки) → давление в дальнем поле.

        Обе производные берутся ПРИЧИННО, обратными разностями, а масштаб
        верхней ветви фиксирован геометрией. Так было не всегда: раньше здесь
        стоял `np.gradient` (центральная разность, заглядывает в будущее) и
        масштаб считался по стандартному отклонению всего буфера — то есть
        громкость зависела от того, что именно отрендерили. В реальном времени
        ни то, ни другое невозможно, и сверка с ядром это вскрыла.
        """
        n = len(volume)
        out = np.empty(n)
        a = self._a
        lo, hi, hi_in = self._lo, self._hi, self._hi_in
        v1, v2 = self._v1, self._v2
        vel = bridge_velocity if bridge_velocity is not None else None

        for i in range(n):
            accel = (volume[i] - 2.0 * v1 + v2) * self.fs * self.fs
            v2 = v1
            v1 = volume[i]
            lo = (1.0 - a) * accel + a * lo
            if vel is None:
                out[i] = lo
                continue
            v = vel[i] * self._scale
            hi = a * (hi + v - hi_in)
            hi_in = v
            out[i] = lo + hi

        self._lo, self._hi, self._hi_in = lo, hi, hi_in
        self._v1, self._v2 = v1, v2
        return out
