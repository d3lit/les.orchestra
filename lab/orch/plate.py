"""Ортотропная пластина Кирхгофа методом Рэлея–Ритца — «быстрый» компилятор дек.

Считает собственные моды деки или дна по физическим параметрам: породе
(ортотропной), карте толщин, контуру, своду, пружине и податливости обечаек.

Почему Рэлей–Ритц, а не FEM: базис из полиномов Лежандра даёт 100–200 степеней
свободы вместо тысяч узлов, задача решается за десятки миллисекунд, и этого
хватает для крутилки в плагине. Точный FEM по произвольной сетке из Blender —
отдельный режим компилятора, M5.

Проверяемость: при нулевой жёсткости контура свободная пластина обязана дать
ровно три нулевые моды (перенос и два поворота), а при очень жёстком контуре —
совпасть с аналитическим решением для шарнирно опёртой пластины. Оба случая
в тестах; ни один не поддаётся подгонке.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import legendre
from scipy import linalg


@dataclass
class Orthotropic:
    """Порода древесины. E1 — вдоль волокон, E2 — поперёк."""

    rho: float
    E1: float
    E2: float
    G12: float
    nu12: float
    eta: float = 0.01
    eta_slope: float = 0.0

    @property
    def nu21(self) -> float:
        return self.nu12 * self.E2 / self.E1

    def bending_rigidities(self, h: np.ndarray) -> tuple[np.ndarray, ...]:
        """D11, D12, D22, D66 при толщине h (может быть картой)."""
        denom = 1.0 - self.nu12 * self.nu21
        c = h**3 / 12.0
        d11 = self.E1 * c / denom
        d22 = self.E2 * c / denom
        d12 = self.nu21 * d11
        d66 = self.G12 * c
        return d11, d12, d22, d66

    def loss_factor(self, f: np.ndarray | float) -> np.ndarray:
        """Коэффициент потерь, растущий с частотой."""
        f = np.asarray(f, dtype=float)
        return self.eta * (1.0 + self.eta_slope * np.log10(np.maximum(f, 1.0) / 100.0))


@dataclass
class BassBar:
    """Пружина: балка, вклеенная под деку вдоль волокон."""

    material: Orthotropic
    length: float
    height_max: float
    height_end: float
    width: float
    offset_x: float


@dataclass
class PlateSpec:
    """Дека или дно целиком."""

    material: Orthotropic
    outline: np.ndarray  # замкнутый полигон, (N, 2), метры, центр в (0,0)
    thickness: "ThicknessMap"
    arch_height: float = 0.0
    edge_stiffness: float = 0.0  # Н/м на метр контура; 0 = свободная пластина
    bass_bar: BassBar | None = None
    varnish_mass: float = 0.0  # кг/м²


@dataclass
class ThicknessMap:
    """Градуировка: толщина как функция относительного радиуса от центра.

    Реальная карта толщин двумерна, но у скрипичного семейства она в первом
    приближении радиальная: толще в центре под подставкой, тоньше к краю.
    Произвольная карта придёт из Blender в M5 — интерфейс тот же, `at()`.
    """

    center: float
    middle: float
    edge: float

    def at(self, x: np.ndarray, y: np.ndarray, half_span: float) -> np.ndarray:
        r = np.sqrt((x / half_span) ** 2 + (y / half_span) ** 2)
        r = np.clip(r, 0.0, 1.0)
        # кусочно-линейно: центр → середина → край
        return np.where(
            r < 0.5,
            self.center + (self.middle - self.center) * (r / 0.5),
            self.middle + (self.edge - self.middle) * ((r - 0.5) / 0.5),
        )


@dataclass
class PlateModes:
    """Результат компиляции пластины."""

    freqs: np.ndarray  # Гц
    shapes: np.ndarray  # (n_modes, n_quad) — форма в узлах квадратуры
    modal_mass: np.ndarray  # кг
    volume: np.ndarray  # м³ на единицу модальной амплитуды: объёмное смещение
    quad_xy: np.ndarray = field(repr=False, default=None)
    quad_w: np.ndarray = field(repr=False, default=None)
    basis: np.ndarray = field(repr=False, default=None)  # (n_modes, n_basis)
    _solver: "PlateSolver" = field(repr=False, default=None)

    def at(self, x: float, y: float) -> np.ndarray:
        """Амплитуда каждой моды в точке (x, y) — например, под ногой подставки."""
        return self._solver.evaluate(self.basis, x, y)


# ─────────────────────────────────────────────────────── контур


def violin_outline(
    body_length: float,
    upper_bout: float,
    middle_bout: float,
    lower_bout: float,
    n: int = 240,
) -> np.ndarray:
    """Скрипичный обвод из ширин трёх утолщений. Гладкая параметризация.

    Точность контура влияет на моды слабо (единицы процентов), важны площадь и
    пропорции. Произвольный обвод придёт из Blender в M5.
    """
    t = np.linspace(-1.0, 1.0, n // 2)
    y = t * body_length / 2.0

    # три гауссовых утолщения вдоль оси плюс базовая ширина
    def bump(center, width, amp):
        return amp * np.exp(-0.5 * ((t - center) / width) ** 2)

    half = (
        bump(-0.62, 0.30, upper_bout / 2.0)
        + bump(0.0, 0.26, middle_bout / 2.0)
        + bump(0.58, 0.32, lower_bout / 2.0)
    )
    half *= np.cos(t * math.pi / 2.0) ** 0.25  # сведение к клоцам
    half = np.maximum(half, 1e-4)

    right = np.column_stack([half, y])
    left = np.column_stack([-half[::-1], y[::-1]])
    return np.vstack([right, left])


def polygon_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def points_inside(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Маска «точка внутри полигона», алгоритм трассировки луча."""
    inside = np.zeros(x.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        crosses = ((y0 > y) != (y1 > y)) & (
            x < (x1 - x0) * (y - y0) / np.where(y1 != y0, y1 - y0, 1e-300) + x0
        )
        inside ^= crosses
    return inside


def boundary_samples(poly: np.ndarray, n_total: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Точки на контуре и их веса по длине дуги — для упругой заделки.

    Выборка идёт РАВНОМЕРНО ПО ДЛИНЕ ДУГИ, а не по вершинам полигона: иначе на
    длинном ребре (например, у прямоугольника всего четыре вершины) точек
    окажется меньше, чем степеней свободы базиса вдоль этого ребра, и заделка
    просто не удержит форму между ними — частоты уедут вниз.
    """
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    perimeter = float(seg.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg)])

    s = (np.arange(n_total) + 0.5) * perimeter / n_total
    idx = np.clip(np.searchsorted(cum, s) - 1, 0, len(seg) - 1)
    local = (s - cum[idx]) / np.maximum(seg[idx], 1e-300)
    pts = closed[idx] + (closed[idx + 1] - closed[idx]) * local[:, None]
    wts = np.full(n_total, perimeter / n_total)
    return pts, wts


# ─────────────────────────────────────────────────────── решатель


class PlateSolver:
    def __init__(self, spec: PlateSpec, order: int = 9, quad: int = 64) -> None:
        self.spec = spec
        self.order = order
        poly = spec.outline
        self.ax = float(np.max(np.abs(poly[:, 0]))) * 2.0  # габарит по x
        self.ay = float(np.max(np.abs(poly[:, 1]))) * 2.0

        # квадратура Гаусса по габаритному прямоугольнику, маска по контуру
        gx, gwx = np.polynomial.legendre.leggauss(quad)
        gy, gwy = np.polynomial.legendre.leggauss(quad)
        X, Y = np.meshgrid(gx * self.ax / 2.0, gy * self.ay / 2.0, indexing="ij")
        W = np.outer(gwx, gwy) * (self.ax / 2.0) * (self.ay / 2.0)

        mask = points_inside(poly, X, Y)
        self.qx = X[mask]
        self.qy = Y[mask]
        self.qw = W[mask]

        self._build_basis()

    # ── базис Лежандра и его производные в узлах квадратуры

    def _leg_derivs(self, t: np.ndarray, scale: float) -> tuple[np.ndarray, ...]:
        m = self.order
        vals = np.empty((m, len(t)))
        d1 = np.empty((m, len(t)))
        d2 = np.empty((m, len(t)))
        for i in range(m):
            c = np.zeros(m)
            c[i] = 1.0
            vals[i] = legendre.legval(t, c)
            d1[i] = legendre.legval(t, legendre.legder(c, 1)) * scale
            d2[i] = legendre.legval(t, legendre.legder(c, 2)) * scale**2
        return vals, d1, d2

    def _build_basis(self) -> None:
        sx = 2.0 / self.ax
        sy = 2.0 / self.ay
        px, px1, px2 = self._leg_derivs(self.qx * sx, sx)
        py, py1, py2 = self._leg_derivs(self.qy * sy, sy)

        m = self.order
        n_basis = m * m
        ng = len(self.qx)
        self.n_basis = n_basis

        self.phi = np.empty((n_basis, ng))
        self.phi_xx = np.empty((n_basis, ng))
        self.phi_yy = np.empty((n_basis, ng))
        self.phi_xy = np.empty((n_basis, ng))
        for i in range(m):
            for j in range(m):
                k = i * m + j
                self.phi[k] = px[i] * py[j]
                self.phi_xx[k] = px2[i] * py[j]
                self.phi_yy[k] = px[i] * py2[j]
                self.phi_xy[k] = px1[i] * py1[j]

    def evaluate(self, coeffs: np.ndarray, x: float, y: float) -> np.ndarray:
        """Значение мод (строки coeffs) в произвольной точке."""
        sx = 2.0 / self.ax
        sy = 2.0 / self.ay
        m = self.order
        lx = np.array([legendre.legval(x * sx, np.eye(m)[i]) for i in range(m)])
        ly = np.array([legendre.legval(y * sy, np.eye(m)[i]) for i in range(m)])
        basis = np.outer(lx, ly).ravel()
        return coeffs @ basis

    # ── сборка и решение

    def solve(self, n_modes: int = 24) -> PlateModes:
        spec = self.spec
        h = spec.thickness.at(self.qx, self.qy, max(self.ax, self.ay) / 2.0)
        d11, d12, d22, d66 = spec.material.bending_rigidities(h)

        w = self.qw
        k = (
            (self.phi_xx * (w * d11)) @ self.phi_xx.T
            + (self.phi_xx * (w * d12)) @ self.phi_yy.T
            + (self.phi_yy * (w * d12)) @ self.phi_xx.T
            + (self.phi_yy * (w * d22)) @ self.phi_yy.T
            + 4.0 * (self.phi_xy * (w * d66)) @ self.phi_xy.T
        )
        surface = spec.material.rho * h + spec.varnish_mass
        mass = (self.phi * (w * surface)) @ self.phi.T

        if spec.bass_bar is not None:
            k_bar, m_bar = self._bass_bar_terms(spec.bass_bar)
            k = k + k_bar
            mass = mass + m_bar

        if spec.edge_stiffness > 0.0:
            k = k + self._edge_terms(spec.edge_stiffness)

        k = 0.5 * (k + k.T)
        mass = 0.5 * (mass + mass.T)

        evals, evecs = linalg.eigh(k, mass)
        evals = np.maximum(evals, 0.0)
        omega = np.sqrt(evals)

        # Свод: мембранная жёсткость пологой оболочки добавляется к квадрату
        # частоты. Приближение сферического сегмента, самая грубая часть
        # компилятора — см. docs/DECISIONS.md #2.
        if spec.arch_height > 1e-6:
            span = max(self.ax, self.ay)
            radius = (span / 2.0) ** 2 / (2.0 * spec.arch_height)
            e_eff = math.sqrt(spec.material.E1 * spec.material.E2)
            omega_m2 = e_eff / (spec.material.rho * radius**2)
            omega = np.sqrt(omega**2 + omega_m2)

        freqs = omega / (2.0 * math.pi)
        order = np.argsort(freqs)[:n_modes]
        freqs = freqs[order]
        coeffs = evecs[:, order].T

        shapes = coeffs @ self.phi
        modal_mass = np.einsum("ig,g,ig->i", shapes, w * surface, shapes)
        volume = shapes @ w  # объёмное смещение моды: интеграл формы по площади

        return PlateModes(
            freqs=freqs,
            shapes=shapes,
            modal_mass=modal_mass,
            volume=volume,
            quad_xy=np.column_stack([self.qx, self.qy]),
            quad_w=w,
            basis=coeffs,
            _solver=self,
        )

    # ── добавки

    def _bass_bar_terms(self, bar: BassBar) -> tuple[np.ndarray, np.ndarray]:
        """Пружина как балка: изгибная жёсткость вдоль волокон плюс масса.

        Момент инерции берётся относительно общей нейтральной оси: собственный
        момент бруска плюс перенос, поэтому высота пружины входит в жёсткость
        сильнее, чем кубически. Композитное сечение точнее, но это заметно
        дороже и в пределах точности «быстрого» режима избыточно.
        """
        n_s = 64
        s = np.linspace(-bar.length / 2.0, bar.length / 2.0, n_s)
        ds = bar.length / n_s
        taper = 1.0 - (2.0 * np.abs(s) / bar.length)
        height = bar.height_end + (bar.height_max - bar.height_end) * taper
        area = bar.width * height
        i_own = bar.width * height**3 / 12.0
        i_bar = i_own + area * (height / 2.0) ** 2
        ei = bar.material.E1 * i_bar

        sx = 2.0 / self.ax
        sy = 2.0 / self.ay
        m = self.order
        lx = np.array([legendre.legval(bar.offset_x * sx, np.eye(m)[i]) for i in range(m)])
        ly_all = np.array([legendre.legval(s * sy, np.eye(m)[i]) for i in range(m)])
        ly2_all = np.array(
            [legendre.legval(s * sy, legendre.legder(np.eye(m)[i], 2)) * sy**2 for i in range(m)]
        )

        phi = np.einsum("i,js->ijs", lx, ly_all).reshape(m * m, n_s)
        phi_ss = np.einsum("i,js->ijs", lx, ly2_all).reshape(m * m, n_s)

        k_bar = (phi_ss * (ds * ei)) @ phi_ss.T
        m_bar = (phi * (ds * bar.material.rho * area)) @ phi.T
        return k_bar, m_bar

    def _edge_terms(self, stiffness: float) -> np.ndarray:
        """Упругая заделка по контуру: обечайки и линингс, а не идеальная опора."""
        # Точек на контуре заметно больше, чем степеней свободы вдоль него.
        pts, wts = boundary_samples(self.spec.outline, n_total=max(400, 40 * self.order))
        sx = 2.0 / self.ax
        sy = 2.0 / self.ay
        m = self.order
        lx = np.array([legendre.legval(pts[:, 0] * sx, np.eye(m)[i]) for i in range(m)])
        ly = np.array([legendre.legval(pts[:, 1] * sy, np.eye(m)[i]) for i in range(m)])
        phi = np.einsum("ip,jp->ijp", lx, ly).reshape(m * m, len(pts))
        return (phi * (wts * stiffness)) @ phi.T
