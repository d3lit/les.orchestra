"""M2: решатель пластины.

Два теста здесь не поддаются подгонке ничем, и на них держится доверие
ко всему компилятору корпуса:
  • свободная пластина обязана дать ровно три нулевые моды — перенос и два
    поворота. Ошибка в формулировке жёсткости это ломает немедленно;
  • при жёстком закреплении контура решение обязано сойтись с АНАЛИТИЧЕСКИМ
    для шарнирно опёртой прямоугольной пластины.
"""

import math

import numpy as np
import pytest

from orch import plate

E, NU, RHO = 10e9, 0.3, 500.0
A, B, H = 0.5, 0.3, 0.004


@pytest.fixture(scope="module")
def isotropic():
    return plate.Orthotropic(rho=RHO, E1=E, E2=E, G12=E / (2 * (1 + NU)), nu12=NU)


@pytest.fixture(scope="module")
def rect():
    return np.array([[-A / 2, -B / 2], [A / 2, -B / 2], [A / 2, B / 2], [-A / 2, B / 2]])


def ss_analytic(m: int, n: int) -> float:
    d = E * H**3 / (12 * (1 - NU**2))
    return (math.pi / 2) * math.sqrt(d / (RHO * H)) * ((m / A) ** 2 + (n / B) ** 2)


def test_free_plate_has_exactly_three_rigid_body_modes(isotropic, rect):
    spec = plate.PlateSpec(isotropic, rect, plate.ThicknessMap(H, H, H), edge_stiffness=0.0)
    modes = plate.PlateSolver(spec, order=9, quad=64).solve(n_modes=8)
    zero = modes.freqs < 1e-6
    assert zero.sum() == 3, f"нулевых мод {zero.sum()}, а должно быть 3: {modes.freqs[:6]}"
    assert modes.freqs[3] > 10.0, "четвёртая мода обязана быть упругой"


def test_simply_supported_matches_analytic(isotropic, rect):
    spec = plate.PlateSpec(isotropic, rect, plate.ThicknessMap(H, H, H), edge_stiffness=1e12)
    modes = plate.PlateSolver(spec, order=10, quad=80).solve(n_modes=8)

    expected = np.array(
        sorted(ss_analytic(m, n) for m in range(1, 5) for n in range(1, 4))[:6]
    )
    got = modes.freqs[:6]
    err = np.abs(got / expected - 1.0)
    assert np.max(err) < 0.01, f"аналитика {np.round(expected, 1)}, решатель {np.round(got, 1)}"


def test_rayleigh_ritz_converges_from_above(isotropic, rect):
    """Рэлей–Ритц завышает частоты и сходится сверху — признак корректной сборки."""
    spec = plate.PlateSpec(isotropic, rect, plate.ThicknessMap(H, H, H), edge_stiffness=1e12)
    coarse = plate.PlateSolver(spec, order=7, quad=80).solve(4).freqs
    fine = plate.PlateSolver(spec, order=11, quad=80).solve(4).freqs
    assert np.all(coarse >= fine - 1e-6), f"грубый базис занизил: {coarse} против {fine}"
    assert np.max(np.abs(fine / coarse - 1.0)) < 0.05


def test_frequency_scales_linearly_with_thickness(isotropic, rect):
    """Изгибная жёсткость ~ h^3, масса ~ h, значит частота ~ h."""
    out = []
    for h in (0.003, 0.006):
        spec = plate.PlateSpec(isotropic, rect, plate.ThicknessMap(h, h, h), edge_stiffness=1e12)
        out.append(plate.PlateSolver(spec, order=9, quad=64).solve(1).freqs[0])
    assert out[1] / out[0] == pytest.approx(2.0, rel=0.02)


def test_orthotropy_changes_the_spectrum(rect):
    """Порода с разной жёсткостью вдоль и поперёк волокон — не то же, что средняя."""
    along = plate.Orthotropic(rho=420, E1=11.5e9, E2=0.71e9, G12=0.62e9, nu12=0.37)
    iso = plate.Orthotropic(rho=420, E1=6.1e9, E2=6.1e9, G12=0.62e9, nu12=0.37)
    th = plate.ThicknessMap(0.004, 0.004, 0.004)
    fa = plate.PlateSolver(
        plate.PlateSpec(along, rect, th, edge_stiffness=1e9), order=9, quad=64
    ).solve(4).freqs
    fi = plate.PlateSolver(
        plate.PlateSpec(iso, rect, th, edge_stiffness=1e9), order=9, quad=64
    ).solve(4).freqs
    assert np.max(np.abs(fa / fi - 1.0)) > 0.1, "ортотропия обязана менять спектр"


def test_bass_bar_stiffens_the_top(isotropic, rect):
    th = plate.ThicknessMap(0.004, 0.004, 0.004)
    bar = plate.BassBar(isotropic, length=0.4, height_max=0.02, height_end=0.004, width=0.01, offset_x=0.0)
    plain = plate.PlateSolver(
        plate.PlateSpec(isotropic, rect, th, edge_stiffness=1e9), order=9, quad=64
    ).solve(3).freqs
    barred = plate.PlateSolver(
        plate.PlateSpec(isotropic, rect, th, edge_stiffness=1e9, bass_bar=bar), order=9, quad=64
    ).solve(3).freqs
    assert barred[0] > plain[0] * 1.05, f"пружина не подняла первую моду: {plain[0]} → {barred[0]}"


def test_arching_raises_frequencies(isotropic, rect):
    th = plate.ThicknessMap(0.004, 0.004, 0.004)
    flat = plate.PlateSolver(
        plate.PlateSpec(isotropic, rect, th, arch_height=0.0, edge_stiffness=1e9), order=9
    ).solve(3).freqs
    arched = plate.PlateSolver(
        plate.PlateSpec(isotropic, rect, th, arch_height=0.02, edge_stiffness=1e9), order=9
    ).solve(3).freqs
    assert np.all(arched > flat)


def test_violin_outline_is_plausible():
    out = plate.violin_outline(1.120, 0.520, 0.360, 0.660)
    area = plate.polygon_area(out)
    assert 0.40 < area < 0.60, f"площадь деки 3/4 баса вышла {area:.3f} м²"
    assert np.max(np.abs(out[:, 1])) == pytest.approx(0.560, rel=0.01)


def test_thickness_map_is_monotone_outward():
    tm = plate.ThicknessMap(center=0.008, middle=0.0065, edge=0.005)
    x = np.array([0.0, 0.25, 0.5])
    y = np.zeros(3)
    h = tm.at(x, y, 1.0)
    assert h[0] > h[1] > h[2]
