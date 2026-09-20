"""M3: смычок. ВЕХА НЕ ЗАКРЫТА — см. docs/DECISIONS.md #4.

Здесь проверено то, что уже верно и не зависит от нерешённого вопроса:
решатель трения, дискретизация с удержанием силы и сходимость проводимости
к физическому значению 1/(2Z). Отдельным xfail помечено главное, чего пока
нет: устойчивого движения Гельмгольца. Тест написан и падает — это его работа.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from orch import bow, instrument, passport, schema, string

CONTRABASS = Path(__file__).resolve().parents[1].parent / "instruments" / "contrabass.orch.toml"
FS = 48000.0


@pytest.fixture(scope="module")
def parts():
    inst = schema.load(CONTRABASS)
    return inst.strings, passport.body_spec(inst, n_plate_modes=8)


def ideal_string(base) -> string.StringSpec:
    """Гибкая струна с равномерным затуханием — учебный случай."""
    return string.StringSpec("ideal", base.tuning_hz, base.mu, base.tension, 1e-9, 1.0, 0.0, base.length)


def compiled(parts, spec, n_modes=400, f_max=17000.0, couple=False):
    _, bspec = parts
    return instrument.InstrumentCompiler(
        [spec], bspec, n_string_modes=n_modes, f_max=f_max
    ).compile(couple_bridge=couple)


def make_bow(ci, force, beta=0.0909, width=0.0, v=0.22):
    return bow.Bow(
        ci, FS, 0, bow.BowGesture(force=force, velocity=v, beta=beta, width=width, rosin=bow.Rosin(0.85, 0.28, 0.02))
    )


# ─────────────────────────────── закон трения


def test_stribeck_curve_is_monotone_and_bounded():
    r = bow.Rosin(0.85, 0.28, 0.02)
    v = np.array([0.0, 0.005, 0.02, 0.1, 1.0, 10.0])
    mu = r.mu(v)
    assert mu[0] == pytest.approx(0.85)
    assert np.all(np.diff(mu) < 0.0), "трение обязано падать со скоростью скольжения"
    assert mu[-1] > r.mu_d


# ─────────────────────────────── проводимость контакта


def test_admittance_converges_to_wave_value(parts):
    """DoD: проводимость в точке контакта обязана сходиться к 1/(2Z).

    Это независимая физическая проверка дискретизации. Удержание силы даёт
    сходимость само; импульсная дискретизация промахивалась ровно вдвое.
    """
    strings, _ = parts
    spec = ideal_string(strings[3])
    ratios = []
    for n_modes, f_max in ((100, 4500.0), (250, 11000.0), (520, 21000.0)):
        ci = compiled(parts, spec, n_modes, f_max)
        b = make_bow(ci, 2.0)  # без сглаживания: это проверка дискретизации
        ratios.append(b.admittance / b.ideal_admittance)

    assert ratios[0] < ratios[1] < ratios[2], f"нет сходимости: {np.round(ratios, 3)}"
    assert 0.8 < ratios[-1] < 1.3, f"полный набор мод дал {ratios[-1]:.3f} от 1/(2Z)"


def test_admittance_matches_string_impedance(parts):
    strings, _ = parts
    spec = ideal_string(strings[3])
    b = make_bow(compiled(parts, spec, 520, 21000.0), 2.0)
    z = math.sqrt(spec.tension * spec.mu)
    assert b.wave_impedance == pytest.approx(z)
    assert b.ideal_admittance == pytest.approx(1.0 / (2.0 * z))


def test_bow_width_lowers_admittance(parts):
    """Широкая лента волоса не цепляет короткие волны — проводимость падает."""
    strings, _ = parts
    ci = compiled(parts, ideal_string(strings[3]), 400, 17000.0)
    narrow = make_bow(ci, 2.0, width=0.0).admittance
    wide = make_bow(ci, 2.0, width=0.030).admittance
    assert wide < narrow


# ─────────────────────────────── решатель контакта


def test_stick_holds_when_force_is_enough(parts):
    """Прилипание: относительная скорость ноль, сила не больше mu_s*F."""
    strings, _ = parts
    b = make_bow(compiled(parts, ideal_string(strings[3])), force=10.0)
    f = b._friction_force(0.05, 10.0)
    assert b._sticking
    assert b._v_rel == 0.0
    assert f == pytest.approx(0.05 / b.admittance)
    assert abs(f) <= 0.85 * 10.0


def test_slip_solution_satisfies_both_equations(parts):
    """Найденный корень обязан лежать И на кривой трения, И на прямой нагрузки."""
    strings, _ = parts
    b = make_bow(compiled(parts, ideal_string(strings[3])), force=1.0)
    rosin = b.gesture.rosin
    for dv in (0.3, 0.6, 1.2, -0.45):
        f = b._friction_force(dv, 1.0)
        assert not b._sticking
        v_rel = b._v_rel
        friction = math.copysign(1.0 * rosin.mu(v_rel), v_rel)
        load = (dv - v_rel) / b.admittance
        assert f == pytest.approx(load, rel=1e-9)
        assert f == pytest.approx(friction, rel=1e-6), f"корень не на кривой трения при dv={dv}"


def test_slip_direction_follows_the_bow(parts):
    strings, _ = parts
    b = make_bow(compiled(parts, ideal_string(strings[3])), force=1.0)
    b._friction_force(0.8, 1.0)
    assert b._v_rel > 0.0
    b._friction_force(-0.8, 1.0)
    assert b._v_rel < 0.0


# ─────────────────────────────── режимы


def test_too_little_force_never_sticks(parts):
    """Недостаток прижима — смычок просто скользит по струне, поверхностный звук."""
    strings, _ = parts
    ci = compiled(parts, ideal_string(strings[3]))
    b = make_bow(ci, force=0.3)
    b.render(int(0.3 * FS))
    assert np.mean(np.abs(b.contact_slip) < 1e-12) < 0.05


def test_too_much_force_locks_the_string(parts):
    """Перегрузка — струна залипает и тащится за смычком."""
    strings, _ = parts
    ci = compiled(parts, ideal_string(strings[3]))
    b = make_bow(ci, force=60.0)
    b.render(int(0.3 * FS))
    assert np.mean(np.abs(b.contact_slip[-8000:]) < 1e-12) > 0.95


def test_stick_slip_occurs_in_between(parts):
    """Между этими крайностями обязан быть настоящий stick-slip."""
    strings, _ = parts
    spec = strings[3]
    ci = compiled(parts, spec, 560, 22000.0)
    b = make_bow(ci, force=3.0)
    b.render(int(0.4 * FS))
    stick = np.mean(np.abs(b.contact_slip[10000:]) < 1e-12)
    assert 0.2 < stick < 0.95, f"доля прилипания {stick:.2f} — это не stick-slip"


def test_render_is_finite_and_bounded(parts):
    strings, _ = parts
    ci = compiled(parts, strings[3], 400, 17000.0)
    b = make_bow(ci, force=3.0)
    y = b.render(int(0.3 * FS))
    assert np.all(np.isfinite(y))
    assert np.all(np.isfinite(b.contact_force))
    assert np.max(np.abs(b.contact_force)) < 1e3


def test_friction_force_never_exceeds_static_limit(parts):
    strings, _ = parts
    ci = compiled(parts, strings[3], 400, 17000.0)
    for force in (1.0, 3.0, 8.0):
        b = make_bow(ci, force=force)
        b.render(int(0.2 * FS))
        assert np.max(np.abs(b.contact_force)) <= 0.85 * force * 1.001


# ─────────────────────────────── чего пока нет


@pytest.mark.xfail(
    reason="модальная формулировка не даёт устойчивого Гельмгольца: в петле нет "
    "чистой задержки, высокие моды звенят в точке контакта. Это не поломка, а "
    "установленный факт — arco считается волноводом (tests/test_waveguide.py), "
    "модальная струна остаётся для пиццикато. Разбор: docs/DECISIONS.md #4–#6",
    strict=True,
)
def test_helmholtz_motion_emerges(parts):
    """DoD M3: при разумном прижиме — ровно один срыв за период основного тона."""
    strings, _ = parts
    spec = strings[3]
    ci = compiled(parts, spec, 560, 22000.0)
    best = min(
        (
            abs(bow.slips_per_period(b.contact_slip, FS, spec.f0) - 1.0)
            for b in (make_bow(ci, force=f) for f in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
            if b.render(int(0.4 * FS)) is not None
        )
    )
    assert best < 0.15


def test_sigma_taper_is_a_tradeoff(parts):
    """Сглаживание обрыва ряда: вшестеро меньше ложных срывов, но мягче контакт.

    Резкий обрыв даёт Гиббс — сила контакта звенит на верхних модах банка и
    дробит фазу скольжения. Множители Ланцоша это чистят, но одновременно
    занижают проводимость контакта. Тест закрепляет ОБЕ стороны, чтобы размен
    не выглядел бесплатным улучшением.
    """
    strings, _ = parts
    spec = ideal_string(strings[3])
    ci = compiled(parts, spec, 520, 21000.0)

    counts = {}
    for taper in (False, True):
        b = bow.Bow(
            ci,
            FS,
            0,
            bow.BowGesture(
                force=8.0, velocity=0.05, beta=0.0909, width=0.0,
                rosin=bow.Rosin(0.85, 0.28, 0.02), sigma_taper=taper,
            ),
        )
        b.render(int(0.5 * FS))
        counts[taper] = (bow.slips_per_period(b.contact_slip, FS, spec.f0),
                         b.admittance / b.ideal_admittance)

    assert counts[True][0] < counts[False][0] / 3.0, f"ложные срывы: {counts}"
    assert counts[True][1] < 0.8 * counts[False][1], f"проводимость: {counts}"


def test_fundamental_period_is_correct_under_bowing(parts):
    """Основной тон устанавливается верно, даже когда режим не Гельмгольцев.

    Это самый устойчивый результат вехи: при ЛЮБОМ прижиме период движения
    равен основному тону струны. Период меряется автокорреляцией скорости
    контакта — она не сбивается на микросрывах, в отличие от счётчика срывов.

    Коэффициент автокорреляции при этом всего 0.3–0.6, а не близок к единице:
    движение периодично, но форма волны не Гельмгольцева пила. Порог 0.3 здесь
    закрепляет именно это промежуточное состояние. Когда веха закроется
    гибридом, порог поднимется.
    """
    strings, _ = parts
    spec = ideal_string(strings[3])
    ci = compiled(parts, spec, 520, 21000.0)

    for force in (4.0, 8.0, 16.0):
        b = make_bow(ci, force=force, v=0.05)
        b.render(int(0.6 * FS))

        v = 0.05 - b.contact_slip
        seg = v[int(0.35 * FS) :]
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, "full")[len(seg) - 1 :]
        ac /= ac[0]
        lo, hi = int(FS / 200), int(FS / 20)
        lag = lo + int(np.argmax(ac[lo:hi]))

        assert FS / lag == pytest.approx(spec.f0, rel=0.02), f"прижим {force} Н"
        assert ac[lag] > 0.3, f"прижим {force} Н: корреляция {ac[lag]:.2f}"
