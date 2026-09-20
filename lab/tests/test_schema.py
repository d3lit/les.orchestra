"""M0: паспорт инструмента загружается, связи физики замыкаются."""

import math

import pytest

from orch import physics, schema


def test_contrabass_loads(contrabass):
    assert contrabass.family == "bowed-string"
    assert len(contrabass.strings) == 4
    assert [s.name for s in contrabass.strings] == ["G2", "D2", "A1", "E1"]


def test_tuning_matches_declared(strings):
    """Строй, выведенный из натяжения и погонной массы, совпадает с заявленным."""
    for s in strings:
        assert s.f0 == pytest.approx(s.tuning_hz, rel=0.002), s.name


def test_tension_is_plausible(strings):
    """Оркестровый контрабас: 25–35 кгс на струну."""
    for s in strings:
        assert 250.0 <= s.tension <= 350.0, f"{s.name}: {s.tension} Н"


def test_inharmonicity_order_of_magnitude(strings, contrabass):
    """B для навитых басовых струн — единицы 1e-5, и растёт к нижним струнам."""
    bs = [s.B for s in strings]
    assert all(1e-6 < b < 1e-3 for b in bs)
    assert bs == sorted(bs), "B должно расти от G к E"

    target = contrabass.targets["inharm_B_E1"]
    e1 = strings[-1]
    assert e1.B == pytest.approx(target, rel=0.5), (
        f"B(E1) = {e1.B:.2e} против цели {target:.2e}; "
        "расхождение больше 50 % значит EI в паспорте выбрано неверно"
    )


def test_solver_closes_the_loop():
    """Любые два из (строй, погонная масса, натяжение) дают третье."""
    L, f0, mu = 1.05, 41.2, 0.04

    _, _, t = schema.solve_string(f0, mu, None, L)
    assert physics.f0_ideal(t, mu, L) == pytest.approx(f0)

    _, m, _ = schema.solve_string(f0, None, t, L)
    assert m == pytest.approx(mu)

    f, _, _ = schema.solve_string(None, mu, t, L)
    assert f == pytest.approx(f0)


def test_solver_rejects_inconsistent_triple():
    with pytest.raises(schema.ValidationError, match="строй не сходится"):
        schema.solve_string(41.2, 0.04, 600.0, 1.05)


def test_solver_needs_two_knowns():
    with pytest.raises(schema.ValidationError):
        schema.solve_string(41.2, None, None, 1.05)


def test_range_check_catches_order_of_magnitude_typo():
    """Опечатка в порядке величины (г/м вместо кг/м) не должна пройти молча."""
    with pytest.raises(schema.ValidationError, match="mu"):
        schema._check("mu", 40.0)
    with pytest.raises(schema.ValidationError, match="scale_length"):
        schema._check("scale_length", 105.0)


def test_partial_series_is_sharp():
    """Жёсткость делает обертоны выше гармонических, а не ниже."""
    f = physics.partial_freqs(50.0, 1e-4, [1, 2, 10])
    assert f[1] > 2 * 50.0
    assert f[2] > 10 * 50.0
    assert f[2] / 10.0 > f[1] / 2.0  # завышение растёт с номером


def test_t60_falls_with_frequency():
    lo = physics.t60(50.0, 0.3, 2.8e-5)
    hi = physics.t60(500.0, 0.3, 2.8e-5)
    assert lo > hi
    assert math.isfinite(lo)
