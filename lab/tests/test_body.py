"""M2: корпус — воздух, душка, подставка и их связь.

Важно про силу этих тестов. Абсолютные частоты корпуса проверить не с чем:
измерений реального контрабаса у нас нет, а `[targets]` в паспорте — числа,
которые я же и назначил. Поэтому здесь проверяется то, что назначением не
подделать: законы подобия, направление влияния каждой детали и совпадение
с ОПУБЛИКОВАННЫМИ диапазонами скрипки, чья A0 ~275 Гц известна всем.
Жёсткий допуск ±2 % на A0 остаётся за M6, когда появятся измерения.
"""

import numpy as np
import pytest

from orch import body, passport, plate, schema

from pathlib import Path

CONTRABASS = Path(__file__).resolve().parents[1].parent / "instruments" / "contrabass.orch.toml"
FS = 48000.0


@pytest.fixture(scope="module")
def cb_body():
    inst = schema.load(CONTRABASS)
    return passport.body_spec(inst, n_plate_modes=8)


@pytest.fixture(scope="module")
def cb_modes(cb_body):
    return body.BodyCompiler(cb_body).compile()


# ─────────────────────────────── воздушная полость


def test_helmholtz_scales_with_volume():
    """f ~ 1/sqrt(V): вдвое больший корпус звучит ниже в sqrt(2) раз."""
    small = body.CavitySpec(0.05, 0.0068, 0.007)
    big = body.CavitySpec(0.10, 0.0068, 0.007)
    assert small.helmholtz_rigid / big.helmholtz_rigid == pytest.approx(np.sqrt(2.0), rel=0.001)


def test_helmholtz_scales_with_hole_area():
    """При росте площади эфов растёт и площадь, и концевая поправка."""
    narrow = body.CavitySpec(0.108, 0.004, 0.007)
    wide = body.CavitySpec(0.108, 0.008, 0.007)
    assert wide.helmholtz_rigid > narrow.helmholtz_rigid
    # длина пробки ~ sqrt(A), поэтому зависимость слабее чистого sqrt(A)
    assert wide.helmholtz_rigid / narrow.helmholtz_rigid < np.sqrt(2.0)


def test_slot_correction_is_smaller_than_circular():
    """У прорези концевая поправка меньше, чем у круга той же площади."""
    circle = body.CavitySpec(0.108, 0.0068, 0.007, hole_shape="circle")
    slot = body.CavitySpec(0.108, 0.0068, 0.007, hole_shape="f-slot")
    assert slot.effective_length < circle.effective_length
    assert slot.helmholtz_rigid > circle.helmholtz_rigid


def test_temperature_raises_pitch_of_air_mode():
    cold = body.CavitySpec(0.108, 0.0068, 0.007, temp_c=5.0)
    warm = body.CavitySpec(0.108, 0.0068, 0.007, temp_c=30.0)
    assert warm.helmholtz_rigid > cold.helmholtz_rigid


# ─────────────────────────────── связанный корпус


def test_air_mode_is_identifiable(cb_modes):
    """A0 опознаётся по доле энергии в воздухе, а не по номеру моды."""
    assert cb_modes.air_fraction.max() > 0.7
    assert np.sum(cb_modes.air_fraction > 0.5) == 1, "воздушная мода должна быть одна"


def test_plate_compliance_lowers_a0(cb_body, cb_modes):
    """Податливые деки добавляются к податливости воздуха, и A0 падает."""
    rigid = cb_body.cavity.helmholtz_rigid
    assert cb_modes.a0() < rigid, "связь с деками обязана опустить A0"
    assert cb_modes.a0() > 0.5 * rigid, "падение вдвое и больше — модель разошлась"


def test_disabling_air_coupling_restores_rigid_helmholtz(cb_body):
    comp = body.BodyCompiler(cb_body)
    uncoupled = comp.compile(couple_air=False)
    assert uncoupled.a0() == pytest.approx(cb_body.cavity.helmholtz_rigid, rel=0.001)


def test_soundpost_stiffens_the_body(cb_body):
    comp = body.BodyCompiler(cb_body)
    with_post = comp.compile()
    without = comp.compile(couple_post=False)
    assert with_post.freqs[0] > without.freqs[0], "душка обязана поднимать частоты"


def test_soundpost_position_matters(cb_body):
    """Сдвиг душки на 15 мм обязан менять моды — и не на порядок."""
    base = body.BodyCompiler(cb_body).compile()
    moved = body.BodySpec(
        top=cb_body.top,
        back=cb_body.back,
        cavity=cb_body.cavity,
        soundpost=body.SoundpostSpec(
            cb_body.soundpost.x + 0.015,
            cb_body.soundpost.y,
            cb_body.soundpost.diameter,
            cb_body.soundpost.young,
            cb_body.soundpost.rib_height,
        ),
        bridge=cb_body.bridge,
        n_plate_modes=cb_body.n_plate_modes,
    )
    shifted = body.BodyCompiler(moved).compile()
    rel = np.abs(shifted.freqs[:6] / base.freqs[:6] - 1.0)
    assert np.max(rel) > 1e-4, "сдвиг душки не повлиял вообще — связь не подключена"
    assert np.max(rel) < 0.5, f"сдвиг на 15 мм перевернул корпус: {np.round(rel, 3)}"


def test_damping_is_positive_and_grows_with_frequency(cb_modes):
    assert np.all(cb_modes.alphas > 0.0)
    lo = cb_modes.alphas[:4].mean()
    hi = cb_modes.alphas[-4:].mean()
    assert hi > lo


def test_radiation_carries_energy_away(cb_modes):
    """Излучение — это потеря: что прозвучало, то из моды ушло.

    Без этого члена добротности выходили за сотню, и корпус «орёл» секундами
    после снятия смычка. Монопольное излучение считается из того, что
    компилятор уже знает: объёмного смещения и массы моды. Два следствия:
    ни одна мода не звенит дольше восьми секунд, и моды с сильным
    монопольным моментом затухают быстрее немых.
    """
    t60 = 6.0 * np.log(10.0) / cb_modes.alphas
    worst = int(np.argmax(t60))
    assert t60[worst] < 8.0, (
        f"мода {cb_modes.freqs[worst]:.1f} Гц звенит {t60[worst]:.1f} с — "
        "корпус не теряет энергию на излучение"
    )

    monopole = np.abs(cb_modes.volume_weight) / np.sqrt(np.maximum(cb_modes.modal_mass, 1e-30))
    loud = monopole > np.median(monopole)
    q = np.pi * cb_modes.freqs / cb_modes.alphas
    assert q[loud].max() < q[~loud].max(), "излучающие моды обязаны затухать быстрее немых"


def test_bridge_rocking_depends_on_mass_and_waist():
    heavy = body.BridgeSpec(0.120, 0.180, 0.110, 0.024, 11e9)
    light = body.BridgeSpec(0.060, 0.180, 0.110, 0.024, 11e9)
    assert light.rocking_hz > heavy.rocking_hz
    thin = body.BridgeSpec(0.082, 0.180, 0.110, 0.016, 11e9)
    thick = body.BridgeSpec(0.082, 0.180, 0.110, 0.032, 11e9)
    assert thick.rocking_hz > thin.rocking_hz


# ─────────────────────────────── сверка с известным инструментом


def violin_body() -> body.BodySpec:
    """Скрипка по справочным размерам — внешний репер для компилятора."""
    spruce = plate.Orthotropic(420.0, 11.5e9, 0.71e9, 0.62e9, 0.37, 0.011, 0.15)
    maple = plate.Orthotropic(650.0, 11.0e9, 1.90e9, 1.10e9, 0.39, 0.008, 0.12)
    out = plate.violin_outline(0.355, 0.168, 0.112, 0.208)
    edge = passport.rib_edge_stiffness(maple, 0.0012, 0.030)
    bar = plate.BassBar(spruce, 0.270, 0.011, 0.002, 0.006, -0.018)
    top = plate.PlateSpec(spruce, out, plate.ThicknessMap(0.0028, 0.0024, 0.0021), 0.015, edge, bar, 0.1)
    back = plate.PlateSpec(maple, out, plate.ThicknessMap(0.0042, 0.0032, 0.0025), 0.014, edge, None, 0.1)
    return body.BodySpec(
        top,
        back,
        body.CavitySpec(0.00195, 0.00090, 0.0028),
        body.SoundpostSpec(0.017, -0.018, 0.006, 11.5e9, 0.030),
        body.BridgeSpec(0.0022, 0.033, 0.036, 0.0042, 11e9),
        n_plate_modes=8,
    )


def test_violin_a0_is_in_published_range():
    """У скрипки A0 ~275 Гц. Компилятор не обязан попасть точно, но обязан
    не промахнуться в разы — иначе физика корпуса неверна в основе."""
    m = body.BodyCompiler(violin_body()).compile()
    assert 200.0 < m.a0() < 320.0, f"A0 скрипки вышла {m.a0():.0f} Гц"


def test_violin_plate_modes_land_near_b1_range():
    """Первые пластинчатые моды скрипки лежат в районе 400–600 Гц (B1−/B1+)."""
    m = body.BodyCompiler(violin_body()).compile()
    plate_modes = m.freqs[m.air_fraction < 0.2]
    in_band = plate_modes[(plate_modes > 350.0) & (plate_modes < 700.0)]
    assert len(in_band) >= 2, f"в полосе B1 нет мод: {np.round(plate_modes[:6], 0)}"


def test_contrabass_lands_in_plausible_bands(cb_modes):
    """Провизорная проверка масштаба: A0 у контрабаса 45–70 Гц, первые
    пластинчатые моды 70–160 Гц. Жёсткий допуск — после измерений в M6."""
    assert 45.0 < cb_modes.a0() < 70.0, f"A0 контрабаса {cb_modes.a0():.1f} Гц"
    plates = cb_modes.freqs[cb_modes.air_fraction < 0.2]
    assert np.sum((plates > 70.0) & (plates < 160.0)) >= 3
