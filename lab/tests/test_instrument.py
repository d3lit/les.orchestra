"""M2: связь струн с корпусом. Главная веха — волчья нота.

Волк здесь никем не запрограммирован. Струны и корпус собираются в одну задачу
на собственные значения; когда собственная частота струны подходит к сильному
резонансу корпуса, моды гибридизуются, энергия перестаёт быть «струнной» и
уходит в корпус, где потери на порядок выше. Тест меряет ровно это и сверяет
с контрольным прогоном, где связь через подставку выключена.
"""

import numpy as np
import pytest

from orch import instrument, passport, schema

from pathlib import Path

CONTRABASS = Path(__file__).resolve().parents[1].parent / "instruments" / "contrabass.orch.toml"
FS = 48000.0


@pytest.fixture(scope="module")
def parts():
    inst = schema.load(CONTRABASS)
    return inst.strings, passport.body_spec(inst, n_plate_modes=8)


@pytest.fixture(scope="module")
def body_freqs(parts):
    from orch import body

    return body.BodyCompiler(parts[1]).compile().freqs


def single(parts, **kw):
    strings, bspec = parts
    return instrument.InstrumentCompiler([strings[3]], bspec, n_string_modes=40, f_max=2000.0, **kw)


def string_mode_at(ci, f0: float) -> tuple[float, float, float]:
    """Частота, затухание и доля энергии струны для моды, ближайшей к f0."""
    frac = ci.string_energy_fraction(0)
    near = np.argsort(np.abs(ci.freqs - f0))[:3]
    j = near[int(np.argmax(frac[near]))]
    return float(ci.freqs[j]), float(ci.alphas[j]), float(frac[j])


# ─────────────────────────────── базовая корректность


def test_uncoupled_string_reproduces_analytic_partials(parts):
    """Без связи связанная задача обязана вернуть ровно моды одиночной струны."""
    from orch import physics

    strings, _ = parts
    spec = strings[3]
    ci = single(parts).compile(couple_bridge=False)
    frac = ci.string_energy_fraction(0)
    got = np.sort(ci.freqs[frac > 0.99])[:10]
    want = physics.partial_freqs(spec.f0, spec.B, np.arange(1, 11))
    assert np.max(np.abs(got / want - 1.0)) < 1e-6


def test_everything_is_stable(parts):
    ci = single(parts).compile()
    assert np.all(np.isfinite(ci.freqs))
    assert np.all(ci.freqs >= 0.0)
    assert np.all(ci.alphas > 0.0), "отрицательное затухание — система самовозбудится"


def test_coupling_shifts_string_partials(parts):
    """Подвижная подставка обязана сдвинуть собственные частоты струны."""
    free = single(parts).compile(couple_bridge=False)
    tied = single(parts).compile()
    f_free = np.sort(free.freqs[free.string_energy_fraction(0) > 0.9])[:5]
    f_tied = np.sort(tied.freqs[tied.string_energy_fraction(0) > 0.9])[:5]
    assert np.max(np.abs(f_tied / f_free - 1.0)) > 1e-5


# ─────────────────────────────── волчья нота


def test_wolf_emerges_at_a_body_resonance(parts, body_freqs):
    """DoD M2: при развёртке по высоте энергия струны проваливается в корпус,
    и провал приходится на резонанс корпуса, а не куда попало."""
    comp = single(parts)
    pitches = np.arange(40.0, 95.0, 1.0)
    frac = np.array([string_mode_at(comp.compile(tunings=[f]), f)[2] for f in pitches])

    worst = pitches[int(np.argmin(frac))]
    assert frac.min() < 0.75, f"нигде нет заметной гибридизации, минимум {frac.min():.2f}"

    resonances = body_freqs[(body_freqs > 38.0) & (body_freqs < 97.0)]
    assert len(resonances) > 0
    distance = np.min(np.abs(resonances - worst))
    semitone = worst * (2 ** (1 / 12) - 1)
    assert distance < 2.0 * semitone, (
        f"волк встал на {worst:.1f} Гц, а резонансы корпуса на "
        f"{np.round(resonances, 1)} — это не совпадение, а ошибка связи"
    )


def test_wolf_raises_damping_of_the_fundamental(parts, body_freqs):
    """На волке основной тон затухает заметно быстрее, чем по соседству."""
    comp = single(parts)
    target = float(body_freqs[(body_freqs > 40.0) & (body_freqs < 95.0)][0])

    on_wolf = string_mode_at(comp.compile(tunings=[target]), target)[1]
    away = np.mean(
        [
            string_mode_at(comp.compile(tunings=[target * r]), target * r)[1]
            for r in (0.80, 1.25)
        ]
    )
    assert on_wolf > 1.5 * away, f"затухание на волке {on_wolf:.2f} против {away:.2f} рядом"


def test_no_wolf_without_coupling(parts):
    """Контроль: без связи через подставку энергия остаётся в струне везде."""
    comp = single(parts)
    pitches = np.arange(40.0, 95.0, 2.0)
    frac = np.array(
        [string_mode_at(comp.compile(tunings=[f], couple_bridge=False), f)[2] for f in pitches]
    )
    assert frac.min() > 0.99, f"без связи энергия всё равно утекает: {frac.min():.3f}"


# ─────────────────────────────── симпатический резонанс


def test_plucking_one_string_excites_the_others(parts):
    """Все струны сидят на общей подставке, поэтому симпатика получается сама."""
    strings, bspec = parts
    comp = instrument.InstrumentCompiler(strings, bspec, n_string_modes=30, f_max=1200.0)

    tied = comp.compile()
    amps = tied.pluck_state(3, beta=0.12, width=0.018)
    energy_elsewhere = sum(
        float(np.sum(amps**2 * tied.string_energy_fraction(i))) for i in (0, 1, 2)
    )
    energy_plucked = float(np.sum(amps**2 * tied.string_energy_fraction(3)))
    assert energy_elsewhere > 0.0
    assert energy_elsewhere / energy_plucked > 1e-6

    free = comp.compile(couple_bridge=False)
    amps_free = free.pluck_state(3, beta=0.12, width=0.018)
    leak_free = sum(
        float(np.sum(amps_free**2 * free.string_energy_fraction(i))) for i in (0, 1, 2)
    )
    assert leak_free < 1e-12, "без связи симпатики быть не может"


# ─────────────────────────────── рендер


def test_render_produces_finite_decaying_audio(parts):
    ci = single(parts).compile()
    y = ci.render_pluck(FS, int(1.0 * FS), string=0)
    assert np.all(np.isfinite(y))
    assert np.max(np.abs(y)) > 0.0
    head = np.max(np.abs(y[: int(0.1 * FS)]))
    tail = np.max(np.abs(y[-int(0.1 * FS) :]))
    assert tail < head


def test_bridge_pickup_differs_from_radiation(parts):
    ci = single(parts).compile()
    a = ci.render_pluck(FS, 4096, pickup="bridge")
    b = ci.render_pluck(FS, 4096, pickup="radiation")
    assert not np.allclose(a / np.max(np.abs(a)), b / np.max(np.abs(b)), atol=1e-6)
