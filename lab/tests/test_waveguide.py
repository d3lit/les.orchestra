"""M3: волноводная струна под смычком. Здесь движение Гельмгольца ЕСТЬ.

Главный критерий — не счётчик срывов (он ловит вторичные срывы от отражений),
а доля времени в прилипании: у движения Гельмгольца она равна ровно `1 − beta`.
Это жёсткая кинематическая связь, подогнать её нечем, и она проверяется при
двух разных позициях смычка.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from orch import bow, schema, string, waveguide

CONTRABASS = Path(__file__).resolve().parents[1].parent / "instruments" / "contrabass.orch.toml"
FS = 48000.0
ROSIN = bow.Rosin(0.85, 0.28, 0.02)


@pytest.fixture(scope="module")
def spec():
    base = schema.load(CONTRABASS).strings[3]
    # damp_int по добротности стальной оплетённой струны: Q ~ 1000 на 1 кГц
    return string.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 2.8e-6, base.length
    )


def play(spec, force, beta, velocity=0.05, seconds=3.0):
    bs = waveguide.BowedString(
        spec, FS, bow.BowGesture(force=force, velocity=velocity, beta=beta, rosin=ROSIN)
    )
    out = bs.render(int(seconds * FS))
    return bs, out


def settled(x, tail=0.8):
    """Последние tail секунд.

    Захват Гельмгольца занимает до полутора секунд, и классификация режима по
    более раннему участку неустойчива: один и тот же прижим при прогоне 1.8 с и
    2.0 с даёт разные ответы. Поэтому прогон 3 с, анализ последних 0.8 с.
    """
    return x[-int(tail * FS) :]


def slips_per_period(slip, f0, tail=0.8):
    s = settled(slip, tail)
    st = np.abs(s) < 1e-12
    onsets = np.flatnonzero(st[:-1] & ~st[1:])
    return len(onsets) / (len(s) / FS * f0)


def in_helmholtz(spec, force, beta):
    """Критерий двойной: ровно один срыв за период И верная кинематика.

    Одной доли прилипания мало — она попадает в цель и при двойном срыве.
    """
    bs, _ = play(spec, force, beta)
    s = settled(bs.contact_slip)
    st = np.abs(s) < 1e-12
    slips = len(np.flatnonzero(st[:-1] & ~st[1:])) / (len(s) / FS * spec.f0)
    return 0.9 < slips < 1.1 and abs(st.mean() - (1.0 - beta)) < 0.02


def force_grid(beta, nodes, span):
    """Логарифмическая сетка прижима вокруг ожидаемого F ~ beta^-2.

    Сетка относительная: разрешение при каждой beta одинаково, поэтому
    квантование не подделывает сравнение областей между позициями.
    """
    centre = 1.6 * (0.09 / beta) ** 2
    return np.exp(np.linspace(math.log(centre / span), math.log(centre * span), nodes))


def refine_edge(spec, beta, bad, good, steps=6):
    """Уточнить границу области делением пополам по логарифму прижима."""
    for _ in range(steps):
        mid = math.sqrt(bad * good)
        if in_helmholtz(spec, mid, beta):
            good = mid
        else:
            bad = mid
    return math.sqrt(bad * good)


def wedge_width(spec, beta):
    """Отношение верхней границы прижима к нижней при данной позиции."""
    grid = force_grid(beta, nodes=20, span=6.0)
    flags = [in_helmholtz(spec, float(f), beta) for f in grid]
    assert sum(flags) >= 2, f"при beta={beta} область не найдена"
    lo = flags.index(True)
    hi = len(flags) - 1 - flags[::-1].index(True)
    f_min = refine_edge(spec, beta, float(grid[lo - 1]), float(grid[lo])) if lo else float(grid[0])
    f_max = (
        refine_edge(spec, beta, float(grid[hi + 1]), float(grid[hi]))
        if hi < len(grid) - 1
        else float(grid[-1])
    )
    return f_max / f_min


# ─────────────────────────────── геометрия волновода


def test_admittance_is_exactly_wave_value(spec):
    """Главное преимущество волновода: проводимость точная, без усечения.

    Модальный банк её только приближал — 0.34 от нужной при 100 модах
    (docs/DECISIONS.md #4).
    """
    wg = waveguide.BowedWaveguide(spec, FS, beta=0.0909)
    z = math.sqrt(spec.tension * spec.mu)
    assert wg.admittance == pytest.approx(1.0 / (2.0 * z), rel=1e-15)


def test_loop_length_matches_the_pitch(spec):
    """Сумма участков и задержки фильтра обязана дать ровно период."""
    wg = waveguide.BowedWaveguide(spec, FS, beta=0.0909)
    total = 2.0 * (wg.len_a + wg.len_b) + wg.loss.delay
    assert total == pytest.approx(FS / spec.f0, rel=1e-9)


def test_bow_position_is_measured_on_the_physical_string(spec):
    """Позиция смычка — доля ФИЗИЧЕСКОЙ струны, а не укороченной полупетли.

    Фаза скольжения длится 2*len_b (обход угла до подставки и обратно), поэтому
    именно это отношение к периоду обязано равняться beta. Если поделить по beta
    уже укороченную на задержку фильтра полупетлю, доля прилипания уедет с
    1 − beta на 1 − beta*(1 − задержка/период).
    """
    for beta in (0.05, 0.12, 0.25):
        wg = waveguide.BowedWaveguide(spec, FS, beta=beta)
        assert 2.0 * wg.len_b / wg._round_trip == pytest.approx(beta, rel=1e-9)


def test_loop_is_passive(spec):
    """Фильтр потерь обязан быть строго меньше единицы всюду: иначе петля заведётся."""
    from scipy import signal

    wg = waveguide.BowedWaveguide(spec, FS, beta=0.0909)
    _, h = signal.freqz(wg.loss.taps, worN=4096)
    assert np.max(np.abs(h)) < 1.0


def test_loss_filter_damps_high_frequencies_hard(spec):
    """Однополюсного фильтра здесь не хватало, и это стоило вехи.

    У басовой струны петлевое усиление падает почти до нуля к 20 кГц. Если верх
    в петле не умирает, скорость в точке смычка дребезжит и фаза скольжения
    рассыпается на микросрывы.
    """
    from scipy import signal

    from orch import physics

    wg = waveguide.BowedWaveguide(spec, FS, beta=0.0909)
    for f in (spec.f0, 500.0, 2000.0, 6000.0):
        w = 2.0 * math.pi * f / FS
        _, h = signal.freqz(wg.loss.taps, worN=[w])
        want = physics.loop_gain(f, spec.f0, spec.damp_air, spec.damp_int)
        assert abs(h[0]) == pytest.approx(want, abs=0.06), f"на {f} Гц"

    _, h_hi = signal.freqz(wg.loss.taps, worN=[2.0 * math.pi * 12000.0 / FS])
    assert abs(h_hi[0]) < 0.05, "верх обязан умирать за обход"


def test_rigid_bridge_inverts_the_wave():
    t = waveguide.BridgeTermination(admittance=0.0)
    assert t.reflect(0.7, 3.47) == pytest.approx(-0.7)


def test_compliant_bridge_absorbs(spec):
    """Податливая подставка отражает слабее жёсткой — часть энергии уходит в корпус."""
    z = math.sqrt(spec.tension * spec.mu)
    rigid = waveguide.BridgeTermination(0.0).reflect(1.0, z)
    soft = waveguide.BridgeTermination(0.02).reflect(1.0, z)
    assert abs(soft) < abs(rigid)


def test_impulse_response_is_a_comb_at_f0(spec):
    """Волновод обязан резонировать на основном тоне и его обертонах."""
    wg = waveguide.BowedWaveguide(spec, FS, beta=0.0909)
    n = int(1.0 * FS)
    out = np.empty(n)
    for i in range(n):
        _, va, vb = wg.free_velocity()
        out[i] = wg.step(1000.0 if i == 0 else 0.0, va, vb)

    mag = np.abs(np.fft.rfft(out * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / FS)
    band = (freqs > 200.0) & (freqs < 1000.0)
    idx = np.flatnonzero(band)[np.argsort(mag[band])[::-1][:12]]
    spacing = np.diff(np.sort(freqs[idx]))
    spacing = spacing[spacing > 1.0]
    assert np.median(spacing) == pytest.approx(spec.f0, rel=0.05)


# ─────────────────────────────── движение Гельмгольца


#: (позиция смычка, прижим) из середины измеренной области Шелленга.
HELMHOLTZ = [(0.09, 1.6), (0.16, 0.8)]


@pytest.mark.parametrize("beta,force", HELMHOLTZ)
def test_helmholtz_stick_fraction_matches_kinematics(spec, beta, force):
    """DoD M3: доля прилипания при движении Гельмгольца равна ровно 1 − beta.

    Это жёсткая кинематика, а не подгоняемый параметр: за период струна едет со
    смычком долю (1 − beta) времени и срывается на долю beta.
    """
    bs, _ = play(spec, force, beta)
    stick = float(np.mean(np.abs(settled(bs.contact_slip)) < 1e-12))
    assert stick == pytest.approx(1.0 - beta, abs=0.02), f"beta={beta}, прижим={force} Н"


@pytest.mark.parametrize("beta,force", HELMHOLTZ)
def test_helmholtz_is_periodic_at_the_fundamental(spec, beta, force):
    bs, _ = play(spec, force, beta)
    f, corr = waveguide.periodicity(bs.contact_slip, FS)
    assert f == pytest.approx(spec.f0, rel=0.02)
    assert corr > 0.85, f"корреляция {corr:.2f} — движение не установилось"


def test_one_slip_per_period_holds_across_the_playable_wedge(spec):
    """Один срыв за период — свойство ОБЛАСТИ, а не одной точки.

    Раньше здесь стояла одна точка (beta 0.09, прижим 1.6 Н). Она проходила не
    потому, что модель чиста, а потому, что попадала мимо островка двойного
    срыва: у точечного смычка вторичные срывы от отражений гасить нечем (см.
    docstring `WideBow`), и островки разбросаны по всему пространству прижима.
    Жёсткий контакт двоит ровно так же — при beta 0.09 и 1.2 Н даёт 2.03 срыва,
    при 2.5 Н — 3.00, обе точки внутри сертифицированной области. Подробно и с
    числами: docs/DECISIONS.md #20.

    Сетка нарочно сгущена к середине области: у края режим маргинален по
    определению, и мерить там чистоту Гельмгольца бессмысленно.

    Измерено 11/12; контроль — канифоль без срыва (mu_s = mu_d) не даёт
    области ни при одной позиции, то есть метрика не пустая.
    """
    clean = total = 0
    for beta in (0.05, 0.09, 0.16):
        grid = force_grid(beta, nodes=12, span=4.0)
        flags = [in_helmholtz(spec, float(f), beta) for f in grid]
        ok = [float(f) for f, k in zip(grid, flags) if k]
        assert len(ok) >= 2, f"при beta={beta} область не найдена"
        inside = [k for f, k in zip(grid, flags) if min(ok) <= f <= max(ok)]
        clean += sum(inside)
        total += len(inside)

    assert clean / total > 0.75, f"один срыв лишь на {clean}/{total} узлов клина"


def _wide(spec, force, beta, width, seconds=2.2):
    bs = waveguide.WideBowedString(
        spec,
        FS,
        bow.BowGesture(force=force, velocity=0.05, beta=beta, width=width, rosin=ROSIN),
    )
    out = bs.render(int(seconds * FS))
    return bs, out


def _slips_smoothed(slip, f0, frac=0.2):
    """Счёт срывов по средней скорости ленты: абсолютный ноль там не бывает."""
    s = settled(slip)
    thr = frac * np.percentile(np.abs(s), 95)
    st = np.abs(s) < thr
    onsets = np.flatnonzero(st[:-1] & ~st[1:])
    return len(onsets) / (len(s) / FS * f0)


def test_single_hair_point_matches_point_contact(spec):
    """N = 1 на ленте — тот же контакт, что BowedString, первые отсчёты."""
    n = int(0.05 * FS)
    g = bow.BowGesture(force=4.6, velocity=0.05, beta=0.0909, width=0.0, rosin=ROSIN)
    point = waveguide.BowedString(spec, FS, g)
    wide = waveguide.WideBowedString(spec, FS, g)
    yp = point.render(n)
    yw = wide.render(n)
    assert wide.bow_patch.n == 1
    err = np.max(np.abs(yp - yw))
    assert err < 1e-9, f"расхождение {err}"


def test_eight_mm_ribbon_cleans_the_double_slip_island(spec):
    """На островке 1.6 Н / beta 0.09 точка двоит, лента 8 мм — почти один срыв.

    14 мм (дефолт тембра) островок не снимает, 8 мм снимает. Ширину плагина
    не двигаем: это про режим, не про яркость (docs/DECISIONS.md #20).
    """
    point, _ = play(spec, 1.6, 0.09, seconds=2.2)
    s = settled(point.contact_slip)
    st = np.abs(s) < 1e-12
    point_slips = len(np.flatnonzero(st[:-1] & ~st[1:])) / (len(s) / FS * spec.f0)
    assert point_slips > 1.5, f"точка уже не двоит: {point_slips:.3f}"

    wide, _ = _wide(spec, 1.6, 0.09, width=0.008)
    assert wide.bow_patch.n == 4
    wide_slips = _slips_smoothed(wide.contact_slip, spec.f0)
    assert 0.9 < wide_slips < 1.3, f"лента 8 мм: {wide_slips:.3f} срыва"


def test_slip_phase_lasts_beta_of_the_period(spec):
    """Длина самой фазы скольжения обязана быть примерно beta*T."""
    beta = 0.09
    bs, _ = play(spec, 1.6, beta)
    s = settled(bs.contact_slip)
    st = np.abs(s) < 1e-12
    d = np.diff(st.astype(int))
    starts = np.flatnonzero(d == -1) + 1
    ends = np.flatnonzero(d == 1) + 1
    if len(ends) and len(starts) and ends[0] < starts[0]:
        ends = ends[1:]
    k = min(len(starts), len(ends))
    runs = (ends[:k] - starts[:k])
    assert len(runs) > 3
    assert runs.max() == pytest.approx(beta * FS / spec.f0, rel=0.25)


# ─────────────────────────────── режимы вокруг Гельмгольца


def test_too_little_force_breaks_helmholtz(spec):
    """Недостаток прижима: струна не успевает проехать со смычком положенное.

    Содержательное утверждение здесь не «не липнет вовсе», а «липнет заметно
    меньше, чем требует кинематика Гельмгольца» — это и есть поверхностный звук.
    """
    beta = 0.09
    bs, _ = play(spec, 0.08, beta)
    stick = float(np.mean(np.abs(settled(bs.contact_slip)) < 1e-12))
    assert stick < (1.0 - beta) - 0.3, f"прилипание {stick:.2f} против {1 - beta:.2f}"


def test_too_much_force_over_presses(spec):
    """Перегрузка: струна липнет дольше, чем допускает кинематика Гельмгольца."""
    beta = 0.09
    bs, _ = play(spec, 30.0, beta)
    stick = float(np.mean(np.abs(settled(bs.contact_slip)) < 1e-12))
    assert stick > (1.0 - beta) + 0.03


def test_render_is_finite_and_bounded(spec):
    bs, out = play(spec, 5.0, 0.0909)
    assert np.all(np.isfinite(out))
    assert np.all(np.isfinite(bs.contact_force))
    assert np.max(np.abs(bs.contact_force)) <= 0.85 * 5.0 * 1.001


# ─────────────────────────────── связь с корпусом и излучение


@pytest.fixture(scope="module")
def body_parts():
    from orch import body, passport, plate

    inst = schema.load(CONTRABASS)
    bspec = passport.body_spec(inst, n_plate_modes=40, order=12, quad=80)
    return body.BodyCompiler(bspec).compile(), plate.polygon_area(bspec.top.outline)


def test_body_instantaneous_admittance_is_the_bridge_mass(spec, body_parts):
    """Мгновенная проводимость корпуса — это приведённая масса подставки.

    На масштабе одного отсчёта успевает отозваться только локальная масса,
    поэтому Y = 1/(m fs) и от числа мод дек она не зависит. Проверено: 10 и 50
    мод деки дают одно и то же число.
    """
    bm, _ = body_parts
    bt = waveguide.ModalBodyTermination(bm, FS)
    assert bt.admittance == pytest.approx(1.0 / (0.082 / 3.0 * FS), rel=0.05)


def test_body_makes_the_bridge_slightly_compliant(spec, body_parts):
    """Подставка почти жёсткая: Y*Z много меньше единицы — так и должно быть."""
    bm, _ = body_parts
    bt = waveguide.ModalBodyTermination(bm, FS)
    z = math.sqrt(spec.tension * spec.mu)
    assert 1e-4 < bt.admittance * z < 0.05


def test_helmholtz_survives_body_coupling(spec, body_parts):
    """Подключение корпуса не должно ломать движение Гельмгольца."""
    bm, area = body_parts
    g = bow.BowGesture(force=5.0, velocity=0.05, beta=0.0909, width=0.0002, rosin=ROSIN)
    bi = waveguide.BowedInstrument(spec, bm, FS, g, body_area=area)
    bi.render(int(0.8 * FS))
    assert waveguide.stick_fraction(bi.contact_slip) == pytest.approx(1.0 - 0.0909, abs=0.025)


def test_wide_bow_darkens_the_tone(spec, body_parts):
    """Широкая лента волоса размазывает угол Гельмгольца и режет верх."""
    bm, area = body_parts

    def centroid(width):
        g = bow.BowGesture(force=4.0, velocity=0.05, beta=0.0909, width=width, rosin=ROSIN)
        cls = waveguide.WideBowedInstrument
        bi = cls(spec, bm, FS, g, body_area=area)
        y = bi.render(int(1.0 * FS))
        seg = y[int(0.5 * len(y)) :]
        mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / FS)
        return float(np.dot(mag, freqs) / mag.sum())

    # Две настоящие ленты, не «почти точка»: N=1 больше не укорачивает участки,
    # и сравнение с 0.2 мм меряло строй, а не размазывание угла.
    assert centroid(0.020) < centroid(0.008)


def test_wide_bow_keeps_the_tone_harmonic(spec, body_parts):
    """Тон остаётся почти чисто гармоническим.

    Порог 0.93, а не 0.99: верхняя ветвь излучения подмешивает призвук корпуса
    между гармониками — у настоящего смычкового инструмента он тоже есть.
    На одном монополе доля была 0.998, но там и звук был глухой.
    """
    bm, area = body_parts
    g = bow.BowGesture(force=4.0, velocity=0.05, beta=0.0909, width=0.014, rosin=ROSIN)
    bi = waveguide.WideBowedInstrument(spec, bm, FS, g, body_area=area)
    y = bi.render(int(1.2 * FS))

    seg = y[int(0.5 * len(y)) :]
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / FS)
    bw = 3.0 * (freqs[1] - freqs[0])
    harmonic = 0.0
    for k in range(1, 400):
        f = k * spec.f0
        if f > FS / 2 - 100:
            break
        harmonic += float(np.sum(mag[(freqs > f - bw) & (freqs < f + bw)] ** 2))
    assert harmonic / float(np.sum(mag**2)) > 0.93


def test_two_band_radiation_is_brighter_than_monopole(spec, body_parts):
    """Одного монополя мало: выше ka = 1 деки излучают напрямую.

    Без второй ветви энергия выше 1 кГц падала в ноль при любом числе мод —
    высокие моды объёма почти не смещают.
    """
    from orch import body as body_mod

    bm, area = body_parts
    g = bow.BowGesture(force=4.0, velocity=0.05, beta=0.0909, width=0.014, rosin=ROSIN)
    bi = waveguide.WideBowedInstrument(spec, bm, FS, g, body_area=area)
    bi.render(int(1.0 * FS))

    # одно и то же движение корпуса, две модели излучения
    two_band = body_mod.Radiation(FS, area).process(bi.body_volume, bi.bridge_velocity)
    mono = body_mod.Radiation(FS, area).process(bi.body_volume)

    def centroid(y):
        seg = y[int(0.5 * len(y)) :]
        mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / FS)
        return float(np.dot(mag, freqs) / mag.sum())

    assert centroid(two_band) > 2.0 * centroid(mono)


def test_radiation_crossover_follows_body_size():
    """Частота перехода задана геометрией корпуса, а не подобрана."""
    from orch import body as body_mod

    big = body_mod.Radiation(FS, 0.525)  # контрабас
    small = body_mod.Radiation(FS, 0.045)  # скрипка
    assert small.cutoff > big.cutoff
    assert 100.0 < big.cutoff < 200.0


# ─────────────────────────────── диаграмма Шелленга


SCHELLENG = [(0.05, 0.950), (0.09, 0.910), (0.16, 0.840)]
FORCE_GRID = np.exp(np.linspace(math.log(0.2), math.log(24.0), 30))


def helmholtz_band(spec, beta, forces):
    """Границы области устойчивого Гельмгольца по прижиму при данной позиции."""
    ok = [float(f) for f in forces if in_helmholtz(spec, float(f), beta)]
    return (min(ok), max(ok)) if len(ok) >= 2 else None


@pytest.mark.parametrize("beta,expected_stick", SCHELLENG)
def test_helmholtz_band_exists_at_each_position(spec, beta, expected_stick):
    """При каждой позиции смычка есть ДИАПАЗОН прижима, дающий Гельмгольца."""
    band = helmholtz_band(spec, beta, FORCE_GRID)
    assert band is not None, f"при beta={beta} область не найдена"
    assert band[1] > band[0], "область должна быть диапазоном, а не точкой"


def test_schelleng_minimum_force_scales_as_inverse_beta_squared(spec):
    """DoD M3: F_min ~ beta^-2 — классический результат Шелленга.

    Подогнать это нечем: показатель считается по трём независимым позициям,
    в каждой область находится сканированием по прижиму, а критерий области —
    совпадение доли прилипания с кинематическим 1 − beta.
    """
    betas, mins, maxs = [], [], []
    for beta in (0.05, 0.09, 0.16):
        band = helmholtz_band(spec, beta, FORCE_GRID)
        assert band is not None, f"beta={beta}"
        betas.append(beta)
        mins.append(band[0])
        maxs.append(band[1])

    slope_min = np.polyfit(np.log(betas), np.log(mins), 1)[0]
    slope_max = np.polyfit(np.log(betas), np.log(maxs), 1)[0]
    assert -2.6 < slope_min < -1.5, f"F_min ~ beta^{slope_min:.2f}, ждём около -2"
    assert -1.9 < slope_max < -0.7, f"F_max ~ beta^{slope_max:.2f}, ждём около -1"
    assert slope_min < slope_max, "нижняя граница обязана падать круче верхней"


def test_playable_wedge_narrows_toward_the_bridge(spec):
    """Sul ponticello играть труднее: область по прижиму там уже.

    Прямое следствие разных показателей: у подставки нижняя граница подскакивает
    быстрее верхней, и клин сужается. Это то, что музыкант чувствует руками.

    Прежняя версия сканировала обе позиции ОДНОЙ абсолютной сеткой 0.2–24 Н.
    Островки двойного срыва обрезали область у грифа на узле 0.884 Н, обе
    области легли ровно в шесть узлов, и сравнение выродилось в тождество:
    2.28286 против 2.28286 (DECISIONS #20). Здесь сетка привязана к
    ожидаемому beta^-2, поэтому разрешение при обеих позициях одинаково, а
    границы ещё и интерполируются.

    Измерено: 2.330 у подставки против 3.428 у грифа, отношение 1.47.
    """
    near = wedge_width(spec, 0.05)
    far = wedge_width(spec, 0.20)
    assert far / near > 1.2, f"клин не сужается: {near:.3f} у подставки, {far:.3f} у грифа"


# ─────────────────────────────── торсионная волна


def torsional_spec(base, G=0.7e9, q=100.0):
    """Струна с кручением. G подобран так, чтобы скорость торсионной волны была
    в 4–5 раз выше поперечной — как указывают измерения на смычковых струнах."""
    return string.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 1.6e-5,
        base.length, radius=0.00175, shear_modulus=G, torsion_q=q,
    )


def lock_periods(slip, f0, tol=0.08, runs=5):
    """За сколько периодов движение захватывается в устойчивый Гельмгольц."""
    period = FS / f0
    st = np.abs(slip) < 1e-12
    onsets = np.flatnonzero(st[:-1] & ~st[1:])
    if len(onsets) < runs + 3:
        return float("nan")
    good = np.abs(np.diff(onsets) - period) < tol * period
    for k in range(len(good) - runs):
        if good[k : k + runs].all():
            return (onsets[k] / FS) * f0
    return float("nan")


def bow_with_ramp(spec, force, beta, seconds=2.0, ramp=0.01, vf=0.05, stiffness=None):
    bs = waveguide.BowedString(
        spec, FS, bow.BowGesture(force=force, velocity=vf, beta=beta, rosin=ROSIN),
        stiffness=stiffness,
    )
    n = int(seconds * FS)
    t = np.arange(n) / FS
    bs.render(n, force=force, velocity=np.minimum(t / ramp, 1.0) * vf)
    return bs


def test_torsional_speed_is_several_times_the_transverse(spec):
    """Кручение бежит по струне в разы быстрее поперечной волны."""
    base = schema.load(CONTRABASS).strings[3]
    sp = torsional_spec(base)
    c_transverse = math.sqrt(sp.tension / sp.mu)
    assert 3.0 < sp.torsion_speed / c_transverse < 6.0


def test_torsion_adds_admittance_at_the_contact(spec):
    """Поверхность струны движется и поперечно, и от кручения — ветви складываются.

    В поперечную петлю при этом уходит ТОЛЬКО поперечная доля: путать их нельзя.
    """
    base = schema.load(CONTRABASS).strings[3]
    wg = waveguide.BowedWaveguide(torsional_spec(base), FS, beta=0.0909)
    assert wg.torsion is not None
    assert wg.contact_admittance > wg.admittance
    assert wg.contact_admittance == pytest.approx(wg.admittance + wg.torsion.admittance)


def test_torsion_speeds_up_the_attack(spec):
    """Кручение ускоряет захват движения Гельмгольца примерно вдвое.

    Это единственный механизм, который вообще на атаку повлиял: перебор
    скорости смычка, прижима, резкости разгона и затухания струны не дал
    ничего (docs/DECISIONS.md #8).

    ВАЖНО про величину эффекта. Сначала он измерялся как 27 → 1.1 периода, но
    это было следствием ошибки: возвратные волны торсионной линии не попадали
    в решатель трения, и кручение работало как резистивный демпфер. После
    исправления честный результат — 27 → 11 периодов. Ошибка всплыла при
    сверке с Rust-ядром: ради неё сверка и нужна.
    """
    base = schema.load(CONTRABASS).strings[3]

    plain = string.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 1.6e-5, base.length
    )
    stiff = torsional_spec(base, G=79e9)

    slow = lock_periods(bow_with_ramp(plain, 4.6, 0.0909, stiffness=0.0).contact_slip, plain.f0)
    fast = lock_periods(bow_with_ramp(stiff, 4.6, 0.0909, stiffness=0.0).contact_slip, stiff.f0)

    assert not math.isnan(slow) and not math.isnan(fast)
    assert fast < 0.75 * slow, f"с кручением {fast:.1f}, без — {slow:.1f} периодов"


def test_hair_compliance_speeds_up_the_attack(spec):
    """Пружина волоса ускоряет захват: lock_time падает примерно вдвое.

    k = 2.5e6 Н/м подобрана так, что 1 − beta на месте, а автокорреляционный
    захват приходит раньше (docs/DECISIONS.md #8). Жёстче — пружина вырождается
    в точечный контакт; мягче — Гельмгольц не устанавливается.
    """
    rigid = bow_with_ramp(spec, 4.6, 0.0909, stiffness=0.0)
    soft = bow_with_ramp(spec, 4.6, 0.0909, stiffness=waveguide.HAIR_STIFFNESS)
    t_rigid = waveguide.lock_time(rigid.contact_slip, FS, spec.f0)
    t_soft = waveguide.lock_time(soft.contact_slip, FS, spec.f0)
    assert not math.isnan(t_rigid) and not math.isnan(t_soft)
    assert t_soft < 0.80 * t_rigid, f"с пружиной {t_soft:.3f} с, без — {t_rigid:.3f} с"


def test_hair_compliance_keeps_helmholtz_kinematics(spec):
    """Ускорение атаки не куплено ломаным режимом."""
    bs = bow_with_ramp(spec, 4.6, 0.0909, stiffness=waveguide.HAIR_STIFFNESS)
    stick = float(np.mean(np.abs(settled(bs.contact_slip, 0.4)) < 1e-12))
    assert stick == pytest.approx(1.0 - 0.0909, abs=0.02)


def test_torsion_keeps_helmholtz_kinematics(spec):
    """Ускорение атаки не куплено ценой неверного режима: 1 − beta на месте."""
    base = schema.load(CONTRABASS).strings[3]
    bs = bow_with_ramp(torsional_spec(base, G=79e9), 4.6, 0.0909)
    stick = float(np.mean(np.abs(settled(bs.contact_slip, 0.4)) < 1e-12))
    assert stick == pytest.approx(1.0 - 0.0909, abs=0.02)


@pytest.mark.xfail(
    reason="при физически обоснованной торсионной скорости (в 4–5 раз выше "
    "поперечной, G ~ 0.7 ГПа) движение Гельмгольца не устанавливается ни при "
    "каком прижиме в диапазоне 0.5–8 Н. Работает только слабая связь, G ~ 79 ГПа, "
    "где торсионная линия вырождается в короткий широкополосный демпфер. "
    "Помирить это может калибровка по измерениям — docs/DECISIONS.md #9",
    strict=True,
)
def test_realistic_torsional_stiffness_gives_helmholtz(spec):
    base = schema.load(CONTRABASS).strings[3]
    sp = torsional_spec(base, G=0.7e9)
    for force in (0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 3.8, 4.6, 7.0):
        bs = bow_with_ramp(sp, force, 0.0909, seconds=2.5)
        tail = settled(bs.contact_slip, 0.5)
        stick = float(np.mean(np.abs(tail) < 1e-12))
        # Одной доли прилипания мало: она попадает в цель и при многократном
        # срыве. Нужен ещё ровно один срыв за период.
        st = np.abs(tail) < 1e-12
        slips = len(np.flatnonzero(st[:-1] & ~st[1:])) / (len(tail) / FS * sp.f0)
        if abs(stick - 0.909) < 0.02 and 0.9 < slips < 1.1:
            return
    raise AssertionError("область Гельмгольца не найдена")
