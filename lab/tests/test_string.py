"""M1: струна. Критерии готовности из docs/PLAN.md.

Замечание о силе этих тестов: при модальном синтезе частоты обертонов и
декременты задаются полюсами напрямую, поэтому совпадение с физикой не
«случается», а закладывается. Тесты проверяют, что цепочка целиком —
дискретизация полюса, начальные условия, веса съёма, измерительный тракт —
не вносит ошибки, и что измерительный тракт (он же пойдёт на записи
реального инструмента в M6) даёт верный ответ на сигнале с известным ответом.
"""

import numpy as np
import pytest

from orch import analysis, physics, string

FS = 48000.0


def render_pluck(spec, seconds=2.0, beta=0.12, **kw):
    s = string.ModalString(spec, fs=FS, **kw)
    s.pluck(beta=beta)
    return s, s.render(int(seconds * FS))


# ─────────────────────────────── частоты обертонов


def test_partial_frequencies_match_physics(strings):
    """Измеренные частоты обертонов совпадают с f_n = n f0 sqrt(1+B n^2)."""
    for spec in strings:
        _, y = render_pluck(spec, seconds=2.0)
        n = np.arange(1, 25)
        target = physics.partial_freqs(spec.f0, spec.B, n)
        meas = analysis.partial_frequencies(y, FS, target, spacing=spec.f0)
        err = np.nanmax(np.abs(meas / target - 1.0))
        assert err < 1e-3, f"{spec.name}: макс. отн. ошибка частот {err:.2e}"


def test_inharmonicity_within_5_percent(strings):
    """DoD M1: инармоничность, измеренная по выходу, совпадает с заданной EI."""
    for spec in strings:
        _, y = render_pluck(spec, seconds=2.0)
        n = np.arange(1, 25)
        target = physics.partial_freqs(spec.f0, spec.B, n)
        meas = analysis.partial_frequencies(y, FS, target, spacing=spec.f0)
        _, b_fit = analysis.fit_inharmonicity(meas, n)
        rel = abs(b_fit / spec.B - 1.0)
        assert rel < 0.05, f"{spec.name}: B измерено {b_fit:.3e} против {spec.B:.3e} ({rel:.1%})"


def test_partials_are_sharp_not_flat(strings):
    """Жёсткость обязана завышать обертоны. Знак ошибки ловит перепутанную дисперсию."""
    spec = strings[-1]
    _, y = render_pluck(spec, seconds=2.0)
    n = np.arange(12, 25)
    target = physics.partial_freqs(spec.f0, spec.B, n)
    meas = analysis.partial_frequencies(y, FS, target, spacing=spec.f0)
    harmonic = n * spec.f0
    assert np.all(meas > harmonic), "обертоны должны быть выше гармонического ряда"


# ─────────────────────────────── затухание


def test_decay_matches_model(strings):
    """DoD M1: T60 обертонов 1..10 совпадает с моделью потерь в пределах 15 %."""
    for spec in strings:
        _, y = render_pluck(spec, seconds=3.0)
        n = np.arange(1, 11)
        f = physics.partial_freqs(spec.f0, spec.B, n)
        model = physics.alpha(f, spec.damp_air, spec.damp_int)
        for i in range(len(n)):
            meas = analysis.decay_rate(y, FS, f[i], spacing=spec.f0)
            assert np.isfinite(meas), f"{spec.name}: обертон {n[i]} не измерился"
            rel = abs(meas / model[i] - 1.0)
            assert rel < 0.15, (
                f"{spec.name} обертон {n[i]}: alpha измерено {meas:.3f}, "
                f"модель {model[i]:.3f} ({rel:.1%})"
            )


def test_t60_falls_monotonically(strings):
    """Верх умирает быстрее низа — иначе звук будет стеклянным."""
    spec = strings[-1]
    _, y = render_pluck(spec, seconds=3.0)
    n = np.arange(1, 11)
    f = physics.partial_freqs(spec.f0, spec.B, n)
    t60 = [np.log(1000.0) / analysis.decay_rate(y, FS, fi, spacing=spec.f0) for fi in f]
    assert all(t60[i] > t60[i + 1] for i in range(len(t60) - 1)), t60


# ─────────────────────────────── возбуждение


def test_pluck_position_creates_comb_nulls(strings):
    """Щипок в 1/5 длины гасит 5-ю моду — классическая проверка точки возбуждения."""
    spec = strings[-1]
    _, y = render_pluck(spec, seconds=1.0, beta=0.2)
    n = np.array([3, 4, 5, 6, 7])
    target = physics.partial_freqs(spec.f0, spec.B, n)
    win = np.hanning(len(y))
    spec_mag = np.abs(np.fft.rfft(y * win))
    freqs = np.fft.rfftfreq(len(y), 1.0 / FS)
    levels = np.array([spec_mag[np.argmin(np.abs(freqs - f))] for f in target])
    fifth = levels[2]
    neighbours = np.mean([levels[1], levels[3]])
    assert 20.0 * np.log10(neighbours / fifth) > 20.0, (
        f"5-я мода подавлена всего на {20 * np.log10(neighbours / fifth):.1f} дБ"
    )


def test_finger_width_rolls_off_high_modes(strings):
    """Широкий палец не может возбудить моду короче собственного пятна."""
    spec = strings[-1]
    s = string.ModalString(spec, fs=FS)
    n = s.n
    narrow = np.abs(physics.pluck_modal_amplitudes(n, 0.12, 0.005, 0.0))
    wide = np.abs(physics.pluck_modal_amplitudes(n, 0.12, 0.05, 0.0))
    hi = n > 20
    assert np.sum(wide[hi]) < 0.1 * np.sum(narrow[hi])


def test_contact_window_suppresses_short_wavelengths(strings):
    """То же для пятна смычка: shape_window режет моды короче ширины контакта."""
    s = string.ModalString(strings[-1], fs=FS)
    point = np.abs(s.shape(0.1))
    wide = np.abs(s.shape_window(0.1, 0.06))
    hi = s.n > 30
    assert np.mean(wide[hi]) < 0.3 * np.mean(point[hi])


# ─────────────────────────────── перестройка и устойчивость


def test_glissando_is_click_free(strings):
    """DoD M1: глиссандо на октаву не даёт щелчков (более 60 дБ ниже сигнала)."""
    spec = strings[-1]
    s = string.ModalString(spec, fs=FS, f_max=4000.0)
    s.pluck(beta=0.12)
    y = s.render(int(1.0 * FS), glide_to=spec.f0 * 2.0)

    total = float(np.sum(y * y))
    # Выше 12 кГц у струны нет ни одной моды ни в начале, ни в конце глиссандо.
    hf = analysis.band_energy(y, FS, 12000.0)
    snr = 10.0 * np.log10(total / max(hf, 1e-300))
    assert snr > 60.0, f"щелчки при глиссандо: отношение {snr:.1f} дБ"


def test_glissando_reaches_target_pitch(strings):
    spec = strings[-1]
    s = string.ModalString(spec, fs=FS, f_max=4000.0)
    s.pluck(beta=0.12)
    s.render(int(1.0 * FS), glide_to=spec.f0 * 2.0)
    assert s.f0_current == pytest.approx(spec.f0 * 2.0, rel=1e-6)


def test_glissando_block_size_does_not_matter(strings):
    """Перестройка блоками — не костыль: результат не зависит от размера блока."""
    spec = strings[-1]
    out = []
    for block in (1, 64):
        s = string.ModalString(spec, fs=FS, f_max=4000.0)
        s.pluck(beta=0.12)
        y = s.render(int(0.5 * FS), glide_to=spec.f0 * 2.0, block=block)
        out.append(analysis.band_energy(y, FS, 12000.0) / np.sum(y * y))
    assert out[1] < 10.0 * max(out[0], 1e-300)


def test_long_render_stays_bounded(strings):
    """Полюса строго внутри единичной окружности: ничего не растёт и не NaN-ится."""
    for spec in strings:
        s, y = render_pluck(spec, seconds=5.0)
        assert np.all(np.isfinite(y))
        assert np.max(np.abs(np.abs(s.bank.p) - 1.0)) > 0.0
        assert np.all(np.abs(s.bank.p) < 1.0)
        tail = y[-int(0.1 * FS) :]
        head = y[: int(0.1 * FS)]
        assert np.max(np.abs(tail)) < np.max(np.abs(head))


def test_all_modes_below_nyquist(strings):
    for spec in strings:
        s = string.ModalString(spec, fs=FS)
        assert np.all(s.bank.freqs < FS / 2.0)
        assert len(s.n) > 30, f"{spec.name}: всего {len(s.n)} мод — мало для смычка в M3"
