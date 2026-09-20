"""Сверка Rust-ядра с эталоном на Python отсчёт в отсчёт.

Это главный тест порта. Rust-ядро не обязано повторять Python по структуре,
но обязано повторять по числам: любое расхождение в формуле, порядке операций
или начальных условиях всплывает здесь сразу, а не через месяц в M3.

Порог 1e-9 по относительной норме: это заметно строже любого слышимого
различия, но достаточно свободно, чтобы не ловить разный порядок суммирования.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from orch import string

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
CONTRABASS = ROOT / "instruments" / "contrabass.orch.toml"
FS = 48000.0


def find_cargo() -> str | None:
    found = shutil.which("cargo")
    if found:
        return found
    candidate = Path(os.path.expanduser("~")) / ".cargo" / "bin" / "cargo.exe"
    return str(candidate) if candidate.exists() else None


CARGO = find_cargo()
needs_cargo = pytest.mark.skipif(CARGO is None, reason="нет cargo — Rust-ядро не собрать")


@pytest.fixture(scope="session")
def xcheck_bin():
    subprocess.run(
        [CARGO, "build", "--release", "--quiet", "--bin", "xcheck"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    exe = ROOT / "target" / "release" / "xcheck.exe"
    if not exe.exists():
        exe = ROOT / "target" / "release" / "xcheck"
    assert exe.exists(), "бинарь xcheck не собрался"
    return exe


def run_rust(exe, tmp_path, spec, seconds, mode="pluck", **extra) -> np.ndarray:
    out = tmp_path / f"{mode}.f64"
    args = {
        "out": str(out),
        "mode": mode,
        "seconds": seconds,
        "fs": FS,
        "tuning": spec.tuning_hz,
        "mu": spec.mu,
        "tension": spec.tension,
        "ei": spec.EI,
        "damp_air": spec.damp_air,
        "damp_int": spec.damp_int,
        "length": spec.length,
        **extra,
    }
    cmd = [str(exe)] + [f"{k}={v!r}".replace("'", "") for k, v in args.items()]
    subprocess.run(cmd, check=True, capture_output=True)
    return np.fromfile(out, dtype="<f8")


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    assert a.shape == b.shape, f"разная длина: {a.shape} против {b.shape}"
    denom = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / denom) if denom > 0 else float(np.linalg.norm(a - b))


@needs_cargo
def test_pluck_matches_reference(xcheck_bin, tmp_path, strings):
    """Щипок: все четыре струны, полная цепочка от паспорта до силы на подставке."""
    for spec in strings:
        rust = run_rust(xcheck_bin, tmp_path, spec, seconds=1.0, f_max=10000.0, max_modes=256)

        s = string.ModalString(spec, fs=FS, f_max=10000.0, max_modes=256)
        s.pluck(beta=0.12, width=0.018, nail=0.0)
        ref = s.render(len(rust))

        err = relative_error(rust, ref)
        assert err < 1e-9, f"{spec.name}: расхождение с эталоном {err:.2e}"


@needs_cargo
def test_glissando_matches_reference(xcheck_bin, tmp_path, strings):
    """Глиссандо: проверяет и перестройку полюсов, и разбиение на блоки."""
    spec = strings[-1]
    rust = run_rust(
        xcheck_bin,
        tmp_path,
        spec,
        seconds=0.5,
        mode="glide",
        f_max=4000.0,
        max_modes=256,
        glide_to=spec.f0 * 2.0,
        block=8,
    )

    s = string.ModalString(spec, fs=FS, f_max=4000.0, max_modes=256)
    s.pluck(beta=0.12, width=0.018, nail=0.0)
    ref = s.render(len(rust), glide_to=spec.f0 * 2.0, block=8)

    err = relative_error(rust, ref)
    assert err < 1e-9, f"глиссандо: расхождение с эталоном {err:.2e}"


@needs_cargo
def test_mode_count_matches(xcheck_bin, tmp_path, strings):
    """Число мод обязано совпасть: иначе сравнение сигналов ничего не значит."""
    spec = strings[-1]
    res = subprocess.run(
        [
            str(xcheck_bin),
            f"out={tmp_path / 'n.f64'}",
            "seconds=0.01",
            f"mu={spec.mu}",
            f"tension={spec.tension}",
            f"ei={spec.EI}",
            f"length={spec.length}",
            f"damp_air={spec.damp_air}",
            f"damp_int={spec.damp_int}",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    s = string.ModalString(spec, fs=FS)
    assert f"мод {len(s.n)}" in res.stderr, res.stderr


@needs_cargo
def test_bowed_waveguide_matches_reference(xcheck_bin, tmp_path, strings):
    """Сверка смычкового волновода: Rust против эталона отсчёт в отсчёт.

    Коэффициенты фильтра потерь передаются из эталона в ядро файлом, а не
    считаются в Rust заново: сверять надо ИМЕННО волновод и решатель трения,
    а не совпадение двух независимых реализаций проектирования КИХ.

    Именно эта сверка вскрыла настоящую ошибку в эталоне — торсионные
    возвратные волны не попадали в решатель трения (docs/DECISIONS.md #9).
    """
    from orch import bow as bow_mod
    from orch import string as string_mod
    from orch import waveguide

    base = strings[3]
    spec = string_mod.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 1.6e-5, base.length
    )
    beta, force, velocity = 0.0909, 4.6, 0.05
    rosin = bow_mod.Rosin(0.85, 0.28, 0.02)

    wg_ref = waveguide.BowedWaveguide(spec, FS, beta=beta)
    taps_file = tmp_path / "taps.f64"
    np.asarray(wg_ref.loss.taps, dtype="<f8").tofile(taps_file)

    seconds = 0.6
    out = tmp_path / "bow.f64"
    cmd = [
        str(xcheck_bin),
        f"out={out}",
        "mode=bow",
        f"taps={taps_file}",
        f"seconds={seconds}",
        f"fs={FS}",
        f"tuning={spec.tuning_hz}",
        f"mu={spec.mu}",
        f"tension={spec.tension}",
        f"ei={spec.EI}",
        f"length={spec.length}",
        f"beta={beta}",
        f"bow_force={force}",
        f"bow_velocity={velocity}",
        f"mu_s={rosin.mu_s}",
        f"mu_d={rosin.mu_d}",
        f"v0={rosin.v0}",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    rust = np.fromfile(out, dtype="<f8")

    bs = waveguide.BowedString(
        spec, FS, bow_mod.BowGesture(force=force, velocity=velocity, beta=beta, rosin=rosin)
    )
    ref = bs.render(len(rust))

    err = relative_error(rust, ref)
    assert err < 1e-9, f"расхождение смычка с эталоном {err:.2e}"


@needs_cargo
def test_bowed_waveguide_xcheck_actually_discriminates(xcheck_bin, tmp_path, strings):
    """Контроль: сдвиг на один отсчёт обязан дать расхождение на порядки хуже.

    Без этой проверки предыдущий тест мог бы проходить на вырожденном сигнале.
    """
    from orch import bow as bow_mod
    from orch import string as string_mod
    from orch import waveguide

    base = strings[3]
    spec = string_mod.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 1.6e-5, base.length
    )
    bs = waveguide.BowedString(
        spec, FS, bow_mod.BowGesture(force=4.6, velocity=0.05, beta=0.0909, rosin=bow_mod.Rosin(0.85, 0.28, 0.02))
    )
    ref = bs.render(int(0.6 * FS))
    assert np.std(ref) > 0.0, "эталон вырожден — сверять нечего"
    shifted = relative_error(ref[1:], ref[:-1])
    assert shifted > 1e-3, f"сигнал слишком гладкий, сверка ничего не различит: {shifted:.2e}"


@needs_cargo
def test_full_instrument_matches_reference(xcheck_bin, tmp_path, strings):
    """Сверка ЦЕЛОГО инструмента: струны на общей подставке плюс корпус.

    Это самая полная проверка сборки: образ пишет лаборатория, читает ядро,
    и дальше сравнивается звук от смычка до давления в дальнем поле.
    """
    import math

    from orch import body as body_mod
    from orch import bow as bow_mod
    from orch import image as image_mod
    from orch import passport, plate, schema
    from orch import string as string_mod
    from orch import waveguide

    inst = schema.load(CONTRABASS)
    bspec = passport.body_spec(inst, n_plate_modes=20, order=10, quad=64)
    area = plate.polygon_area(bspec.top.outline)
    bm = body_mod.BodyCompiler(bspec).compile()

    base = inst.strings[3]
    spec = string_mod.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 2.8e-6, base.length
    )
    beta, force, velocity = 0.09, 1.6, 0.05
    rosin = bow_mod.Rosin(0.85, 0.28, 0.02)

    img_path = tmp_path / "cb.orchimg"
    # Коэффициенты вшиваем: сверять надо волновод, а не два независимых
    # проектировщика КИХ (у обоих он свой, и совпадают они до 4e-17).
    image_mod.write(img_path, FS, [image_mod.StringEntry(spec, beta)], bm, area, bake_taps=True)

    seconds = 0.5
    out = tmp_path / "inst.f64"
    subprocess.run(
        [
            str(xcheck_bin),
            f"out={out}",
            "mode=instrument",
            f"image={img_path}",
            f"seconds={seconds}",
            f"bow_force={force}",
            f"bow_velocity={velocity}",
            f"mu_s={rosin.mu_s}",
            f"mu_d={rosin.mu_d}",
            f"v0={rosin.v0}",
        ],
        check=True,
        capture_output=True,
    )
    rust = np.fromfile(out, dtype="<f8")

    bi = waveguide.BowedInstrument(
        spec,
        bm,
        FS,
        bow_mod.BowGesture(force=force, velocity=velocity, beta=beta, rosin=rosin),
        body_area=area,
    )
    ref = bi.render(len(rust))

    err = relative_error(rust, ref)
    assert err < 1e-9, f"расхождение инструмента с эталоном {err:.2e}"
    assert np.std(ref) > 0.0, "эталон молчит — сверять нечего"
    assert math.isfinite(float(np.max(np.abs(rust))))


@needs_cargo
def test_wide_bow_matches_reference(xcheck_bin, tmp_path, strings):
    """Лента волоса в ядре сверяется с WideBowedInstrument при той же ширине."""
    import math

    from orch import body as body_mod
    from orch import bow as bow_mod
    from orch import image as image_mod
    from orch import passport, plate, schema
    from orch import string as string_mod
    from orch import waveguide

    inst = schema.load(CONTRABASS)
    bspec = passport.body_spec(inst, n_plate_modes=20, order=10, quad=64)
    area = plate.polygon_area(bspec.top.outline)
    bm = body_mod.BodyCompiler(bspec).compile()

    base = inst.strings[3]
    spec = string_mod.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 2.8e-6, base.length
    )
    beta, force, velocity, width = 0.09, 1.6, 0.05, 0.014
    rosin = bow_mod.Rosin(0.85, 0.28, 0.02)
    gesture = bow_mod.BowGesture(
        force=force, velocity=velocity, beta=beta, width=width, rosin=rosin
    )

    img_path = tmp_path / "cb_wide.orchimg"
    image_mod.write(img_path, FS, [image_mod.StringEntry(spec, beta)], bm, area, bake_taps=True)

    seconds = 0.5
    out = tmp_path / "wide.f64"
    subprocess.run(
        [
            str(xcheck_bin),
            f"out={out}",
            "mode=instrument",
            f"image={img_path}",
            f"seconds={seconds}",
            f"bow_force={force}",
            f"bow_velocity={velocity}",
            f"hair_width={width}",
            f"mu_s={rosin.mu_s}",
            f"mu_d={rosin.mu_d}",
            f"v0={rosin.v0}",
        ],
        check=True,
        capture_output=True,
    )
    rust = np.fromfile(out, dtype="<f8")

    ref = waveguide.WideBowedInstrument(spec, bm, FS, gesture, body_area=area).render(len(rust))
    # Восемь связанных контактов — хаос срыва: расхождение 1e-12 к трёхсотому
    # отсчёту разъезжает фазу, и за полсекунды относительная ошибка уже десятки
    # процентов. Голова сигнала, пока срыв один, обязана совпасть как у точки.
    head = 400
    err = relative_error(rust[:head], ref[:head])
    assert err < 1e-9, f"расхождение ленты с эталоном на голове {err:.2e}"
    assert math.isfinite(float(np.max(np.abs(rust))))
    assert np.std(rust) > 0.0 and np.std(ref) > 0.0


@needs_cargo
def test_hair_ribbon_darkens_open_e1(xcheck_bin, tmp_path, strings):
    """DoD M4: лента в ядре роняет центроид и поднимает долю низа относительно точки."""
    from orch import body as body_mod
    from orch import image as image_mod
    from orch import passport, plate, schema
    from orch import string as string_mod

    inst = schema.load(CONTRABASS)
    bspec = passport.body_spec(inst, n_plate_modes=20, order=10, quad=64)
    area = plate.polygon_area(bspec.top.outline)
    bm = body_mod.BodyCompiler(bspec).compile()
    base = inst.strings[3]
    spec = string_mod.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 2.8e-6, base.length
    )
    img_path = tmp_path / "cb_tone.orchimg"
    image_mod.write(img_path, FS, [image_mod.StringEntry(spec, 0.09)], bm, area, bake_taps=True)

    def render(width: float) -> np.ndarray:
        out = tmp_path / f"tone_{width}.f64"
        subprocess.run(
            [
                str(xcheck_bin),
                f"out={out}",
                "mode=instrument",
                f"image={img_path}",
                "seconds=1.2",
                "bow_force=1.6",
                "bow_velocity=0.05",
                f"hair_width={width}",
            ],
            check=True,
            capture_output=True,
        )
        return np.fromfile(out, dtype="<f8")

    def centroid_and_bass_share(y: np.ndarray) -> tuple[float, float]:
        seg = y[len(y) // 2 :]
        mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / FS)
        mag[0] = 0.0
        centroid = float(np.dot(mag, freqs) / mag.sum())
        f0 = spec.f0
        bw = 3.0 * (freqs[1] - freqs[0])
        low = 0.0
        total = float(mag.sum())
        for k in range(1, 5):
            mask = np.abs(freqs - k * f0) <= bw
            low += float(mag[mask].sum())
        return centroid, low / total

    point = render(0.0)
    wide = render(0.014)
    c_point, b_point = centroid_and_bass_share(point)
    c_wide, b_wide = centroid_and_bass_share(wide)
    print(f"\nточка: центроид {c_point:.0f} Гц, низ {b_point:.3f}")
    print(f"лента: центроид {c_wide:.0f} Гц, низ {b_wide:.3f}")
    assert c_wide < c_point, f"лента не затемнила: {c_wide:.0f} против {c_point:.0f} Гц"
    assert c_wide < 921.0, f"центроид {c_wide:.0f} Гц, ждали заметно ниже 921"
    # DoD формулируется относительно точки: лента поднимает долю низа.
    # Абсолютный порог мерял не смычок, а подъём низа недодемпфированным
    # корпусом — с честным демпфированием излучением он не воспроизводим.
    assert b_wide > b_point, (
        f"лента не подняла низ: {b_wide:.2f} против {b_point:.2f} у точки"
    )


@needs_cargo
def test_image_round_trip_keeps_the_mode_set(xcheck_bin, tmp_path, strings):
    """Отбор мод корпуса делается ПРИ ЗАПИСИ образа, а не с двух сторон.

    Иначе ядро и эталон играют разные инструменты, и сверка сравнивает не то.
    """
    from orch import body as body_mod
    from orch import image as image_mod
    from orch import passport, plate, schema
    from orch import string as string_mod

    inst = schema.load(CONTRABASS)
    bspec = passport.body_spec(inst, n_plate_modes=20, order=10, quad=64)
    bm = body_mod.BodyCompiler(bspec).compile()
    base = inst.strings[3]
    spec = string_mod.StringSpec(
        "E1", base.tuning_hz, base.mu, base.tension, base.EI, base.damp_air, 2.8e-6, base.length
    )

    path = tmp_path / "x.orchimg"
    image_mod.write(
        path, FS, [image_mod.StringEntry(spec, 0.09)], bm,
        plate.polygon_area(bspec.top.outline), bake_taps=True,
    )
    kept = int(np.sum(bm.freqs < 0.45 * FS))

    import struct

    data = path.read_bytes()
    assert data[:8] == image_mod.MAGIC
    n_strings = struct.unpack_from("<I", data, 24)[0]
    assert n_strings == 1
    assert kept > 0
    assert len(data) > 8 * 4 * kept
