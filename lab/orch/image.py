"""Запись образа инструмента `.orchimg` — то, что лаборатория отдаёт ядру.

Здесь проходит граница между медленным контуром и быстрым. Всё, что требует
FEM, решателя пластин и проектирования фильтров, остаётся в Python; ядро
получает плоский бинарь с частотами, декрементами и коэффициентами.

Формат описан в `core/src/image.rs` — он там и читается.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .string import StringSpec
from .waveguide import LoopLoss, taps_for_loop

MAGIC = b"ORCHIMG2"


@dataclass
class StringEntry:
    spec: StringSpec
    beta: float


def _string_bytes(entry: StringEntry, fs: float, bake_taps: bool) -> bytes:
    spec = entry.spec
    out = struct.pack("<5d", spec.f0, spec.mu, spec.tension, spec.length, entry.beta)
    out += struct.pack(
        "<3d", spec.damp_air, spec.damp_int, float(spec.q_floor or 0.0)
    )

    if bake_taps:
        loss = LoopLoss(
            fs,
            spec.f0,
            spec.damp_air,
            spec.damp_int,
            numtaps=taps_for_loop(fs / spec.f0),
            q_floor=spec.q_floor,
        )
        out += struct.pack("<I", len(loss.taps))
        out += np.asarray(loss.taps, dtype="<f8").tobytes()
    else:
        # Пусто — ядро спроектирует фильтр под свою частоту дискретизации.
        out += struct.pack("<I", 0)

    has_torsion = bool(spec.radius and spec.shear_modulus)
    out += struct.pack("<B", 1 if has_torsion else 0)
    if has_torsion:
        out += struct.pack(
            "<3d",
            spec.torsion_speed / (2.0 * spec.length),
            spec.torsion_impedance,
            spec.torsion_q,
        )
    return out


def write(
    path: str | Path,
    fs: float,
    strings: list[StringEntry],
    body_modes,
    body_area: float,
    mode_limit: float = 0.45,
    bake_taps: bool = False,
) -> Path:
    """Собрать и записать образ инструмента.

    `mode_limit` — доля частоты дискретизации, выше которой моды корпуса
    отбрасываются. Отбор делается ЗДЕСЬ, чтобы ядро и эталон видели один и тот
    же набор: иначе сверка сравнивает разные инструменты.

    `bake_taps` вшивает готовые коэффициенты фильтра потерь. По умолчанию нет:
    тогда ядро считает их само под частоту хоста, и один образ играет на любой.
    Вшивать нужно только для сверки — там сравнивается волновод, а не два
    независимых проектировщика КИХ.
    """
    keep = body_modes.freqs < mode_limit * fs
    freqs = body_modes.freqs[keep]
    alphas = body_modes.alphas[keep]
    bridge = body_modes.bridge_amp[keep]
    volume = body_modes.volume_weight[keep]

    blob = bytearray(MAGIC)
    blob += struct.pack("<2d", float(fs), float(body_area))
    blob += struct.pack("<I", len(strings))
    for entry in strings:
        blob += _string_bytes(entry, fs, bake_taps)

    blob += struct.pack("<I", len(freqs))
    for arr in (freqs, alphas, bridge, volume):
        blob += np.asarray(arr, dtype="<f8").tobytes()

    path = Path(path)
    path.write_bytes(bytes(blob))
    return path


def loss_taps_for(spec: StringSpec, fs: float) -> np.ndarray:
    """Те же коэффициенты, что уйдут в образ — для сверки и отладки."""
    loss = LoopLoss(
        fs,
        spec.f0,
        spec.damp_air,
        spec.damp_int,
        numtaps=taps_for_loop(fs / spec.f0),
        q_floor=spec.q_floor,
    )
    return np.asarray(loss.taps)


def torsion_params(spec: StringSpec) -> tuple[float, float, float] | None:
    """Параметры торсионной петли, если кручение задано."""
    if not (spec.radius and spec.shear_modulus):
        return None
    return (
        spec.torsion_speed / (2.0 * spec.length),
        spec.torsion_impedance,
        spec.torsion_q,
    )


def summary(path: str | Path) -> str:
    """Короткая сводка по образу — для глаз, не для машины."""
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise ValueError("не образ инструмента")
    fs, area = struct.unpack_from("<2d", data, 8)
    n = struct.unpack_from("<I", data, 24)[0]
    return f"{Path(path).name}: fs={fs:.0f} Гц, струн {n}, площадь деки {area:.3f} м², {len(data)} байт"


def math_check() -> None:  # pragma: no cover - вспомогательное
    assert math.isfinite(1.0)
