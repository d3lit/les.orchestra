"""Собрать образ контрабаса `.orchimg` из паспорта — то, что уходит в ядро.

    python build_image.py

Пересборка нужна после любой правки компилятора корпуса или паспорта:
образ вшит в плагин, поэтому после сборки пересобери и плагин.

damp_int берётся не из паспорта, а по добротности стальной оплётки
(Q ~ 1000 на 1 кГц, см. tests/test_waveguide.py) — паспортные 2e-5 завышены
и остаются на совести M6.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from orch import body as body_mod  # noqa: E402
from orch import image as image_mod  # noqa: E402
from orch import passport, plate, schema  # noqa: E402
from orch import string as string_mod  # noqa: E402

FS = 48000.0
ROOT = Path(__file__).resolve().parent.parent

# Внутренние потери струны по измеренной добротности стальной оплётки.
DAMP_INT = 2.8e-6
# Исходная позиция смычка в образе; в игре двигается ручкой.
BETA = 0.09


def main() -> int:
    parser = argparse.ArgumentParser(description="Собрать образ .orchimg из паспорта .orch.toml")
    parser.add_argument("input", nargs="?", default=str(ROOT / "instruments" / "contrabass.orch.toml"), help="Путь к .orch.toml")
    parser.add_argument("-o", "--output", default=None, help="Путь к .orchimg")
    args = parser.parse_args()

    input_path = Path(args.input)
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = input_path.with_suffix(".orchimg")

    inst = schema.load(input_path)
    # 60 мод на деку: образ держит корпус до 0.45·fs, а при меньшем числе
    # верхние пластинчатые моды обрываются раньше Найквиста и звук теряет воздух.
    bspec = passport.body_spec(inst, n_plate_modes=60, order=10, quad=64)
    area = plate.polygon_area(bspec.top.outline)
    bm = body_mod.BodyCompiler(bspec).compile()

    entries = []
    for s in inst.strings:
        spec = string_mod.StringSpec(
            s.name, s.tuning_hz, s.mu, s.tension, s.EI, s.damp_air, DAMP_INT, s.length
        )
        entries.append(image_mod.StringEntry(spec, BETA))

    image_mod.write(out_path, FS, entries, bm, area)
    print(image_mod.summary(out_path))
    t60_worst = float((6.0 * math.log(10.0) / bm.alphas).max())
    print(f"мод {len(bm.freqs)}, самый долгий T60 {t60_worst:.2f} с, A0 {bm.a0():.1f} Гц")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
