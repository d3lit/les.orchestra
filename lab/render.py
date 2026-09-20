"""Отрендерить звук из паспорта инструмента — чтобы это можно было послушать.

    python render.py ../instruments/contrabass.orch.toml out.wav
    python render.py ../instruments/contrabass.orch.toml out.wav --string E1 --pizz 0.3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from orch import instrument, passport, schema, string  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="рендер струны из паспорта .orch")
    ap.add_argument("passport", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fs", type=float, default=48000.0)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--string", default=None, help="имя струны, по умолчанию все по очереди")
    ap.add_argument("--beta", type=float, default=0.12, help="точка щипка, доля длины")
    ap.add_argument("--width", type=float, default=0.018, help="ширина пальца, м")
    ap.add_argument("--nail", type=float, default=0.0, help="0 мякоть, 1 ноготь")
    ap.add_argument("--glide", type=float, default=None, help="глиссандо в полутонах")
    ap.add_argument("--pizz", type=float, default=None, help="интервал между щипками, с")
    ap.add_argument("--body", action="store_true", help="со связанным корпусом (M2)")
    ap.add_argument("--wolf", type=float, default=None, help="перестроить струну на эту частоту")
    args = ap.parse_args()

    inst = schema.load(args.passport)
    specs = inst.strings
    if args.string:
        specs = [s for s in specs if s.name == args.string]
        if not specs:
            print(f"нет струны {args.string!r}", file=sys.stderr)
            return 1

    n = int(args.seconds * args.fs)
    mix = np.zeros(n, dtype=np.float64)

    if args.body:
        bspec = passport.body_spec(inst, n_plate_modes=10)
        comp = instrument.InstrumentCompiler(specs, bspec, n_string_modes=48, f_max=6000.0)
        tunings = None
        if args.wolf is not None:
            tunings = [args.wolf if i == len(specs) - 1 else s.f0 for i, s in enumerate(specs)]
        ci = comp.compile(tunings=tunings)
        step = int((args.pizz or 0.8) * args.fs)
        pos, k = 0, 0
        while pos < n:
            seg = min(step, n - pos)
            mix[pos : pos + seg] += ci.render_pluck(
                args.fs, seg, string=k % len(specs), beta=args.beta, width=args.width
            )
            pos += step
            k += 1
        peak = np.max(np.abs(mix))
        if peak > 0:
            mix = mix / peak * 0.89
        sf.write(args.out, mix, int(args.fs), subtype="PCM_24")
        print(f"{args.out}  {args.seconds:.1f} s  coupled modes: {len(ci.freqs)}")
        return 0

    for k, spec in enumerate(specs):
        s = string.ModalString(spec, fs=args.fs)
        glide = spec.f0 * 2.0 ** (args.glide / 12.0) if args.glide else None

        if args.pizz:
            step = int(args.pizz * args.fs)
            pos = k * step if len(specs) > 1 else 0
            while pos < n:
                s.pluck(beta=args.beta, width=args.width, nail=args.nail)
                seg = min(step * max(len(specs), 1), n - pos)
                mix[pos : pos + seg] += s.render(seg, glide_to=glide)
                pos += step * max(len(specs), 1)
        else:
            offset = int(k * 0.6 * args.fs)
            if offset >= n:
                continue
            s.pluck(beta=args.beta, width=args.width, nail=args.nail)
            mix[offset:] += s.render(n - offset, glide_to=glide)

    peak = np.max(np.abs(mix))
    if peak > 0:
        mix = mix / peak * 0.89

    sf.write(args.out, mix, int(args.fs), subtype="PCM_24")
    print(f"{args.out}  {args.seconds:.1f} с  {args.fs:.0f} Гц  струн: {len(specs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
