"""Загрузка и валидация паспорта .orch (веха M0).

Один источник правды для realtime-ядра и лаборатории: та же схема, те же
проверки. Решатель связи «строй ↔ длина ↔ погонная масса ↔ натяжение»
позволяет задать любые два параметра и получить третий.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import physics
from .string import StringSpec


class ValidationError(ValueError):
    pass


# Допустимые диапазоны: защита от опечаток в порядке величины.
RANGES = {
    "scale_length": (0.4, 1.4, "м"),
    "tuning_hz": (20.0, 5000.0, "Гц"),
    "mu": (1e-5, 0.2, "кг/м"),
    "tension": (20.0, 1200.0, "Н"),
    "EI": (1e-8, 1e-1, "Н·м²"),
    "top_thickness": (0.002, 0.014, "м"),
    "cavity_volume": (1e-4, 0.5, "м³"),
}


@dataclass
class Instrument:
    name: str
    family: str
    strings: list[StringSpec]
    raw: dict

    @property
    def targets(self) -> dict:
        return self.raw.get("targets", {})


def _check(name: str, value: float) -> None:
    lo, hi, unit = RANGES[name]
    if not (lo <= value <= hi):
        raise ValidationError(f"{name} = {value} {unit} вне физичного диапазона [{lo}, {hi}]")


def solve_string(
    tuning_hz: float | None, mu: float | None, tension: float | None, length: float
) -> tuple[float, float, float]:
    """Замыкает связь f0 = sqrt(T/mu)/(2L): задай любые два, третье выводится.

    Если заданы все три — проверяет их согласованность.
    """
    known = sum(v is not None for v in (tuning_hz, mu, tension))
    if known < 2:
        raise ValidationError("струне нужны минимум два из (tuning_hz, mu, tension)")

    if tuning_hz is None:
        tuning_hz = physics.f0_ideal(tension, mu, length)
    elif mu is None:
        mu = physics.mu_for(tuning_hz, tension, length)
    elif tension is None:
        tension = physics.tension_for(tuning_hz, mu, length)
    else:
        f_implied = physics.f0_ideal(tension, mu, length)
        if abs(f_implied - tuning_hz) / tuning_hz > 0.02:
            raise ValidationError(
                f"строй не сходится: задано {tuning_hz:.2f} Гц, "
                f"из T и mu следует {f_implied:.2f} Гц (расхождение > 2 %)"
            )
    return tuning_hz, mu, tension


def load(path: str | Path) -> Instrument:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))

    schema = raw.get("meta", {}).get("schema")
    if schema != "orch/1":
        raise ValidationError(f"неизвестная версия схемы: {schema!r}")

    st = raw["strings"]
    length = float(st["scale_length"])
    _check("scale_length", length)

    specs: list[StringSpec] = []
    for s in st["string"]:
        tuning, mu, tension = solve_string(
            s.get("tuning_hz"), s.get("mu"), s.get("tension"), length
        )
        _check("tuning_hz", tuning)
        _check("mu", mu)
        _check("tension", tension)
        _check("EI", float(s["EI"]))
        specs.append(
            StringSpec(
                name=s["name"],
                tuning_hz=tuning,
                mu=mu,
                tension=tension,
                EI=float(s["EI"]),
                damp_air=float(s["damp_air"]),
                damp_int=float(s["damp_int"]),
                length=length,
            )
        )

    declared = int(st.get("count", len(specs)))
    if declared != len(specs):
        raise ValidationError(f"count = {declared}, а описано струн: {len(specs)}")

    body = raw.get("body", {})
    if "cavity_volume" in body:
        _check("cavity_volume", float(body["cavity_volume"]))
    for key, val in body.get("top", {}).get("thickness_map", {}).items():
        try:
            _check("top_thickness", float(val))
        except ValidationError as e:
            raise ValidationError(f"дека, зона {key}: {e}") from e

    meta = raw["meta"]
    return Instrument(name=meta["name"], family=meta["family"], strings=specs, raw=raw)
