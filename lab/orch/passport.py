"""Паспорт .orch → спецификации корпуса и инструмента.

Единственное место, где числа из TOML превращаются в физические объекты.
Всё, что здесь выводится, а не читается напрямую, помечено комментарием.
"""

from __future__ import annotations

import numpy as np

from . import body, plate
from .schema import Instrument


def material(raw: dict) -> plate.Orthotropic:
    return plate.Orthotropic(
        rho=float(raw["rho"]),
        E1=float(raw["E1"]),
        E2=float(raw["E2"]),
        G12=float(raw["G12"]),
        nu12=float(raw["nu12"]),
        eta=float(raw.get("eta", 0.01)),
        eta_slope=float(raw.get("eta_slope", 0.0)),
    )


def thickness(raw: dict) -> plate.ThicknessMap:
    return plate.ThicknessMap(
        center=float(raw["center"]),
        middle=float(raw["middle"]),
        edge=float(raw["edge"]),
    )


def rib_edge_stiffness(mat: plate.Orthotropic, rib_thickness: float, rib_height: float) -> float:
    """Жёсткость закрепления деки по контуру.

    Обечайка работает на сжатие в своей плоскости: k = E t / h на метр контура.
    Это не подгоночный коэффициент, а следствие геометрии обечаек.
    """
    return mat.E1 * rib_thickness / rib_height


def body_spec(inst: Instrument, n_plate_modes: int = 10, order: int = 9, quad: int = 64) -> body.BodySpec:
    raw = inst.raw
    mats = raw["materials"]
    b = raw["body"]

    top_mat = material(mats[b["top"]["material"]])
    back_mat = material(mats[b["back"]["material"]])
    rib_mat = material(mats[b["ribs"]["material"]])

    rib_height = 0.5 * (float(b["rib_height_up"]) + float(b["rib_height_lo"]))
    edge_k = rib_edge_stiffness(rib_mat, float(b["ribs"]["thickness"]), rib_height)

    outline = plate.violin_outline(
        float(b["body_length"]),
        float(b["upper_bout"]),
        float(b["middle_bout"]),
        float(b["lower_bout"]),
    )

    bar_raw = b["top"]["bass_bar"]
    bar = plate.BassBar(
        material=material(mats[bar_raw["material"]]),
        length=float(bar_raw["length"]),
        height_max=float(bar_raw["height_max"]),
        height_end=float(bar_raw["height_end"]),
        width=float(bar_raw["width"]),
        offset_x=float(bar_raw["offset_x"]),
    )

    varnish = float(b.get("varnish", {}).get("mass_per_area", 0.0))

    top = plate.PlateSpec(
        material=top_mat,
        outline=outline,
        thickness=thickness(b["top"]["thickness_map"]),
        arch_height=float(b["top"]["arch_height"]),
        edge_stiffness=edge_k,
        bass_bar=bar,
        varnish_mass=varnish,
    )
    back = plate.PlateSpec(
        material=back_mat,
        outline=outline,
        thickness=thickness(b["back"]["thickness_map"]),
        arch_height=float(b["back"]["arch_height"]),
        edge_stiffness=edge_k,
        varnish_mass=varnish,
    )

    f = b["top"]["f_holes"]
    cav = body.CavitySpec(
        volume=float(b["cavity_volume"]),
        hole_area=float(f["area"]),
        wall_thickness=float(b["top"]["thickness_map"]["middle"]),
        temp_c=float(raw.get("air", {}).get("temperature", 20.0)),
        hole_shape="f-slot" if f.get("style") == "violin" else "circle",
        wall_compliance=float(raw.get("air", {}).get("wall_compliance", 1.0)),
    )

    p = b["soundpost"]
    post = body.SoundpostSpec(
        x=float(p["x"]),
        y=float(p["y"]),
        diameter=float(p["diameter"]),
        young=material(mats[p["material"]]).E1,
        rib_height=rib_height,
    )

    br_raw = raw["bridge"]
    half = float(br_raw["foot_spacing"]) / 2.0
    bridge = body.BridgeSpec(
        mass=float(br_raw["mass"]),
        height=float(br_raw["height"]),
        foot_spacing=float(br_raw["foot_spacing"]),
        waist_width=float(br_raw["waist_width"]),
        material_E=material(mats[br_raw["material"]]).E1,
        foot_x=(-half, half),
        foot_y=0.0,
    )

    return body.BodySpec(
        top=top,
        back=back,
        cavity=cav,
        soundpost=post,
        bridge=bridge,
        n_plate_modes=n_plate_modes,
        plate_order=order,
        plate_quad=quad,
    )
