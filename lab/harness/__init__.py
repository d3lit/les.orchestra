"""lab.harness — обвязка аудита оркестрового синтеза (orch-harness/1).

Пакет собран из независимых модулей и намеренно не тянет тяжёлые зависимости
при импорте: numpy/scipy подключаются только внутри функций, а модули-соседи
загружаются лениво через :func:`__getattr__`. Поэтому ``import harness``
остаётся дешёвым и без побочных эффектов — это важно для CLI, pytest-фикстур
и для сценариев, где сам пакет нужен только ради пути ``ROOT``.

Состав пакета:
    ``wav_io``      — RIFF WAVE на ``struct``+numpy, без внешних библиотек;
    ``targets``     — целевые коридоры метрик по семействам инструментов;
    ``refs``        — реестр референсных записей: доступ, проверка высоты, замок;
    ``ref_compare`` — сравнение синтеза с референсными записями (LTAS/LSD);
    ``audit``       — полный аудит инструмента и отчёты (зона py-audit);
    ``render_audit``— аудит внешнего рендера (плагин/DAW) и отчёты (зона py-audit).
"""

from __future__ import annotations

import importlib
from pathlib import Path

__version__ = "0.2.0"

#: Схема JSON-отчёта аудита инструмента (см. HARNESS-CONTRACT.md).
HARNESS_SCHEMA = "orch-harness/1"

#: Схема реестра/замка референсных записей.
REFS_SCHEMA = "orch-refs/1"

#: Схема JSON-отчёта аудита внешнего рендера.
RENDER_SCHEMA = "orch-render-audit/1"

#: Схема JSON-отчёта многоосевой валидации реалистичности звука.
REALISM_SCHEMA = "orch-realism/1"

#: Корень проекта (staging-копия или боевой — тот, где лежит этот файл).
ROOT: Path = Path(__file__).resolve().parents[2]

#: Каталог самого пакета ``lab/harness``.
HARNESS_DIR: Path = Path(__file__).resolve().parent

#: Каталог лаборатории ``lab``.
LAB_DIR: Path = ROOT / "lab"

#: Каталог для референсных записей ``lab/refs`` (по подпапке на инструмент).
REFS_DIR: Path = LAB_DIR / "refs"

__all__ = ["wav_io", "targets", "refs", "ref_compare", "audit", "render_audit", "realism"]


def __getattr__(name: str):
    """Лениво импортирует подмодуль при первом обращении к ``harness.<имя>``.

    ``import harness`` не должен тянуть numpy/scipy (и уж тем более audit.py,
    который импортирует весь ``orch``), поэтому подмодули не импортируются в
    теле пакета: ``harness.wav_io`` загружается ровно в момент использования и
    кешируется в globals обычным механизмом импорта.
    """
    if name in __all__:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
