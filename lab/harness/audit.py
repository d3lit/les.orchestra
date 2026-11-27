"""audit.py — CLI-оркестратор приёмочного аудита les.orchestra (orch-harness/1).

Задача модуля — один прогон: паспорт ``.orch.toml`` → скомпилированный корпус →
глубокий Python-аудит мод, контактный аудит смычка, необязательные Rust-метрики
``orch-bench/1`` и сравнение с референсами → ``checks`` (PASS/WARN/FAIL),
``root_causes``, ``recommendations`` и два отчёта (JSON + Markdown).

Ориентация ``BodyModes.vectors`` (проверено по ``lab/orch/body.py``)
--------------------------------------------------------------------
``BodyCompiler.compile`` вызывает ``scipy.linalg.eigh(k, m)``: у собственных
векторов матрицы **столбец — это мода**, поэтому реальная раскладка
``vectors`` — ``(n_dofs, n_modes)`` (строка = DOF, столбец = мода). Это видно и
по коду: ``bridge_amp = evecs[i_br]`` берёт СТРОКУ DOF подставки по всем модам,
а ``volume_weight = evecs.T @ volume``. ``labels`` — подписи DOF
(``len(labels) == n_dofs``), поэтому ``labels[-1] == "bridge"`` называет
качающуюся степень свободы подставки, а не отдельную моду.

Корона подставки против ног
---------------------------
У подставки одна степень свободы — качание ``y_br`` (корона, на ней лежат
струны); ноги стоят на верхней деке. ``BodyCompiler.assemble`` связывает
подставку с декой через вектор ``rel = e_br − feet``, где ``feet`` — среднее
базисных функций деки в двух точках ног. В ``BodyModes`` вектор ``feet`` НЕ
переносится (он живёт только в выброшенной матрице жёсткости), поэтому честный
аналог, доступный из публичных полей:

    crown_amp[k] = |vectors[i_bridge, k]|                — амплитуда качания короны
    leg_amp[k]   = mean_{i: labels[i].startswith("top")} |vectors[i, k]|
                                                          — участие верхней деки

``crown_lever_ratio = max_k crown_amp[k] / mean_k leg_amp[k]``. Пустая (тихая)
дека при громкой короне даёт огромное отношение — это и есть заявленный дефект
«качание короны подставки раскачивает всю деку»: ``Radiation`` умножает скорость
подставки на полную площадь корпуса, превращая качание короны в монополь.

Модуль также принимает транспонированную раскладку (мода — строка), чтобы
duck-typed объект из чужого тулинга не был молча прочитан наоборот; ориентация
определяется сверкой оси векторов с ``bridge_amp``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal as _signal

# ─────────────────────────────────────────────────────── пути и импорты
#: Корень проекта: .../les.orchestra (staging или боевой — тот, где лежит lab/).
ROOT: Path = Path(__file__).resolve().parents[2]
LAB: Path = ROOT / "lab"

for _path in (ROOT, LAB):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from orch import (  # noqa: E402
    analysis,
    body,
    bow,
    image,
    passport,
    physics,
    plate,
    schema,
    string,
    waveguide,
)

try:  # модули-соседи пишутся параллельно; отсутствие — внятная ошибка, не трейсбек
    from harness import ref_compare, refs, targets, wav_io
except Exception as _exc:  # pragma: no cover - защита от неполной ветки
    ref_compare = None
    refs = None
    targets = None
    wav_io = None
    _HARNESS_IMPORT_ERROR: Exception | None = _exc
else:
    _HARNESS_IMPORT_ERROR = None

# ─────────────────────────────────────────────────────── константы
HARNESS_SCHEMA = "orch-harness/1"
BENCH_SCHEMA = "orch-bench/1"

#: Жёстко прошитая в ядре ширина ленты волоса (core/src/... BOW_HAIR_WIDTH).
CORE_HAIR_WIDTH_M = 0.014
#: Глобальный множитель выхода ядра (OUTPUT_SCALE = 1/669).
CORE_OUTPUT_SCALE = 1.0 / 669.0
#: Внутренние потери струны, с которыми ядро/образ реально играют: damp_int
#: берётся НЕ из паспорта, а по добротности стальной оплётки (см.
#: lab/build_image.py, DAMP_INT). Паспортные ~2e-5 относятся к M6-калибровке и
#: для core-метрик не используются — иначе Python и Rust меряют разные струны.
CORE_DAMP_INT = 2.8e-6
#: Позиция смычка, зашитая в образ (lab/build_image.py, BETA).
CORE_BETA = 0.09
#: Магия образа инструмента (lab/orch/image.py, MAGIC).
IMAGE_MAGIC = b"ORCHIMG2"
#: Ширина полос отчёта, Гц.
BANDS_HZ: tuple[tuple[float, float], ...] = (
    (60.0, 250.0),
    (250.0, 800.0),
    (800.0, 2000.0),
    (2000.0, 5000.0),
    (5000.0, 20000.0),
)
BAND_KEYS: tuple[str, ...] = ("60_250", "250_800", "800_2000", "2000_5000")
#: Ключи полос для проверок — в порядке targets.band_keys().
BAND_CHECK_KEYS: tuple[str, ...] = ("60_250", "250_800", "800_2000", "2000_5000")

#: Сколько отсчётов моделирует body_audit (как в Rust orch-bench).
BODY_AUDIT_SAMPLES = 65536
#: Диапазон поиска «холма подставки».
BRIDGE_HILL_SEARCH_HZ = (1500.0, 5000.0)
#: Порог «подозрительного» и «провального» отношения корона/дека.
CROWN_LEVER_WARN = 10.0
CROWN_LEVER_FAIL = 25.0
#: Кандидаты max_share для рекомендации по фильтру потерь.
LOSS_MAX_SHARE_CANDIDATES: tuple[float, ...] = (0.22, 0.15, 0.10, 0.07, 0.05)
#: Длительность точечного прогона в быстром режиме: атаку на 0.35 с не разрешить.
QUICK_POINT_DURATION_S = 1.0
#: Порог доли групповой задержки фильтра потерь от периода петли.
GROUP_DELAY_WARN_SHARE = 0.05


# ─────────────────────────────────────────────────────── мелкие помощники


def _require_harness() -> None:
    """Проверить, что соседние модули ``lab/harness`` импортированы."""
    if targets is not None and wav_io is not None and ref_compare is not None and refs is not None:
        return
    detail = f": {_HARNESS_IMPORT_ERROR}" if _HARNESS_IMPORT_ERROR else ""
    raise RuntimeError(
        "не найдены модули lab/harness/{wav_io,targets,ref_compare,refs}.py — "
        "аудит без них невозможен" + detail
    )


def _finite(value) -> float | None:
    """Привести число к float или None, если оно не конечно/не число."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _json_safe(obj):
    """Рекурсивно заменить NaN/Inf на None и numpy-скаляры на Python-типы."""
    if isinstance(obj, dict):
        return {str(key): _json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(item) for item in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        out = float(obj)
        return out if math.isfinite(out) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _fmt(value, digits: int = 3) -> str:
    """Число для сообщений/таблиц: конечное — с разумной точностью, иначе 'n/a'."""
    number = _finite(value)
    if number is None:
        return "n/a"
    if number == 0.0:
        return "0"
    magnitude = abs(number)
    if magnitude >= 1000.0:
        return f"{number:.0f}"
    if magnitude >= 10.0:
        return f"{number:.1f}"
    if magnitude >= 0.01:
        return f"{number:.{digits}f}"
    return f"{number:.4g}"


def _check(
    check_id: str,
    section: str,
    metric: str,
    value,
    target: str,
    status: str,
    message: str,
    source: str = "python",
) -> dict:
    """Собрать словарь проверки ровно в формате контракта (плюс ``source``).

    Статус ``SKIPPED`` — легальный: проверка не могла быть выполнена (нет
    рефов, нет Rust-бенча), и вердикт её игнорирует, но в отчёте она видна с
    причиной. Это честнее, чем молча выкидывать строку.
    """
    if status not in ("PASS", "WARN", "FAIL", "SKIPPED"):
        raise ValueError(f"недопустимый статус проверки {status!r}")
    if source not in ("python", "rust", "image", "refs", "wav"):
        raise ValueError(f"недопустимый источник проверки {source!r}")
    return {
        "id": check_id,
        "section": section,
        "metric": metric,
        "value": _finite(value),
        "target": target,
        "status": status,
        "message": message,
        "source": source,
    }


def _corridor_status(value, lo: float, hi: float) -> str:
    """Статус для коридора [lo, hi]: PASS внутри, WARN у края, FAIL далеко."""
    number = _finite(value)
    if number is None:
        return "WARN"
    if lo <= number <= hi:
        return "PASS"
    span = max(hi - lo, 1e-9)
    if lo - 0.5 * span <= number <= hi + 0.5 * span:
        return "WARN"
    return "FAIL"


def _upper_status(value, limit: float, warn_factor: float = 1.5, warn_limit: float | None = None) -> str:
    """Статус для верхней границы: PASS <= limit, WARN до warn_limit/warn_factor."""
    number = _finite(value)
    if number is None:
        return "WARN"
    if number <= limit:
        return "PASS"
    ceiling = warn_limit if warn_limit is not None else limit * warn_factor
    return "WARN" if number <= ceiling else "FAIL"


def _lower_status(value, limit: float, warn_factor: float = 0.5) -> str:
    """Статус для нижней границы: PASS >= limit, WARN до limit*warn_factor."""
    number = _finite(value)
    if number is None:
        return "WARN"
    if number >= limit:
        return "PASS"
    return "WARN" if number >= limit * warn_factor else "FAIL"


_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}
_WORD_MAP = {
    "виолончель": "cello",
    "violoncello": "cello",
    "контрабас": "contrabass",
    "оркестровая": "orchestral",
    "оркестровый": "orchestral",
    "оркестровое": "orchestral",
}


def slugify(text: str) -> str:
    """Транслитерировать имя в ASCII-слаг: «Виолончель 4/4» → ``cello-4-4``."""
    text = str(text).strip().lower()
    tokens = re.split(r"[^0-9a-zа-яё]+", text)
    words: list[str] = []
    for token in tokens:
        if not token:
            continue
        if token in _WORD_MAP:
            words.append(_WORD_MAP[token])
            continue
        transliterated = "".join(_TRANSLIT.get(ch, ch) for ch in token)
        transliterated = re.sub(r"[^0-9a-z]+", "", transliterated)
        if transliterated:
            words.append(transliterated)
    return "-".join(words).strip("-")


def instrument_id(inst, toml_path: str | Path) -> str:
    """Идентификатор инструмента для имён файлов отчёта."""
    slug = slugify(getattr(inst, "name", "") or "")
    if slug:
        return slug
    stem = slugify(Path(toml_path).stem)
    return stem or "instrument"


def _targets_module():
    """Вернуть модуль targets или понятно упасть."""
    _require_harness()
    assert targets is not None
    return targets


def _profile(family_or_id) -> "object":
    """Профиль целевых коридоров по семейству/имени."""
    module = _targets_module()
    return module.targets_for(family_or_id)


# ─────────────────────────────────────────────────────── корпус: векторы


def _mode_major_vectors(modes) -> np.ndarray:
    """``vectors`` в раскладке (n_modes, n_dofs) — строка это мода.

    Реальная раскладка ``BodyModes`` — (n_dofs, n_modes) (мода = столбец);
    транспонированная тоже принимается. Ориентация выбирается по совпадению
    столбца качающейся DOF с ``bridge_amp`` (в ``body.py`` это ``evecs[i_br]``).
    """
    freqs = np.asarray(modes.freqs, dtype=float).ravel()
    labels = list(modes.labels)
    n_modes = int(freqs.size)
    n_dofs = len(labels)
    raw = np.asarray(modes.vectors, dtype=float)
    if raw.ndim != 2:
        raise ValueError(f"vectors должен быть двумерным, получено {raw.shape}")
    if n_modes < 1:
        raise ValueError("в BodyModes нет ни одной моды")
    i_br = labels.index("bridge") if "bridge" in labels else n_dofs - 1
    amp = np.asarray(modes.bridge_amp, dtype=float).ravel()

    candidates: list[np.ndarray] = []
    if raw.shape == (n_dofs, n_modes):
        candidates.append(raw.T)
    if raw.shape == (n_modes, n_dofs):
        candidates.append(raw)
    if not candidates:
        raise ValueError(
            f"vectors.shape={raw.shape} не согласован ни с n_modes={n_modes}, "
            f"ни с n_dofs={n_dofs}"
        )
    if len(candidates) == 1:
        return candidates[0]

    best = candidates[0]
    best_err = math.inf
    for candidate in candidates:
        if candidate.shape[1] > i_br and amp.size == n_modes:
            err = float(np.max(np.abs(candidate[:, i_br] - amp)))
        else:
            err = math.inf
        if err < best_err:
            best_err = err
            best = candidate
    return best


def _air_fraction_array(modes, n_modes: int) -> np.ndarray:
    """Доля воздуха по модам; отсутствующее поле — нули."""
    if hasattr(modes, "air_fraction") and modes.air_fraction is not None:
        arr = np.asarray(modes.air_fraction, dtype=float).ravel()
        if arr.size == n_modes:
            return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.zeros(n_modes)


def _a0_hz(modes, freqs: np.ndarray, air_fraction: np.ndarray) -> float | None:
    """A0: воздушная мода с наибольшей долей воздуха (низшая из air_fraction>0.5)."""
    try:
        value = modes.a0()
        number = _finite(value)
        if number is not None and number > 0.0:
            return number
    except (AttributeError, TypeError, ValueError):
        # У duck-typed корпуса (синтетические тесты, чужие реализации) может не
        # быть метода a0(); тогда A0 ищется по air_fraction ниже, без исключения.
        number = None
    candidates = np.flatnonzero(air_fraction > 0.5)
    if candidates.size:
        return _finite(float(freqs[candidates].min()))
    if air_fraction.size:
        return _finite(float(freqs[int(np.argmax(air_fraction))]))
    return None


def _bridge_hill_hz(
    freqs: np.ndarray,
    alphas: np.ndarray,
    bridge_amp: np.ndarray,
    search: tuple[float, float] = BRIDGE_HILL_SEARCH_HZ,
    points: int = 1751,
) -> float | None:
    """Частота «холма подставки»: пик модального отклика в 1.5…5 кГц.

    Вес моды — верхняя ветвь излучения ``(bridge_amp·ω)²/α`` (общие для всех мод
    множители площади/перехода сокращаются и на положение пика не влияют).
    """
    if freqs.size == 0:
        return None
    lo, hi = search
    grid = np.linspace(float(lo), float(hi), int(points))
    w2 = (2.0 * math.pi * grid) ** 2
    omega = 2.0 * math.pi * freqs
    alpha = np.maximum(np.asarray(alphas, dtype=float), 1e-9)
    weights = (np.abs(np.asarray(bridge_amp, dtype=float)) * omega) ** 2 / alpha
    ok = np.isfinite(weights) & (weights > 0.0)
    if not np.any(ok):
        return None
    denom = (omega[ok, None] ** 2 - w2[None, :]) ** 2 + (
        alpha[ok, None] * 2.0 * math.pi * grid[None, :]
    ) ** 2
    response = (weights[ok, None] / np.maximum(denom, 1e-300)).sum(axis=0)
    if not np.all(np.isfinite(response)):
        return None
    return _finite(float(grid[int(np.argmax(response))]))


#: Окна поиска B1−/B1+ по семействам, Гц. B1± — две пластинные моды,
#: расщеплённые душкой; они живут в узкой литературной области, а не там, где
#: |bridge_amp| максимален (максимум в модели — мода короны подставки 1673 Гц).
#: Верхняя граница окна B1− у виолончели 200 Гц, а не 220: на 214 Гц в модели
#: начинается следующая пара мод, и правило «сильнейшая в окне» поймало бы её
#: вместо B1− (160.4 Гц, Q=107.9, amp=−0.98).
_B1_WINDOWS_HZ: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "cello": ((120.0, 200.0), (240.0, 450.0)),
    "contrabass": ((55.0, 120.0), (120.0, 260.0)),
    "bowed_string": ((50.0, 220.0), (120.0, 450.0)),
}
#: B1± не воздушные моды: выше этой доли энергии в воздухе — это A0/гибрид.
_B1_AIR_FRACTION_MAX = 0.2


def _b1_pair(
    freqs: np.ndarray,
    bridge_amp: np.ndarray,
    labels: list[str],
    air_fraction: np.ndarray,
    profile,
    modal_mass: np.ndarray | None = None,
) -> tuple[float | None, float | None]:
    """B1−/B1+: сильнейшая пластинная мода в каждом из двух литературных окон.

    Фильтр кандидатов: не воздушная мода (``air_fraction < 0.2``), это мода
    пластины (label ``top*``/``back*``), и её ``|bridge_amp|`` не превышает
    ``targets.strong_bridge_amp`` — иначе «сильнейшей» окажется мода короны
    подставки (дефект 1673 Гц), а не B1. Вес ранжирования —
    ``bridge_amp²/modal_mass`` (тот же, что у ``BodyModes.strongest_plate_modes``).
    Нет кандидата в окне — ``None``: это WARN, а не FAIL.
    """
    n = freqs.size
    if n == 0:
        return None, None
    plate_mask = np.array(
        [label.startswith("top") or label.startswith("back") for label in labels],
        dtype=bool,
    )
    amp_abs = np.abs(np.asarray(bridge_amp, dtype=float))
    air = np.asarray(air_fraction, dtype=float)
    common = (
        plate_mask
        & (freqs > 0.0)
        & (air < _B1_AIR_FRACTION_MAX)
        & (amp_abs <= float(profile.strong_bridge_amp))
    )
    windows = _B1_WINDOWS_HZ.get(
        getattr(profile, "family", "bowed_string"), _B1_WINDOWS_HZ["bowed_string"]
    )
    mass = (
        np.asarray(modal_mass, dtype=float)
        if modal_mass is not None and np.asarray(modal_mass).size == n
        else None
    )
    result: list[float | None] = []
    for low, high in windows:
        idx = np.flatnonzero(common & (freqs >= low) & (freqs <= high))
        if idx.size == 0:
            result.append(None)
            continue
        if mass is not None:
            weights = np.asarray(bridge_amp, dtype=float)[idx] ** 2 / np.maximum(
                mass[idx], 1e-30
            )
        else:
            weights = np.asarray(bridge_amp, dtype=float)[idx] ** 2
        result.append(_finite(float(freqs[idx[int(np.argmax(weights))]])))
    return result[0], result[1]


# ─────────────────────────────────────────────────────── audit_body_modes


def audit_body_modes(modes, family: str, *, fs: float = 48000.0) -> dict:
    """Глубокий аудит скомпилированного корпуса (duck-typed ``BodyModes``).

    Нужны поля ``freqs, alphas, bridge_amp, volume_weight, labels, vectors,
    air_fraction``; ``.a0()`` используется, если есть, иначе A0 считается как
    низшая мода с ``air_fraction > 0.5``.

    Возвращает словарь контракта: ``a0_hz, b1_minus_hz, b1_plus_hz,
    bridge_hill_hz, max_q, strong_bridge_mode_q, crown_lever_ratio,
    crown_amp_max, mean_leg_amp, modes, checks``.
    """
    profile = _profile(family)
    freqs = np.asarray(modes.freqs, dtype=float).ravel()
    alphas = np.asarray(modes.alphas, dtype=float).ravel()
    bridge_amp = np.asarray(modes.bridge_amp, dtype=float).ravel()
    n_modes = int(freqs.size)
    if n_modes == 0:
        raise ValueError("BodyModes пуст: нет ни одной моды")
    if alphas.size != n_modes or bridge_amp.size != n_modes:
        raise ValueError("freqs/alphas/bridge_amp разной длины")

    labels = list(modes.labels)
    n_dofs = len(labels)
    if n_dofs != n_modes:
        raise ValueError(f"labels={n_dofs} не совпадает с числом мод {n_modes}")
    i_br = labels.index("bridge") if "bridge" in labels else n_dofs - 1

    air_fraction = _air_fraction_array(modes, n_modes)
    vectors = _mode_major_vectors(modes)  # (n_modes, n_dofs)

    alpha = np.maximum(alphas, 1e-12)
    q_all = math.pi * freqs / alpha
    t60_all = 6.0 * math.log(10.0) / alpha

    crown_amp = np.abs(vectors[:, i_br])
    top_columns = [i for i, label in enumerate(labels) if label.startswith("top")]
    if top_columns:
        leg_amp = np.mean(np.abs(vectors[:, top_columns]), axis=1)
    else:  # у корпуса без верхней деки честного аналога ног нет
        leg_amp = crown_amp.copy()
    per_mode_ratio = crown_amp / np.maximum(leg_amp, 1e-12)
    crown_amp_max = _finite(float(crown_amp.max()))
    mean_leg_amp = _finite(float(leg_amp.mean()))
    crown_lever_ratio = None
    if crown_amp_max is not None and mean_leg_amp:
        crown_lever_ratio = _finite(crown_amp_max / max(mean_leg_amp, 1e-12))

    a0_hz = _a0_hz(modes, freqs, air_fraction)
    modal_mass = getattr(modes, "modal_mass", None)
    if modal_mass is not None:
        modal_mass = np.asarray(modal_mass, dtype=float).ravel()
        if modal_mass.size != n_modes:
            modal_mass = None
    b1_minus, b1_plus = _b1_pair(freqs, bridge_amp, labels, air_fraction, profile, modal_mass)
    bridge_hill = _bridge_hill_hz(freqs, alpha, bridge_amp)

    plate_mask = np.array(
        [label.startswith("top") or label.startswith("back") for label in labels],
        dtype=bool,
    )
    strong_amp_limit = float(profile.strong_bridge_amp)
    strong_mask = plate_mask & (np.abs(bridge_amp) >= strong_amp_limit)
    strong_index = None
    strong_bridge_mode_q = None
    if np.any(strong_mask):
        candidates = np.flatnonzero(strong_mask)
        strong_index = int(candidates[int(np.argmax(q_all[candidates]))])
        strong_bridge_mode_q = _finite(float(q_all[strong_index]))
    max_q = _finite(float(q_all.max())) if n_modes else None

    modes_table = []
    for k in range(n_modes):
        modes_table.append(
            {
                "index": int(k),
                "freq_hz": _finite(float(freqs[k])),
                "q": _finite(float(q_all[k])),
                "t60_s": _finite(float(t60_all[k])),
                "bridge_amp": _finite(float(bridge_amp[k])),
                "volume_weight": _finite(float(np.asarray(modes.volume_weight)[k]))
                if hasattr(modes, "volume_weight") and modes.volume_weight is not None
                else None,
                "crown_amp": _finite(float(crown_amp[k])),
                "leg_amp": _finite(float(leg_amp[k])),
                "label": labels[k],
            }
        )

    checks: list[dict] = []
    a0_lo, a0_hi = profile.a0_hz
    checks.append(
        _check(
            "body.a0",
            "body",
            "a0_hz",
            a0_hz,
            f"{a0_lo:.0f}..{a0_hi:.0f} Hz",
            _corridor_status(a0_hz, a0_lo, a0_hi),
            f"A0 (воздушная мода) = {_fmt(a0_hz, 1)} Гц; коридор {a0_lo:.0f}..{a0_hi:.0f} Гц",
        )
    )
    b1m_lo, b1m_hi = profile.b1_minus_hz
    checks.append(
        _check(
            "body.b1_minus",
            "body",
            "b1_minus_hz",
            b1_minus,
            f"{b1m_lo:.0f}..{b1m_hi:.0f} Hz",
            _corridor_status(b1_minus, b1m_lo, b1m_hi),
            f"B1− = {_fmt(b1_minus, 1)} Гц; коридор {b1m_lo:.0f}..{b1m_hi:.0f} Гц",
        )
    )
    b1p_lo, b1p_hi = profile.b1_plus_hz
    checks.append(
        _check(
            "body.b1_plus",
            "body",
            "b1_plus_hz",
            b1_plus,
            f"{b1p_lo:.0f}..{b1p_hi:.0f} Hz",
            _corridor_status(b1_plus, b1p_lo, b1p_hi),
            f"B1+ = {_fmt(b1_plus, 1)} Гц; коридор {b1p_lo:.0f}..{b1p_hi:.0f} Гц",
        )
    )
    hill_lo, hill_hi = profile.bridge_hill_hz
    checks.append(
        _check(
            "body.bridge_hill",
            "body",
            "bridge_hill_hz",
            bridge_hill,
            f"{hill_lo:.0f}..{hill_hi:.0f} Hz",
            _corridor_status(bridge_hill, hill_lo, hill_hi),
            f"пик отклика моста = {_fmt(bridge_hill, 0)} Гц; коридор "
            f"{hill_lo:.0f}..{hill_hi:.0f} Гц",
        )
    )
    max_q_limit = float(profile.max_body_mode_q)
    checks.append(
        _check(
            "body.max_mode_q",
            "body",
            "max_q",
            max_q,
            f"<= {max_q_limit:.0f}",
            _upper_status(max_q, max_q_limit),
            f"максимальная Q моды корпуса = {_fmt(max_q, 1)} (лимит {max_q_limit:.0f})",
        )
    )
    strong_q_limit = float(profile.max_strong_bridge_mode_q)
    strong_detail = ""
    if strong_index is not None:
        strong_detail = (
            f" на моде {_fmt(float(freqs[strong_index]), 1)} Гц, "
            f"|bridge_amp|={_fmt(float(abs(bridge_amp[strong_index])), 2)}, "
            f"порог |amp|>={strong_amp_limit:.1f}"
        )
    checks.append(
        _check(
            "body.strong_bridge_mode_q",
            "body",
            "strong_bridge_mode_q",
            strong_bridge_mode_q,
            f"<= {strong_q_limit:.0f}",
            _upper_status(strong_bridge_mode_q, strong_q_limit),
            f"Q сильной моды подставки = {_fmt(strong_bridge_mode_q, 1)}"
            f" (лимит {strong_q_limit:.0f}){strong_detail}",
        )
    )
    crown_target = f"<= {CROWN_LEVER_WARN:.0f} (WARN), <= {CROWN_LEVER_FAIL:.0f} (FAIL)"
    if crown_lever_ratio is None:
        crown_status = "WARN"
    elif crown_lever_ratio <= CROWN_LEVER_WARN:
        crown_status = "PASS"
    elif crown_lever_ratio <= CROWN_LEVER_FAIL:
        crown_status = "WARN"
    else:
        crown_status = "FAIL"
    checks.append(
        _check(
            "body.crown_lever_ratio",
            "body",
            "crown_lever_ratio",
            crown_lever_ratio,
            crown_target,
            crown_status,
            f"корона/дека = {_fmt(crown_lever_ratio, 1)} "
            f"(crown_max={_fmt(crown_amp_max)}, mean_leg={_fmt(mean_leg_amp)}); "
            f"> {CROWN_LEVER_WARN:.0f} подозрительно, > {CROWN_LEVER_FAIL:.0f} — дефект",
        )
    )

    return {
        "a0_hz": a0_hz,
        "b1_minus_hz": b1_minus,
        "b1_plus_hz": b1_plus,
        "bridge_hill_hz": bridge_hill,
        "max_q": max_q,
        "strong_bridge_mode_q": strong_bridge_mode_q,
        "crown_lever_ratio": crown_lever_ratio,
        "crown_amp_max": crown_amp_max,
        "mean_leg_amp": mean_leg_amp,
        "crown_definition": {
            "vectors_orientation": (
                "vectors имеют форму (n_dofs, n_modes): строка — DOF, столбец — "
                "мода (scipy.linalg.eigh); bridge_amp = vectors[i_bridge, :]"
            ),
            "crown_amp": (
                "|vectors[i_bridge, k]| — амплитуда качания короны подставки в моде k; "
                "i_bridge = индекс DOF с label == 'bridge'"
            ),
            "leg_amp": (
                "mean по DOF верхней деки (label startswith 'top') от |vectors[i, k]| — "
                "честный аналог среднего движения двух ног: BodyModes не переносит "
                "вектор feet, через который BodyCompiler.assemble связывает подставку "
                "с декой"
            ),
            "crown_lever_ratio": (
                "max_k crown_amp[k] / mean_k leg_amp[k]; > 10 подозрительно, "
                "> 25 — дефект «корона качает всю деку»"
            ),
        },
        "modes": modes_table,
        "checks": checks,
    }


# ─────────────────────────────────────────────────────── полосы энергии


def _radiation_branches(
    modes,
    fs: float,
    body_area: float,
    n_samples: int = BODY_AUDIT_SAMPLES,
):
    """Векторизованный аналог body_audit из orch-bench: ModalBody.drive(1)+Radiation.

    Возвращает (lo, hi, total, cutoff_hz): нижняя ветвь (объёмное ускорение),
    верхняя (скорость подставки) и их сумма — по отсчёту на точку.
    """
    fs = float(fs)
    area = float(body_area) if body_area and math.isfinite(float(body_area)) else 0.2
    freqs = np.asarray(modes.freqs, dtype=float).ravel()
    alphas = np.asarray(modes.alphas, dtype=float).ravel()
    amps = np.asarray(modes.bridge_amp, dtype=float).ravel()
    volw = np.asarray(getattr(modes, "volume_weight", np.zeros_like(freqs)), dtype=float).ravel()
    if volw.size != freqs.size:
        volw = np.zeros_like(freqs)
    keep = (freqs > 0.0) & (freqs < 0.499 * fs)
    freqs, alphas, amps, volw = freqs[keep], alphas[keep], amps[keep], volw[keep]
    n = int(n_samples)
    if freqs.size == 0:
        zero = np.zeros(n)
        return zero, zero.copy(), zero.copy(), None

    alpha = np.maximum(alphas, 1e-12)
    omega = 2.0 * math.pi * freqs
    theta = omega / fs
    drive_re = amps * np.sin(theta) / omega**2
    drive_im = amps * (1.0 - np.cos(theta)) / omega**2
    psi_omega = amps * omega

    t = np.arange(1, n + 1, dtype=float)
    volume = np.zeros(n)
    velocity = np.zeros(n)
    for k in range(freqs.size):
        phase = theta[k] * t
        decay = np.exp(-alpha[k] / fs * t)
        sine = np.sin(phase)
        cosine = np.cos(phase)
        volume += volw[k] * decay * (drive_im[k] * sine + drive_re[k] * cosine)
        velocity += psi_omega[k] * decay * (drive_im[k] * cosine - drive_re[k] * sine)

    a_eff = math.sqrt(max(area, 1e-9) / math.pi)
    cutoff = 343.0 / (2.0 * math.pi * a_eff)
    pole = math.exp(-2.0 * math.pi * cutoff / fs)
    coeff = 2.0 * math.pi * cutoff * area * 0.55

    accel = np.empty(n)
    accel[0] = volume[0] * fs * fs
    if n > 1:
        accel[1] = (volume[1] - 2.0 * volume[0]) * fs * fs
    if n > 2:
        accel[2:] = (volume[2:] - 2.0 * volume[1:-1] + volume[:-2]) * fs * fs
    lo = _signal.lfilter([1.0 - pole], [1.0, -pole], accel)
    hi = _signal.lfilter([pole, -pole], [1.0, -pole], velocity * coeff)
    return lo, hi, lo + hi, _finite(cutoff)


def _spectrum_metrics(x: np.ndarray, fs: float) -> dict:
    """Полосы/центроид/peak-to-median по спектру мощности сигнала."""
    n = int(len(x))
    if n < 8:
        return {
            "band_energy_pct": [None] * len(BANDS_HZ),
            "spectral_centroid_hz": None,
            "peak_to_median_db": None,
        }
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / float(fs))
    total_mask = (freqs >= 60.0) & (freqs <= 20000.0)
    total = float(power[total_mask].sum())
    shares: list[float | None] = []
    for lo, hi in BANDS_HZ:
        mask = (freqs >= lo) & (freqs < hi)
        if total > 0.0:
            shares.append(_finite(100.0 * float(power[mask].sum()) / total))
        else:
            shares.append(None)
    centroid = None
    if total > 0.0:
        centroid = _finite(float((power * freqs).sum() / max(float(power.sum()), 1e-300)))
    p2m = None
    band = (freqs >= 100.0) & (freqs <= 5000.0)
    if np.any(band):
        peak = float(power[band].max())
        median = float(np.median(power[band]))
        if peak > 0.0 and median > 0.0:
            p2m = _finite(10.0 * math.log10(peak / median))
    return {
        "band_energy_pct": shares,
        "spectral_centroid_hz": centroid,
        "peak_to_median_db": p2m,
    }


def audit_body_bands(modes, fs: float = 48000.0, body_area: float | None = None,
                     n_samples: int = BODY_AUDIT_SAMPLES) -> dict:
    """Полосной аудит излучения корпуса на Python (аналог Rust ``body_audit``).

    Возвращает словарь с полосами полного давления, ветви объёмного ускорения и
    ветви скорости подставки — те же поля, что ``body_audit`` в ``orch-bench/1``.
    Если Rust-бина нет, эти числа служат заменой: та же физика, тот же
    ``Radiation``, только счёт в numpy.
    """
    _require_harness()
    if body_area is None:
        body_area = 0.2
    lo, hi, total, cutoff = _radiation_branches(modes, fs, body_area, n_samples)
    total_metrics = _spectrum_metrics(total, fs)
    lo_metrics = _spectrum_metrics(lo, fs)
    hi_metrics = _spectrum_metrics(hi, fs)
    peak = _finite(float(np.max(np.abs(total)))) if total.size else None
    rms = _finite(float(np.sqrt(np.mean(total * total)))) if total.size else None
    return {
        "method": "python_numpy_modal_radiation",
        "fs": _finite(fs),
        "n_samples": int(n_samples),
        "body_area": _finite(body_area),
        "ka1_cutoff_hz": cutoff,
        "bands_hz": [[lo_hz, hi_hz] for lo_hz, hi_hz in BANDS_HZ],
        "band_energy_pct": total_metrics["band_energy_pct"],
        "spectral_centroid_hz": total_metrics["spectral_centroid_hz"],
        "peak_to_median_db": total_metrics["peak_to_median_db"],
        "impulse_peak": peak,
        "rms": rms,
        "total_pressure": {
            "band_energy_pct": total_metrics["band_energy_pct"],
            "spectral_centroid_hz": total_metrics["spectral_centroid_hz"],
            "peak_to_median_db": total_metrics["peak_to_median_db"],
            "peak": peak,
            "rms": rms,
        },
        "volume_accel_branch": lo_metrics,
        "bridge_vel_branch": hi_metrics,
    }


# ─────────────────────────────────────────────────────── контактный аудит


def _bow_gesture(inst, width: float):
    """Жест для core-метрик: прижим/скорость из паспорта, beta — из ОБРАЗА.

    ``beta`` в ядре и образе — фиксированные 0.09 (lab/build_image.py, BETA), а
    паспортный ``bow.defaults.beta`` — стартовая ручка плагина. Контактный аудит
    меряет то, что реально играет ядро, поэтому берём ``CORE_BETA``; прижим и
    скорость — паспортные рабочие (0.9 Н / 0.25 м/с у виолончели).
    """
    raw = getattr(inst, "raw", {}) or {}
    bow_raw = raw.get("bow", {}) or {}
    defaults = bow_raw.get("defaults", {}) or {}
    rosin = bow.Rosin(
        mu_s=float(bow_raw.get("mu_static", 0.85)),
        mu_d=float(bow_raw.get("mu_dynamic", 0.28)),
        v0=float(bow_raw.get("v0", 0.10)),
    )
    return bow.BowGesture(
        force=float(defaults.get("force", 1.6)),
        velocity=float(defaults.get("velocity", 0.22)),
        beta=CORE_BETA,
        width=float(width),
        rosin=rosin,
    ), CORE_BETA


def _string_spec(spec) -> "string.StringSpec":
    """StringSpec с параметрами ОБРАЗА (damp_int = 2.8e-6), не паспортными.

    ``lab/build_image.py`` вшивает в образ внутренние потери по добротности
    стальной оплётки (DAMP_INT = 2.8e-6), а паспортные ``damp_int ~ 2e-5``
    оставлены на калибровку M6. Мерять контакт и потери по паспортным потерям —
    значит мерить другую струну (Python loss_ratio 2.64 против Rust 1.60).
    ``damp_air`` — паспортный: он один и тот же в образе и паспорте.
    """
    return string.StringSpec(
        name=spec.name,
        tuning_hz=spec.tuning_hz,
        mu=spec.mu,
        tension=spec.tension,
        EI=spec.EI,
        damp_air=spec.damp_air,
        damp_int=CORE_DAMP_INT,
        length=spec.length,
    )


def _contact_string_rows(inst, fs: float, duration_s: float) -> list:
    """Какие строки брать в контактный аудит: быстрый режим — две самые низкие."""
    strings = list(inst.strings)
    if duration_s < 0.5 and len(strings) > 2:
        strings = sorted(strings, key=lambda item: float(item.tuning_hz))[:2]
        strings.sort(key=lambda item: -float(item.tuning_hz))
    return strings


def _run_point_bow(spec, fs: float, gesture, n_samples: int) -> dict:
    """Точечный смычок (BowedString): срывы, прилипание, захват, атака force."""
    engine = waveguide.BowedString(spec, fs, gesture)
    out = engine.render(n_samples)
    lock_s = _finite(waveguide.lock_time(engine.contact_slip, fs, spec.f0))
    attack_s = _finite(bow.attack_time(out, fs))
    return {
        "engine": engine,
        "output": out,
        "slips_per_period": _finite(bow.slips_per_period(engine.contact_slip, fs, spec.f0)),
        "stick_fraction": _finite(waveguide.stick_fraction(engine.contact_slip)),
        "lock_time_s": lock_s,
        "attack_ms": _finite(attack_s * 1000.0) if attack_s is not None else None,
        "n_samples": int(n_samples),
    }


def audit_contact(
    inst,
    fs: float = 48000.0,
    hair_width: float | None = None,
    duration_s: float = 1.0,
    wide: bool = True,
) -> dict:
    """Контактный аудит смычка для каждой (или двух низких в быстром режиме) струны.

    Считает точечный смычок ``waveguide.BowedString`` и ленту конечной ширины
    ``waveguide.WideBowedString``: ``slips_per_period``, ``stick_fraction``,
    ``lock_time`` и (для точечного) атаку силы на подставке. Дополнительно лента
    прогоняется с жёстко прошитой шириной ядра ``0.014`` и с паспортной шириной —
    разница видна там, где ширина меняет число контактных точек (низкие струны).

    ``--quick``: ``duration_s=0.35`` — короткий прогон ленты, две самые низкие
    струны; точечный прогон всё равно длится ``QUICK_POINT_DURATION_S`` секунд,
    иначе атаку (десятки-сотни мс) на 0.35 с измерить нечем.
    """
    _require_harness()
    fs = float(fs)
    quick = duration_s < 0.5
    raw = getattr(inst, "raw", {}) or {}
    bow_raw = raw.get("bow", {}) or {}
    passport_width = (
        float(hair_width)
        if hair_width is not None
        else float(bow_raw.get("hair_width", CORE_HAIR_WIDTH_M))
    )
    point_duration = QUICK_POINT_DURATION_S if quick else float(duration_s)
    n_point = max(int(round(point_duration * fs)), 64)
    n_wide = max(int(round(float(duration_s) * fs)), 64)
    _gesture, beta = _bow_gesture(inst, passport_width)

    rows: list[dict] = []
    for index, spec in enumerate(_contact_string_rows(inst, fs, duration_s)):
        string_spec = _string_spec(spec)
        gesture, _ = _bow_gesture(inst, passport_width)
        point = _run_point_bow(string_spec, fs, gesture, n_point)

        wide_row = None
        core_row = None
        if wide:
            wide_gesture, _ = _bow_gesture(inst, passport_width)
            wide_engine = waveguide.WideBowedString(string_spec, fs, wide_gesture)
            wide_engine.render(n_wide)
            wide_row = {
                "width_m": _finite(passport_width),
                "n_points": int(wide_engine.bow_patch.n),
                "stick_fraction": _finite(waveguide.stick_fraction_wide(wide_engine)),
                "lock_time_s": _finite(
                    waveguide.lock_time(wide_engine.contact_slip, fs, string_spec.f0)
                ),
                "slip_rms": _finite(float(np.sqrt(np.mean(wide_engine.contact_slip**2)))),
            }
            if abs(passport_width - CORE_HAIR_WIDTH_M) > 1e-9:
                core_gesture, _ = _bow_gesture(inst, CORE_HAIR_WIDTH_M)
                core_engine = waveguide.WideBowedString(string_spec, fs, core_gesture)
                core_engine.render(n_wide)
                core_row = {
                    "width_m": CORE_HAIR_WIDTH_M,
                    "n_points": int(core_engine.bow_patch.n),
                    "stick_fraction": _finite(waveguide.stick_fraction_wide(core_engine)),
                    "lock_time_s": _finite(
                        waveguide.lock_time(core_engine.contact_slip, fs, string_spec.f0)
                    ),
                    "slip_rms": _finite(float(np.sqrt(np.mean(core_engine.contact_slip**2)))),
                }

        rows.append(
            {
                "index": int(index),
                "name": string_spec.name,
                "damp_int": CORE_DAMP_INT,
                "beta": CORE_BETA,
                "f0_hz": _finite(string_spec.f0),
                "z_string": _finite(math.sqrt(string_spec.tension * string_spec.mu)),
                "point": {
                    "slips_per_period": point["slips_per_period"],
                    "stick_fraction": point["stick_fraction"],
                    "lock_time_s": point["lock_time_s"],
                    "lock_time_ms": _finite(point["lock_time_s"] * 1000.0)
                    if point["lock_time_s"] is not None
                    else None,
                    "attack_ms": point["attack_ms"],
                    "n_samples": point["n_samples"],
                },
                "wide": wide_row,
                "core_width": core_row,
            }
        )

    slips = [row["point"]["slips_per_period"] for row in rows]
    slips = [value for value in slips if value is not None]
    sticks = [row["point"]["stick_fraction"] for row in rows]
    sticks = [value for value in sticks if value is not None]
    locks = [row["point"]["lock_time_ms"] for row in rows]
    locks = [value for value in locks if value is not None]
    attacks = [row["point"]["attack_ms"] for row in rows]
    attacks = [value for value in attacks if value is not None]
    wide_sticks = [row["wide"]["stick_fraction"] for row in rows if row["wide"]]
    wide_sticks = [value for value in wide_sticks if value is not None]
    core_sticks = [row["core_width"]["stick_fraction"] for row in rows if row["core_width"]]
    core_sticks = [value for value in core_sticks if value is not None]

    width_delta = _finite(CORE_HAIR_WIDTH_M - passport_width)
    stick_delta = None
    n_points_delta = None
    if wide_sticks and core_sticks and len(wide_sticks) == len(core_sticks):
        stick_delta = _finite(float(np.mean(core_sticks) - np.mean(wide_sticks)))
    point_pairs = [
        (row["wide"]["n_points"], row["core_width"]["n_points"])
        for row in rows
        if row["wide"] and row["core_width"]
    ]
    if point_pairs:
        n_points_delta = [int(core - passport) for passport, core in point_pairs]

    return {
        "duration_s": _finite(duration_s),
        "point_duration_s": _finite(point_duration),
        "wide_duration_s": _finite(duration_s),
        "fs": _finite(fs),
        "hair_width_m": _finite(passport_width),
        "core_hair_width_m": CORE_HAIR_WIDTH_M,
        "width_delta_m": width_delta,
        "beta": _finite(beta),
        "parameters": {
            "damp_int": CORE_DAMP_INT,
            "beta": CORE_BETA,
            "damp_air": "passport",
            "force_hz": "passport bow.defaults",
            "source": "image (lab/build_image.py DAMP_INT/BETA)",
        },
        "quick": bool(quick),
        "strings": rows,
        "mean_slips_per_period": _finite(float(np.mean(slips))) if slips else None,
        "mean_point_stick_fraction": _finite(float(np.mean(sticks))) if sticks else None,
        "mean_wide_stick_fraction": _finite(float(np.mean(wide_sticks))) if wide_sticks else None,
        "mean_core_width_stick_fraction": _finite(float(np.mean(core_sticks)))
        if core_sticks
        else None,
        "width_stick_delta": stick_delta,
        "width_n_points_delta": n_points_delta,
        "max_lock_time_ms": _finite(float(np.max(locks))) if locks else None,
        "max_attack_ms": _finite(float(np.max(attacks))) if attacks else None,
        "all_strings": len(_contact_string_rows(inst, fs, duration_s)) == len(list(inst.strings)),
    }


# ─────────────────────────────────────────────── потери петли (для рекомендаций)


def _loop_loss_ratio(spec, fs: float, max_share: float | None = None) -> dict:
    """Отношение фактических потерь петли к аналитической цели на f0."""
    round_trip = float(fs) / float(spec.f0)
    if max_share is None:
        numtaps = int(waveguide.taps_for_loop(round_trip))
    else:
        numtaps = int(waveguide.taps_for_loop(round_trip, max_share=float(max_share)))
    loss = waveguide.LoopLoss(
        float(fs),
        spec.f0,
        spec.damp_air,
        spec.damp_int,
        numtaps=numtaps,
        q_floor=getattr(spec, "q_floor", None),
    )
    taps = np.asarray(loss.taps, dtype=float)
    _w, h = _signal.freqz(taps, worN=8192)
    freqs = _w / (2.0 * math.pi) * float(fs)
    index = int(np.argmin(np.abs(freqs - spec.f0)))
    h_mag = _finite(float(abs(h[index])))
    target = _finite(
        float(physics.loop_gain(np.array([spec.f0]), spec.f0, spec.damp_air, spec.damp_int,
                                getattr(spec, "q_floor", None))[0])
    )
    ratio = None
    if h_mag is not None and target is not None:
        ratio = _finite((1.0 - h_mag) / max(1.0 - target, 1e-12))
    n_taps = int(len(taps))
    delay = float((n_taps - 1) / 2.0)
    period = float(fs) / float(spec.f0)
    return {
        "f0_hz": _finite(spec.f0),
        "n_taps": n_taps,
        "group_delay_samples": _finite(delay),
        "delay_share_of_period": _finite(delay / period) if period > 0 else None,
        "h_mag": h_mag,
        "loop_gain_target": target,
        "loss_ratio": ratio,
        "max_share": _finite(max_share) if max_share is not None else None,
    }


def audit_loop_loss(inst, fs: float = 48000.0) -> dict:
    """Потери петли по каждой струне (нулевой сдвиг) и их худшие значения."""
    rows = []
    for spec in inst.strings:
        try:
            rows.append(
                {"string": spec.name, "damp_int": CORE_DAMP_INT,
                 **_loop_loss_ratio(_string_spec(spec), fs)}
            )
        except Exception as exc:  # физика не должна ронять отчёт
            rows.append({"string": spec.name, "error": f"{type(exc).__name__}: {exc}"})
    ratios = [row["loss_ratio"] for row in rows if _finite(row.get("loss_ratio")) is not None]
    shares = [
        row["delay_share_of_period"]
        for row in rows
        if _finite(row.get("delay_share_of_period")) is not None
    ]
    ratios = [float(value) for value in ratios]
    shares = [float(value) for value in shares]
    worst_ratio = max(ratios) if ratios else None
    worst_index = ratios.index(worst_ratio) if worst_ratio is not None else None
    worst_stem = next(
        (row for row in rows if _finite(row.get("loss_ratio")) == worst_ratio), None
    )
    worst_share = max(shares) if shares else None
    worst_share_row = next(
        (row for row in rows if _finite(row.get("delay_share_of_period")) == worst_share), None
    )
    return {
        "fs": _finite(fs),
        "method": "python_loop_loss_freqz",
        "parameters": {
            "damp_int": CORE_DAMP_INT,
            "damp_air": "passport",
            "source": "image (lab/build_image.py DAMP_INT)",
        },
        "strings": rows,
        "max_loss_ratio": _finite(worst_ratio),
        "max_loss_ratio_string": worst_stem["string"] if worst_stem else None,
        "max_delay_share": _finite(worst_share),
        "max_delay_share_string": worst_share_row["string"] if worst_share_row else None,
        "worst_index": worst_index,
    }


# ─────────────────────────────────────────────── Rust orch-bench


_RUST_TOP_KEYS = (
    "schema",
    "image_path",
    "image_fs",
    "fs",
    "body_area",
    "hair_width_m",
    "output_scale",
    "modes",
    "n_strings",
    "elapsed_s",
    "warnings",
    "wav_dir",
    "wav_files",
    "body_audit",
    "string_audit",
    "schelleng_scan",
    "phrase_suite",
)
_RUST_SHIFT_KEYS = ("shift", "target_hz", "loss", "arco", "pizz")
_RUST_LOSS_KEYS = (
    "n_taps",
    "group_delay_samples",
    "delay_share_of_period",
    "h_mag",
    "loop_gain_target",
    "loss_ratio",
)
_RUST_ARCO_KEYS = (
    "freq_hz",
    "pitch_error_cents",
    "attack_ms",
    "bridge_force_slope",
    "pressure_slope",
    "band_energy_pct",
    "spectral_centroid_hz",
    "rms_pa",
    "peak_pa",
    "crest_db",
    "slips_per_period",
    "stick_fraction",
)
_RUST_PIZZ_KEYS = (
    "freq_hz",
    "pitch_error_cents",
    "rms_pa",
    "peak_pa",
    "band_energy_pct",
    "spectral_centroid_hz",
)


def _iter_floats(obj):
    """Все float в JSON-структуре — для проверки на NaN/Inf."""
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_floats(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _iter_floats(value)
    elif isinstance(obj, float):
        yield obj


def validate_rust_json(data) -> list[str]:
    """Проверить JSON ``orch-bench/1`` по контракту; вернуть список нарушений."""
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["JSON верхнего уровня не объект"]
    for key in _RUST_TOP_KEYS:
        if key not in data:
            problems.append(f"нет верхнего ключа {key!r}")
    if data.get("schema") != BENCH_SCHEMA:
        problems.append(f"schema={data.get('schema')!r}, ожидалось {BENCH_SCHEMA!r}")
    for key in _iter_floats(data):
        if not math.isfinite(key):
            problems.append("в JSON есть NaN/Inf (контракт требует null)")
            break

    body_audit = data.get("body_audit")
    if isinstance(body_audit, dict):
        for key in ("n_modes", "ka1_cutoff_hz", "impulse_peak_pa", "rms_pa", "bands_hz",
                    "band_energy_pct", "total_pressure", "modes", "bridge_modes",
                    "mode_q_max", "strong_bridge_amp"):
            if key not in body_audit:
                problems.append(f"body_audit: нет ключа {key!r}")
        for branch in ("total_pressure", "volume_accel_branch", "bridge_vel_branch"):
            branch_data = body_audit.get(branch)
            if not isinstance(branch_data, dict):
                problems.append(f"body_audit.{branch}: отсутствует/не объект")
                continue
            if branch != "volume_accel_branch" and "spectral_centroid_hz" not in branch_data:
                problems.append(f"body_audit.{branch}: нет spectral_centroid_hz")
            if "peak_to_median_db" not in branch_data:
                problems.append(f"body_audit.{branch}: нет peak_to_median_db")
        shares = body_audit.get("band_energy_pct")
        if isinstance(shares, list):
            if len(shares) != 5:
                problems.append(f"body_audit.band_energy_pct: {len(shares)} полос вместо 5")
            finite = [_finite(value) for value in shares]
            if all(value is not None for value in finite):
                total = float(sum(finite))
                if abs(total - 100.0) > 1.0:
                    problems.append(
                        f"body_audit.band_energy_pct: сумма {total:.2f}% далека от 100%"
                    )
        bands = body_audit.get("bands_hz")
        if not (isinstance(bands, list) and len(bands) == 5
                and all(isinstance(pair, list) and len(pair) == 2 for pair in bands)):
            problems.append("body_audit.bands_hz: ожидалось 5 пар [lo, hi]")

    string_audit = data.get("string_audit")
    n_strings = data.get("n_strings")
    if isinstance(string_audit, list):
        if isinstance(n_strings, int) and len(string_audit) != n_strings:
            problems.append(
                f"string_audit: {len(string_audit)} струн, а n_strings={n_strings}"
            )
        for entry in string_audit:
            if not isinstance(entry, dict):
                problems.append("string_audit: элемент не объект")
                continue
            for key in ("string", "open_hz", "z_string", "shifts"):
                if key not in entry:
                    problems.append(f"string_audit[].{key}: нет ключа")
            shifts = entry.get("shifts")
            if isinstance(shifts, list):
                for shift in shifts:
                    if not isinstance(shift, dict):
                        problems.append("string_audit[].shifts: элемент не объект")
                        continue
                    for key in _RUST_SHIFT_KEYS:
                        if key not in shift:
                            problems.append(f"shifts[]: нет ключа {key!r}")
                    for field, keys in (
                        ("loss", _RUST_LOSS_KEYS),
                        ("arco", _RUST_ARCO_KEYS),
                        ("pizz", _RUST_PIZZ_KEYS),
                    ):
                        block = shift.get(field)
                        if not isinstance(block, dict):
                            problems.append(f"shifts[]{field}: не объект")
                            continue
                        for key in keys:
                            if key not in block:
                                problems.append(f"shifts[].{field}: нет ключа {key!r}")
                    arco = shift.get("arco")
                    if isinstance(arco, dict):
                        bands = arco.get("band_energy_pct")
                        if isinstance(bands, list) and len(bands) != 5:
                            problems.append("shifts[].arco.band_energy_pct: не 5 полос")
    else:
        problems.append("string_audit: не список")

    schelleng = data.get("schelleng_scan")
    if isinstance(schelleng, dict):
        for key in ("v_bow", "duration_s", "beta_grid", "k_grid", "strings"):
            if key not in schelleng:
                problems.append(f"schelleng_scan: нет ключа {key!r}")
        strings = schelleng.get("strings")
        if isinstance(strings, list):
            for entry in strings:
                if not isinstance(entry, dict):
                    problems.append("schelleng_scan.strings: элемент не объект")
                    continue
                if "rows" not in entry or not isinstance(entry["rows"], list):
                    problems.append("schelleng_scan.strings[].rows: нет списка")
                recommendation = entry.get("recommendation")
                if recommendation is not None:
                    if not isinstance(recommendation, dict):
                        problems.append("schelleng_scan.strings[].recommendation: не объект")
                    else:
                        for key in ("k_min", "e_min", "k_max", "e_max", "r2_min",
                                    "r2_max", "n_points"):
                            if key not in recommendation:
                                problems.append(f"schelleng recommendation: нет {key!r}")
    else:
        problems.append("schelleng_scan: отсутствует/не объект")

    phrase = data.get("phrase_suite")
    if isinstance(phrase, dict):
        for key in ("fast_detache_140bpm", "chord_fortissimo_headroom", "release_tail"):
            if not isinstance(phrase.get(key), dict):
                problems.append(f"phrase_suite.{key}: отсутствует/не объект")
        detache = phrase.get("fast_detache_140bpm")
        if isinstance(detache, dict):
            for key in ("bpm", "register_hz", "note_durations_s", "notes",
                        "rms_steady_pa", "short_to_steady_db", "loudness_spread_db",
                        "attack_ms_short"):
                if key not in detache:
                    problems.append(f"phrase_suite.fast_detache: нет {key!r}")
        chord = phrase.get("chord_fortissimo_headroom")
        if isinstance(chord, dict):
            for key in ("params", "max_pa", "peak_dbfs", "output_scale",
                        "recommended_output_scale", "target_dbfs"):
                if key not in chord:
                    problems.append(f"phrase_suite.chord: нет {key!r}")
        tail = phrase.get("release_tail")
        if isinstance(tail, dict):
            for key in ("damper", "silence_s", "residual_peak_pa",
                        "residual_rms_pa", "dbfs_peak", "dbfs_rms"):
                if key not in tail:
                    problems.append(f"phrase_suite.release_tail: нет {key!r}")
    else:
        problems.append("phrase_suite: отсутствует/не объект")
    return problems


def _rust_command(rust_bin: str, image_path: Path, fs: float, json_path: Path) -> list[str] | None:
    """Команда запуска бенча: готовый бинарь, иначе ``cargo run --release``."""
    candidates = [Path(rust_bin)]
    if not str(rust_bin).lower().endswith(".exe"):
        candidates.append(Path(str(rust_bin) + ".exe"))
    for candidate in candidates:
        if candidate.is_file():
            return [
                str(candidate),
                f"image={image_path}",
                f"fs={fs:g}",
                f"out={json_path}",
            ]
    cargo = shutil.which("cargo")
    if cargo is None:
        return None
    return [
        cargo,
        "run",
        "--release",
        "--offline",
        "--bin",
        "orch_bench",
        "--",
        f"image={image_path}",
        f"fs={fs:g}",
        f"out={json_path}",
    ]


def _scratch_dir(prefix: str) -> Path:
    """Временная папка под ``work/scratch``.

    ``tempfile.mkdtemp``/``TemporaryDirectory`` в Windows-sandbox создают каталог
    с DACL, недоступным процессу (py-io проверил фактически), поэтому временные
    файлы бенча живут в обычном каталоге проекта и чистятся явно.
    """
    base = ROOT / "work" / "scratch" / f"{prefix}{os.getpid()}_{int(time.time() * 1000)}"
    base.mkdir(parents=True, exist_ok=True)
    return base


def run_rust_bench(
    image_path: str | Path,
    *,
    fs: float = 48000.0,
    rust_bin: str = "target/release/orch_bench",
    out_path: str | Path | None = None,
    timeout: float = 240.0,
) -> dict:
    """Запустить Rust ``orch_bench`` и разобрать JSON; никогда не падать.

    Возвращает: ``status`` (``OK``/``FAIL``), ``command``, ``returncode``,
    ``elapsed_s``, ``data``, ``schema_problems``, ``warnings``, ``error``,
    ``json_path`` (или None). Ненулевой код, кривой JSON и несовпадение схемы —
    это FAIL-проверка ``rust.run``, а не исключение.
    """
    result: dict = {
        "status": "FAIL",
        "command": [],
        "returncode": None,
        "elapsed_s": None,
        "data": None,
        "schema_problems": [],
        "warnings": [],
        "error": None,
        "json_path": None,
        "image_path": str(image_path),
    }
    image = Path(image_path)
    if not image.is_absolute():
        image = (ROOT / image).resolve()
    if not image.is_file():
        result["error"] = f"образ инструмента не найден: {image}"
        return result

    temporary: Path | None = None
    if out_path is None:
        temporary = _scratch_dir("rust_")
        json_path = temporary / "orch_bench.json"
    else:
        json_path = Path(out_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
    command = _rust_command(rust_bin, image, float(fs), json_path)
    if command is None:
        result["error"] = (
            f"оркестратор бенча не найден: {rust_bin!r} отсутствует, cargo в PATH нет"
        )
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        return result
    result["command"] = list(command)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout),
            check=False,
        )
    except FileNotFoundError:
        result["error"] = f"не запускается: {command[0]}"
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        return result
    except subprocess.TimeoutExpired:
        result["elapsed_s"] = _finite(time.perf_counter() - started)
        result["error"] = f"таймаут {timeout:.0f} с"
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        return result
    result["elapsed_s"] = _finite(time.perf_counter() - started)
    result["returncode"] = int(proc.returncode)
    stderr_tail = "\n".join((proc.stderr or "").strip().splitlines()[-8:])
    if proc.returncode != 0:
        result["error"] = f"exit {proc.returncode}: {stderr_tail or 'нет stderr'}"
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        return result

    raw_text: str | None = None
    if json_path.is_file():
        try:
            raw_text = json_path.read_text(encoding="utf-8")
            result["json_path"] = str(json_path)
        except OSError as exc:
            result["error"] = f"не читается {json_path}: {exc}"
            if temporary is not None:
                shutil.rmtree(temporary, ignore_errors=True)
            return result
    elif (proc.stdout or "").strip():
        raw_text = proc.stdout
    if raw_text is None:
        result["error"] = "бенч не оставил JSON (ни в out=, ни в stdout)"
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        return result
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        result["error"] = f"битый JSON: {exc}"
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        return result

    result["data"] = data
    result["warnings"] = [str(item) for item in data.get("warnings", [])] if isinstance(data, dict) else []
    problems = validate_rust_json(data)
    result["schema_problems"] = problems
    result["status"] = "OK"
    if problems:
        result["error"] = f"схема orch-bench/1: {len(problems)} нарушений"
    if temporary is not None:
        shutil.rmtree(temporary, ignore_errors=True)
    return result


# ─────────────────────────────────────────── референсный рендер и уровень


def _render_reference_synth(inst, modes, fs: float, quick: bool, body_area: float | None) -> dict:
    """Рендер репрезентативной открытой ноты через WideBowedInstrument.

    Нужен и для ``ref_compare``, и для грубой оценки запаса по уровню, когда
    Rust-бенча нет. ``--quick`` — 0.35 с, иначе 1.5 с. Берётся ПЕРВАЯ струна:
    это опорная нота для оценочного headroom, а не для сравнения с рефами
    (для рефов :func:`_render_ref_synths` рендерит ноту под каждый файл).
    """
    _require_harness()
    duration = 0.35 if quick else 1.5
    spec = list(inst.strings)[0] if inst.strings else None
    if spec is None:
        return {"status": "ERROR", "error": "у инструмента нет струн", "synth": np.zeros(8),
                "duration_s": None, "peak": None}
    return _render_open_note(inst, modes, fs, spec, duration, body_area)


def _render_open_note(inst, modes, fs: float, spec, duration: float,
                      body_area: float | None) -> dict:
    """Отрендерить открытую ноту одной струны тем же движком, что и аудит.

    ``spec`` — паспортная струна (``schema.StringSpec``); смычковый жест
    берётся из паспорта инструмента (ширина ленты), поэтому сравнение с
    записью идёт «тем же смычком», каким аудит меряет контакт.

    Возвращает словарь со ``status`` = ``OK``/``ERROR``, именем струны, f0,
    пиком/RMS и ключом ``synth`` (сам сигнал; в отчёт не сериализуется).
    """
    _require_harness()
    string_spec = _string_spec(spec)
    gesture, _beta = _bow_gesture(inst, float((getattr(inst, "raw", {}) or {}).get(
        "bow", {}).get("hair_width", CORE_HAIR_WIDTH_M)))
    n_samples = max(int(round(duration * float(fs))), 256)
    try:
        engine = waveguide.WideBowedInstrument(
            string_spec,
            modes,
            float(fs),
            gesture,
            body_area=body_area,
        )
        synth = np.asarray(engine.render(n_samples), dtype=float)
    except Exception as exc:  # сигнал не должен ронять отчёт
        return {
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "synth": np.zeros(8),
            "duration_s": _finite(duration),
            "peak": None,
            "string": string_spec.name,
        }
    if not np.all(np.isfinite(synth)):
        synth = np.nan_to_num(synth, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "status": "OK",
        "string": string_spec.name,
        "f0_hz": _finite(string_spec.f0),
        "duration_s": _finite(duration),
        "n_samples": int(synth.size),
        "peak": _finite(float(np.max(np.abs(synth)))) if synth.size else None,
        "rms": _finite(float(np.sqrt(np.mean(synth * synth)))) if synth.size else None,
        "synth": synth,
    }


def _render_ref_synths(inst, modes, fs: float, quick: bool, body_area: float | None,
                       registry: dict | None) -> tuple[dict, list[dict]]:
    """Отрендерить синтез ПОД КАЖДЫЙ реф: нота в ноту, струна в струну.

    Правила подбора (совпадают с контрактом рефов):

    * берутся файлы с ``kind`` = ``open``/``note`` и артикуляцией arco (или
      без неё): фраза и «неизвестная» артикуляция пропускаются;
    * нота из имени файла → ближайшая струна инструмента с допуском 3 % по
      частоте (C2 к C2, A3 к A3): так LTAS сравнивается на одной высоте;
    * если струны нет или нота не читается — пара остаётся без синтеза и
      получит в ``ref_compare`` статус ``SKIPPED_NO_SYNTH``.

    Returns:
        ``(synth_by_ref, matched)``: словарь «имя файла → {synth, string, note,
        f0_hz}» для ``ref_compare.compare_refs`` и человекочитаемый список
        подборов (``ref``, ``string``, ``note``, ``f0_hz``) для отчёта.
    """
    _require_harness()
    if not isinstance(registry, dict) or refs is None:
        return {}, []
    fs = float(fs)
    duration = 0.35 if quick else 1.5
    strings = []
    for spec in list(getattr(inst, "strings", []) or []):
        try:
            string_spec = _string_spec(spec)
        except Exception:  # битый паспорт струны — пропускаем, а не падаем
            continue
        if string_spec is not None:
            strings.append(string_spec)
    synth_by_ref: dict = {}
    matched: list[dict] = []
    for item in registry.get("files") or []:
        if not item.get("valid", False):
            continue
        kind = str(item.get("kind") or "")
        articulation = item.get("articulation")
        note = item.get("note")
        if kind not in ("open", "note") or note is None:
            continue
        # Смычковый синтез сопоставим только со смычковой записью: pizz/фраза
        # пока не рендерятся py-эталоном и получат SKIPPED_NO_SYNTH.
        if articulation not in (None, "arco"):
            continue
        target = refs.note_frequency(note)
        if target is None or target <= 0.0:
            continue
        chosen = None
        for string_spec in strings:
            try:
                f0 = float(string_spec.f0)
            except (AttributeError, TypeError, ValueError):
                continue
            if abs(f0 - target) / target <= 0.03:
                chosen = string_spec
                break
        if chosen is None:
            continue
        info = _render_open_note(inst, modes, fs, chosen, duration, body_area)
        if info.get("status") != "OK":
            continue
        synth_by_ref[item["name"]] = {
            "synth": info["synth"],
            "string": info.get("string"),
            "note": note,
            "f0_hz": info.get("f0_hz"),
        }
        matched.append(
            {
                "ref": item["name"],
                "string": info.get("string"),
                "note": note,
                "ref_f0_hz": _finite(item.get("target_f0_hz")),
                "synth_f0_hz": _finite(info.get("f0_hz")),
            }
        )
    return synth_by_ref, matched


def _resolve_refs(refs_dir, no_refs: bool, family: str | None) -> dict:
    """Куда смотреть за рефами и что там: единая точка для аудита.

    ``--refs`` важнее окружения, окружение — важнее автопоиска
    ``lab/refs/<семейство>`` (см. :func:`harness.refs.resolve_dir`).
    ``no_refs=True`` отключает рефы полностью (герметичный прогон для CI).
    """
    resolved = refs.resolve_dir(None if no_refs else refs_dir, family)
    if no_refs:
        resolved = dict(resolved)
        resolved.update({"dir": None, "path": None, "source": "disabled"})
    directory = resolved.get("path")
    registry = refs.validate(directory, family) if directory is not None else refs.validate(None, family)
    registry = dict(registry)
    registry["source"] = resolved.get("source")
    lock = None
    lock_root = resolved.get("root")
    if lock_root is not None and (Path(lock_root) / "REFS.lock.json").is_file():
        try:
            lock = refs.verify_lock(lock_root)
        except Exception as exc:  # замок не должен ронять аудит
            lock = {"status": "MISMATCH", "error": f"{type(exc).__name__}: {exc}"}
    return {
        "dir": resolved.get("dir"),
        "path": directory,
        "root": resolved.get("root"),
        "source": resolved.get("source"),
        "candidates": resolved.get("candidates"),
        "registry": registry,
        "lock": lock,
    }


def estimate_headroom(inst, synth_info: dict, profile) -> dict:
    """Грубая оценка запаса аккорда fortissimo по одиночной ноте (fallback).

    ``peak_dbfs = 20log10(peak_pa · OUTPUT_SCALE)`` для худшего случая
    когерентного сложения всех струн. Это замена Rust-теста аккорда, а не его
    точный эквивалент: числа помечаются ``source=python_estimate``.
    """
    peak = _finite(synth_info.get("peak"))
    n_strings = max(len(getattr(inst, "strings", []) or []), 1)
    target = _finite(profile.chord_headroom_dbfs)
    if peak is None or peak <= 0.0 or target is None:
        return {
            "source": "python_estimate",
            "peak_pa": None,
            "chord_peak_pa": None,
            "peak_dbfs": None,
            "target_dbfs": target,
            "recommended_output_scale": None,
        }
    chord_peak = peak * n_strings
    peak_dbfs = 20.0 * math.log10(chord_peak * CORE_OUTPUT_SCALE + 1e-12)
    scale_factor = 10.0 ** ((target - peak_dbfs) / 20.0)
    recommended = CORE_OUTPUT_SCALE * min(max(scale_factor, 0.25), 4.0)
    return {
        "source": "python_estimate",
        "peak_pa": _finite(peak),
        "chord_peak_pa": _finite(chord_peak),
        "peak_dbfs": _finite(peak_dbfs),
        "target_dbfs": target,
        "recommended_output_scale": _finite(recommended),
        "reliable": bool(abs(peak_dbfs - target) <= 20.0),
    }


def _rust_headroom(rust) -> dict | None:
    """Взять поля headroom из Rust-аккорда, если бенч их дал."""
    data = _rust_data(rust)
    if data is None:
        return None
    chord = (data.get("phrase_suite") or {}).get("chord_fortissimo_headroom") or {}
    peak_dbfs = _finite(chord.get("peak_dbfs"))
    if peak_dbfs is None:
        return None
    return {
        "source": "rust chord_fortissimo",
        "peak_dbfs": peak_dbfs,
        "target_dbfs": _finite(chord.get("target_dbfs")),
        "max_pa": _finite(chord.get("max_pa")),
        "recommended_output_scale": _finite(chord.get("recommended_output_scale")),
        "reliable": True,
    }


# ─────────────────────────────────────────────────────── проверки


def _rust_data(rust) -> dict | None:
    """Данные бенча, если он прошёл и JSON — объект."""
    if isinstance(rust, dict) and rust.get("status") == "OK" and isinstance(rust.get("data"), dict):
        return rust["data"]
    return None


def _rust_shift_values(data: dict, shift: int, block: str, key: str) -> list[float]:
    """Значения поля по струнам для заданного сдвига (полутонов вверх)."""
    values: list[float] = []
    for entry in data.get("string_audit", []) or []:
        if not isinstance(entry, dict):
            continue
        for row in entry.get("shifts", []) or []:
            if not isinstance(row, dict):
                continue
            try:
                row_shift = int(row.get("shift", -1))
            except (TypeError, ValueError):
                continue
            if row_shift != shift:
                continue
            value = _finite((row.get(block) or {}).get(key))
            if value is not None:
                values.append(value)
    return values


def _rust_attack_rows(data: dict) -> list[tuple[float, str | None, int]]:
    """Все ``attack_ms`` из Rust arco: (значение, струна, сдвиг), только конечные."""
    rows: list[tuple[float, str | None, int]] = []
    for entry in data.get("string_audit") or []:
        if not isinstance(entry, dict):
            continue
        for row in entry.get("shifts") or []:
            if not isinstance(row, dict):
                continue
            try:
                shift = int(row.get("shift", -1))
            except (TypeError, ValueError):
                continue
            attack = _finite((row.get("arco") or {}).get("attack_ms"))
            if attack is not None:
                rows.append((attack, entry.get("string"), shift))
    return rows


def _patch_check(
    checks: list[dict],
    check_id: str,
    *,
    value,
    target: str,
    status: str,
    message: str,
    source: str = "rust",
) -> None:
    """Заменить проверку с данным id (если её нет — добавить)."""
    for index, item in enumerate(checks):
        if item.get("id") == check_id:
            checks[index] = _check(
                check_id,
                item.get("section", "body"),
                item.get("metric", check_id),
                value,
                target,
                status,
                message,
                source=source,
            )
            return
    checks.append(
        _check(check_id, "body", check_id, value, target, status, message, source=source)
    )


def _loss_ratio_status(value, limit: float) -> str:
    """Потери петли: PASS <= 1.20, WARN 1.20..limit, FAIL > limit."""
    number = _finite(value)
    if number is None:
        return "WARN"
    if number <= 1.20:
        return "PASS"
    if number <= limit:
        return "WARN"
    return "FAIL"


def build_checks(
    body_audit: dict,
    contact: dict,
    rust: dict | None = None,
    refs: dict | None = None,
    instrument_targets=None,
    *,
    loss: dict | None = None,
    headroom: dict | None = None,
    image_check: dict | None = None,
) -> list[dict]:
    """Собрать полный список проверок PASS/WARN/FAIL из всех измерений.

    Python-метрики — база; при наличии ``orch-bench/1`` его числа подменяют
    полосы, Q сильных мод, строй, атаку, потери, срывы/прилипание, headroom и
    остатки хвоста (``source="rust"``). Контактные метрики считаются по
    параметрам ОБРАЗА (``source="image"``). Без Rust соответствующие проверки
    помечаются WARN с ``value=None``, а не выдумываются.
    """
    _require_harness()
    profile = instrument_targets or _profile("bowed_string")
    checks: list[dict] = [dict(item) for item in body_audit.get("checks", [])]
    for item in checks:
        item.setdefault("source", "python")
    data = _rust_data(rust)

    # ── полосы энергии: Rust авторитетен, Python — замена
    bands = body_audit.get("bands") or {}
    band_pct = list(bands.get("band_energy_pct") or [])
    rust_band_pct = None
    if data is not None:
        rust_band_pct = (data.get("body_audit") or {}).get("total_pressure", {}).get(
            "band_energy_pct"
        )
    rust_bands_used = isinstance(rust_band_pct, list) and len(rust_band_pct) >= len(
        BAND_CHECK_KEYS
    )
    if image_check is not None:
        checks.append(dict(image_check))

    from harness import targets as _targets  # локально: модуль уже проверен

    for index, key in enumerate(BAND_CHECK_KEYS):
        low, high = _targets.band_bounds(key)
        value = None
        if rust_bands_used:
            value = _finite(rust_band_pct[index])
        if value is None and index < len(band_pct):
            value = _finite(band_pct[index])
        corridor = profile.band_share.get(key, (0.0, 100.0))
        if float(corridor[0]) <= 0.0:
            status = _upper_status(value, float(corridor[1]))
        elif float(corridor[1]) >= 100.0:
            status = _lower_status(value, float(corridor[0]))
        else:
            status = _corridor_status(value, float(corridor[0]), float(corridor[1]))
        checks.append(
            _check(
                f"body.band_{key}",
                "body",
                "band_energy_pct",
                value,
                f"{float(corridor[0]):.0f}..{float(corridor[1]):.0f} %",
                status,
                f"доля энергии {low:.0f}..{high:.0f} Гц = {_fmt(value, 1)} %; "
                f"коридор {float(corridor[0]):.0f}..{float(corridor[1]):.0f} %; "
                f"источник: {'rust body_audit.total_pressure' if rust_bands_used else 'python body_bands'}",
                source="rust" if rust_bands_used else "python",
            )
        )

    # ── Q корпуса: Rust mode_q_max / bridge_mode_q_max авторитетны
    if data is not None:
        body_rust = data.get("body_audit") or {}
        rust_max_q = _finite(body_rust.get("mode_q_max"))
        if rust_max_q is not None:
            _patch_check(
                checks,
                "body.max_mode_q",
                value=rust_max_q,
                target=f"<= {float(profile.max_body_mode_q):.0f}",
                status=_upper_status(rust_max_q, float(profile.max_body_mode_q)),
                message=f"максимальная Q моды корпуса = {_fmt(rust_max_q, 1)} "
                f"(Rust mode_q_max; лимит {float(profile.max_body_mode_q):.0f})",
                source="rust",
            )
        rust_strong_q = _finite(body_rust.get("bridge_mode_q_max"))
        if rust_strong_q is not None:
            _patch_check(
                checks,
                "body.strong_bridge_mode_q",
                value=rust_strong_q,
                target=f"<= {float(profile.max_strong_bridge_mode_q):.0f}",
                status=_upper_status(rust_strong_q, float(profile.max_strong_bridge_mode_q)),
                message=f"Q сильной моды подставки = {_fmt(rust_strong_q, 1)} "
                f"(Rust bridge_mode_q_max; лимит {float(profile.max_strong_bridge_mode_q):.0f})",
                source="rust",
            )

    # ── контакт смычка: параметры ОБРАЗА (damp_int 2.8e-6, beta 0.09)
    beta = _finite(contact.get("beta")) or CORE_BETA
    expected_stick = 1.0 - beta
    slips_value = _finite(contact.get("mean_slips_per_period"))
    stick_value = _finite(contact.get("mean_point_stick_fraction"))
    if data is not None:
        rust_slips = _rust_shift_values(data, 0, "arco", "slips_per_period")
        rust_stick = _rust_shift_values(data, 0, "arco", "stick_fraction")
        if rust_slips:
            slips_value = _finite(float(np.mean(rust_slips)))
        if rust_stick:
            stick_value = _finite(float(np.mean(rust_stick)))
    slip_lo, slip_hi = profile.slips_per_period
    checks.append(
        _check(
            "contact.slips_per_period",
            "contact",
            "slips_per_period",
            slips_value,
            f"{slip_lo:.2f}..{slip_hi:.2f}",
            _corridor_status(slips_value, slip_lo, slip_hi),
            f"срывов на период = {_fmt(slips_value, 2)}; коридор "
            f"{slip_lo:.2f}..{slip_hi:.2f} (движение Гельмгольца — ровно 1); "
            f"источник: {'rust' if data is not None and rust_slips else 'image'}",
            source="rust" if data is not None and rust_slips else "image",
        )
    )
    stick_tol = float(profile.stick_fraction_tol)
    stick_diff = abs(stick_value - expected_stick) if stick_value is not None else None
    if stick_diff is None:
        stick_status = "WARN"
    elif stick_diff <= stick_tol:
        stick_status = "PASS"
    elif stick_diff <= 2.0 * stick_tol:
        stick_status = "WARN"
    else:
        stick_status = "FAIL"
    checks.append(
        _check(
            "contact.stick_fraction",
            "contact",
            "stick_fraction",
            stick_value,
            f"1-beta = {expected_stick:.3f} ± {stick_tol:.3f}",
            stick_status,
            f"доля прилипания = {_fmt(stick_value, 3)} при кинематике "
            f"1-beta = {expected_stick:.3f} (beta={beta:.3f}, image); допуск {stick_tol:.3f}",
            source="image",
        )
    )
    lock_value = _finite(contact.get("max_lock_time_ms"))
    checks.append(
        _check(
            "contact.lock_time",
            "contact",
            "lock_time_ms",
            lock_value,
            f"<= {float(profile.attack_target_ms):.0f} ms "
            f"(WARN до {float(profile.attack_warn_ms):.0f} ms)",
            _upper_status(
                lock_value,
                float(profile.attack_target_ms),
                warn_limit=float(profile.attack_warn_ms),
            ),
            f"захват Гельмгольца = {_fmt(lock_value, 0)} мс; цель "
            f"{float(profile.attack_target_ms):.0f} мс, предупреждение "
            f"{float(profile.attack_warn_ms):.0f} мс; источник: image",
            source="image",
        )
    )
    width = _finite(contact.get("hair_width_m"))
    width_delta = abs(width - CORE_HAIR_WIDTH_M) if width is not None else None
    if width_delta is None:
        width_status = "WARN"
    elif width_delta <= 5e-4:
        width_status = "PASS"
    elif width_delta <= 1e-3:
        width_status = "WARN"
    else:
        width_status = "FAIL"
    stick_delta = _finite(contact.get("width_stick_delta"))
    checks.append(
        _check(
            "contact.hair_width",
            "contact",
            "hair_width_m",
            width,
            f"= {CORE_HAIR_WIDTH_M:.4f} m (BOW_HAIR_WIDTH ядра)",
            width_status,
            f"паспортная ширина ленты = {_fmt(width, 4)} м; ядро прошито "
            f"{CORE_HAIR_WIDTH_M:.4f} м (Δ={_fmt(width_delta, 4)} м); "
            f"Δ прилипания паспорт→ядро = {_fmt(stick_delta, 3)}; источник: image",
            source="image",
        )
    )

    # ── строй / атака / потери: Rust в приоритете
    pitch_12 = _rust_shift_values(data, 12, "arco", "pitch_error_cents") if data else []
    pitch_19 = _rust_shift_values(data, 19, "arco", "pitch_error_cents") if data else []
    for check_id, values, limit_key in (
        ("string.pitch_error_12", pitch_12, "max_pitch_error_cents_12"),
        ("string.pitch_error_19", pitch_19, "max_pitch_error_cents_19"),
    ):
        limit = float(getattr(profile, limit_key))
        worst = max(values, key=abs) if values else None
        if worst is None:
            checks.append(
                _check(
                    check_id, "string", "pitch_error_cents", None,
                    f"|error| <= {limit:.0f} cents", "WARN",
                    "строй на сдвиге не измерен: нужен --run-rust (orch_bench string_audit)",
                    source="python",
                )
            )
            continue
        status = _upper_status(abs(worst), limit)
        checks.append(
            _check(
                check_id,
                "string",
                "pitch_error_cents",
                _finite(worst),
                f"|error| <= {limit:.0f} cents",
                status,
                f"худшая ошибка строя = {_fmt(worst, 1)} цент (предел {limit:.0f}); "
                f"источник: Rust string_audit",
                source="rust",
            )
        )

    attack_rows = _rust_attack_rows(data) if data is not None else []
    attack_values = [row[0] for row in attack_rows]
    attack_value = (
        max(attack_values) if attack_values else _finite(contact.get("max_attack_ms"))
    )
    attack_source = "rust" if attack_values else "python"
    checks.append(
        _check(
            "string.attack_ms",
            "string",
            "attack_ms",
            attack_value,
            f"<= {float(profile.attack_target_ms):.0f} ms "
            f"(WARN до {float(profile.attack_warn_ms):.0f} ms)",
            _upper_status(
                attack_value,
                float(profile.attack_target_ms),
                warn_limit=float(profile.attack_warn_ms),
            ),
            f"время атаки = {_fmt(attack_value, 0)} мс; цель "
            f"{float(profile.attack_target_ms):.0f} мс; источник: "
            f"{'Rust string_audit (max по струнам×сдвигам)' if attack_values else 'python bridge force (image-параметры)'}",
            source=attack_source,
        )
    )

    loss_ratios = _rust_shift_values(data, 0, "loss", "loss_ratio") if data else []
    loss_value = max(loss_ratios) if loss_ratios else _finite((loss or {}).get("max_loss_ratio"))
    loss_source = "rust" if loss_ratios else "python"
    checks.append(
        _check(
            "string.loss_ratio",
            "string",
            "loss_ratio",
            loss_value,
            f"<= {float(profile.max_loss_ratio):.2f} (PASS <= 1.20)",
            _loss_ratio_status(loss_value, float(profile.max_loss_ratio)),
            f"потери петли / цель = {_fmt(loss_value, 2)}; PASS <= 1.20, WARN до "
            f"{float(profile.max_loss_ratio):.2f}, дальше FAIL; источник: "
            f"{'Rust string_audit' if loss_ratios else 'python loop_loss (image damp_int)'}",
            source=loss_source,
        )
    )

    # ── фразы/громкость (только Rust)
    phrase = (data or {}).get("phrase_suite") or {}
    detache = phrase.get("fast_detache_140bpm") or {}
    # Семантика: короткие ноты должны быть не тише длинной опорной минус 6 дБ.
    short_limit = -6.0
    short_db = _finite(detache.get("short_to_steady_db"))
    checks.append(
        _check(
            "phrase.short_to_steady_db",
            "phrase",
            "short_to_steady_db",
            short_db,
            f">= {short_limit:.1f} dB (дефицит <= 6 dB)",
            _lower_status(short_db, short_limit, warn_factor=2.0),
            f"короткие 16-е относительно стационарной ноты = {_fmt(short_db, 1)} дБ; "
            f"PASS >= {short_limit:.1f}, WARN >= {short_limit * 2.0:.1f}, ниже — FAIL"
            + ("" if short_db is not None else " (нужен --run-rust)"),
            source="rust" if short_db is not None else "python",
        )
    )
    spread_db = _finite(detache.get("loudness_spread_db"))
    checks.append(
        _check(
            "phrase.loudness_spread_db",
            "phrase",
            "loudness_spread_db",
            spread_db,
            f"<= {float(profile.loudness_spread_db_max):.1f} dB",
            _upper_status(spread_db, float(profile.loudness_spread_db_max)),
            f"разброс громкости по нотам = {_fmt(spread_db, 1)} дБ; предел "
            f"{float(profile.loudness_spread_db_max):.1f} дБ"
            + ("" if spread_db is not None else " (нужен --run-rust)"),
            source="rust" if spread_db is not None else "python",
        )
    )

    # ── headroom: Rust-аккорд, иначе оценка по одиночной ноте
    chord = phrase.get("chord_fortissimo_headroom") or {}
    peak_dbfs = _finite(chord.get("peak_dbfs"))
    headroom_source = "rust"
    if peak_dbfs is None and headroom:
        peak_dbfs = _finite(headroom.get("peak_dbfs"))
        headroom_source = str(headroom.get("source", "python_estimate"))
    target_dbfs = float(profile.chord_headroom_dbfs)
    if peak_dbfs is None:
        headroom_status = "WARN"
    elif target_dbfs - 3.0 <= peak_dbfs <= target_dbfs + 1.0:
        headroom_status = "PASS"
    elif target_dbfs - 9.0 <= peak_dbfs <= max(0.0, target_dbfs + 1.0):
        headroom_status = "WARN"
    else:
        headroom_status = "FAIL"
    headroom_reliable = headroom_source.lower().startswith("rust") or bool(
        (headroom or {}).get("reliable")
    )
    if headroom_status == "FAIL" and not headroom_reliable:
        headroom_status = "WARN"
    checks.append(
        _check(
            "headroom.peak_dbfs",
            "headroom",
            "peak_dbfs",
            peak_dbfs,
            f"{target_dbfs:+.1f} dBFS ± 3 dB",
            headroom_status,
            f"пик аккорда fortissimo = {_fmt(peak_dbfs, 1)} dBFS при цели "
            f"{target_dbfs:+.1f} dBFS (OUTPUT_SCALE=1/669); источник: {headroom_source}"
            + ("" if headroom_reliable else "; python-оценка грубая, нужен --run-rust"),
            source="rust" if headroom_source.lower().startswith("rust") else "python",
        )
    )

    # ── остаток после снятия смычка: silence_s[i] <-> dbfs_peak[i] <-> dbfs_rms[i]
    tail = phrase.get("release_tail") or {}
    dbfs_peak = tail.get("dbfs_peak")
    dbfs_rms = tail.get("dbfs_rms")
    silence_marks = tail.get("silence_s")
    for level in (1.0, 3.0, 5.0):
        limit = float(profile.release_residual_dbfs.get(level, -60.0))
        index = None
        if isinstance(silence_marks, list):
            for position, mark in enumerate(silence_marks):
                marked = _finite(mark)
                if marked is not None and abs(marked - level) < 1e-6:
                    index = position
                    break
        if index is None:
            index = int(round(level)) - 1
        rms_value = None
        peak_value = None
        if isinstance(dbfs_rms, list) and 0 <= index < len(dbfs_rms):
            rms_value = _finite(dbfs_rms[index])
        if isinstance(dbfs_peak, list) and 0 <= index < len(dbfs_peak):
            peak_value = _finite(dbfs_peak[index])
        if peak_value is not None and abs(peak_value) > 900.0:
            peak_value = None  # -inf после замены на null-заглушку не показываем как число
        value = rms_value if rms_value is not None else peak_value
        status = (
            _upper_status(value, limit, warn_limit=limit + 6.0)
            if value is not None
            else "WARN"
        )
        checks.append(
            _check(
                f"tail.residual_dbfs_{int(level)}s",
                "tail",
                "residual_dbfs",
                value,
                f"<= {limit:.0f} dBFS",
                status,
                f"остаток RMS через {int(level)} с после снятия смычка = "
                f"{_fmt(value, 1)} dBFS (peak {_fmt(peak_value, 1)} dBFS); "
                f"предел {limit:.0f} dBFS"
                + ("" if value is not None else " (нужен --run-rust)"),
                source="rust" if value is not None else "python",
            )
        )

    # ── референсы
    registry = refs.get("registry") if isinstance(refs, dict) else None
    if isinstance(registry, dict):
        counts = registry.get("counts") or {}
        status = str(registry.get("status") or "")
        if status == "SKIPPED":
            checks.append(
                _check(
                    "refs.registry",
                    "refs",
                    "files",
                    float(counts.get("files") or 0.0),
                    "рефы заданы (lab/refs/<семейство>)",
                    "SKIPPED",
                    f"референсных записей нет: {registry.get('reason') or 'каталог не найден'}; "
                    "сравнение с настоящим инструментом не выполняется",
                    source="refs",
                )
            )
        elif status:
            problems = []
            if registry.get("missing"):
                problems.append("нет: " + ", ".join(registry["missing"]))
            if registry.get("invalid"):
                problems.append("битые: " + ", ".join(registry["invalid"]))
            if registry.get("recommended_missing"):
                problems.append("желательно: " + ", ".join(registry["recommended_missing"]))
            checks.append(
                _check(
                    "refs.registry",
                    "refs",
                    "required_present",
                    float(
                        counts.get("required_present")
                        if counts.get("required_present") is not None
                        else 0.0
                    ),
                    f"{int(counts.get('required_total') or 0)} обязательных файлов",
                    status if status in ("PASS", "WARN", "FAIL") else "WARN",
                    f"реестр рефов `{registry.get('refs_dir')}`: файлов {counts.get('files')}, "
                    f"валидных {counts.get('valid')}, обязательных "
                    f"{counts.get('required_present')}/{counts.get('required_total')}"
                    + ("; " + "; ".join(problems) if problems else ""),
                    source="refs",
                )
            )
        lock = refs.get("lock") if isinstance(refs, dict) else None
        if isinstance(lock, dict) and lock.get("status") and lock.get("status") != "MISSING":
            lock_ok = lock.get("status") == "OK"
            checks.append(
                _check(
                    "refs.lock",
                    "refs",
                    "n_files",
                    float(lock.get("n_files") or 0.0),
                    "sha256 локальных рефов совпадает с REFS.lock.json",
                    "PASS" if lock_ok else "FAIL",
                    f"замок `{lock.get('lock_path')}`: {lock.get('status')}"
                    + ("; " + ", ".join(lock.get("mismatched") or []) if lock.get("mismatched") else "")
                    + ("; нет: " + ", ".join(lock.get("missing") or []) if lock.get("missing") else ""),
                    source="refs",
                )
            )
        elif isinstance(registry, dict) and registry.get("status") not in (None, "SKIPPED"):
            checks.append(
                _check(
                    "refs.lock",
                    "refs",
                    "n_files",
                    None,
                    "REFS.lock.json собран",
                    "WARN",
                    "замок рефов не собран: `python -m harness.refs lock` — проверить "
                    "подлинность локальных записей нечем",
                    source="refs",
                )
            )

    if isinstance(refs, dict) and refs.get("status") == "OK":
        summary = refs.get("summary") or {}
        lsd = _finite(summary.get("mean_lsd_db"))
        checks.append(
            _check(
                "refs.ltas",
                "refs",
                "mean_lsd_db",
                lsd,
                "<= 6.0 dB (WARN), <= 3.0 dB PASS",
                "PASS"
                if lsd is not None and lsd <= 3.0
                else "WARN"
                if lsd is not None and lsd <= 6.0
                else "FAIL"
                if lsd is not None
                else "WARN",
                f"средний LSD LTAS = {_fmt(lsd, 2)} дБ по "
                f"{int(summary.get('n_pairs') or 0)} парам из {int(summary.get('n_total') or 0)} "
                f"файлов; пропущено без синтеза: {int(summary.get('n_skipped') or 0)}; "
                "порог PASS 3 дБ / WARN 6 дБ",
                source="python",
            )
        )
    elif isinstance(refs, dict) and refs.get("status") == "NO_MATCHED_PAIRS":
        checks.append(
            _check(
                "refs.ltas",
                "refs",
                "mean_lsd_db",
                None,
                "хотя бы одна сравниваемая пара",
                "SKIPPED",
                "рефы есть, но синтеза под их ноты/артикуляции нет: LTAS не считается "
                "(например, собраны только phrase_*/pizz_*)",
                source="refs",
            )
        )

    # ── сам Rust
    if rust is not None:
        ok = rust.get("status") == "OK"
        problems = list(rust.get("schema_problems") or [])
        checks.append(
            _check(
                "rust.run",
                "rust",
                "exit_code",
                rust.get("returncode"),
                "exit 0 + JSON orch-bench/1",
                "PASS" if ok else "FAIL",
                f"orch_bench: {'OK' if ok else 'FAIL'}; elapsed="
                f"{_fmt(rust.get('elapsed_s'), 1)} с; ошибка: {rust.get('error') or 'нет'}",
                source="rust",
            )
        )
        checks.append(
            _check(
                "rust.schema",
                "rust",
                "schema_problems",
                len(problems),
                "0 нарушений orch-bench/1",
                "PASS" if not problems else "FAIL",
                "схема orch-bench/1: "
                + (
                    "OK"
                    if not problems
                    else f"{len(problems)} нарушений: " + "; ".join(problems[:5])
                ),
                source="rust",
            )
        )
    return checks


# ─────────────────────────────────────────────────────── корневые причины


def _first_by(rows: list[dict], key: str) -> dict | None:
    """Первый словарь с непустым числовым полем key."""
    for row in rows:
        if _finite(row.get(key)) is not None:
            return row
    return None


def _root_causes(
    body_audit: dict,
    contact: dict,
    rust: dict | None,
    profile,
    loss: dict | None,
    headroom: dict | None,
) -> list[dict]:
    """Диагнозы по фактическим числам; без числа причина не выдаётся."""
    causes: list[dict] = []
    data = _rust_data(rust)
    modes = body_audit.get("modes") or []
    bands = body_audit.get("bands") or {}
    band_pct = bands.get("band_energy_pct") or []
    band_map: dict[str, float | None] = {}
    band_source = str(bands.get("method", "python"))
    for index, key in enumerate(BAND_CHECK_KEYS):
        band_map[key] = _finite(band_pct[index]) if index < len(band_pct) else None
    if data is not None:
        rust_shares = (data.get("body_audit") or {}).get("total_pressure", {}).get(
            "band_energy_pct"
        )
        if isinstance(rust_shares, list) and len(rust_shares) >= len(BAND_CHECK_KEYS):
            band_source = "rust body_audit.total_pressure"
            for index, key in enumerate(BAND_CHECK_KEYS):
                value = _finite(rust_shares[index])
                if value is not None:
                    band_map[key] = value

    crown_ratio = _finite(body_audit.get("crown_lever_ratio"))
    if crown_ratio is not None and crown_ratio > CROWN_LEVER_WARN:
        strongest = max(modes, key=lambda row: abs(_finite(row.get("bridge_amp")) or 0.0),
                        default=None)
        area = _finite(bands.get("body_area"))
        severity = "high" if crown_ratio > CROWN_LEVER_FAIL else "medium"
        evidence = (
            f"crown_lever_ratio={crown_ratio:.1f} (порог {CROWN_LEVER_FAIL:.0f}); "
            f"crown_max={_fmt(body_audit.get('crown_amp_max'), 2)}, "
            f"mean_leg={_fmt(body_audit.get('mean_leg_amp'), 4)}"
        )
        if strongest:
            evidence += (
                f"; сильнейшая мода {_fmt(strongest.get('freq_hz'), 1)} Гц, "
                f"Q={_fmt(strongest.get('q'), 1)}, "
                f"|bridge_amp|={_fmt(abs(_finite(strongest.get('bridge_amp')) or 0.0), 2)}"
            )
        if area is not None:
            evidence += f"; Radiation умножает скорость короны на площадь {area:.3f} м²"
        causes.append(
            {
                "id": "bridge_crown_radiation_leak",
                "severity": severity,
                "title": "Качание короны подставки излучается как движение всей деки",
                "evidence": evidence,
            }
        )

    if headroom:
        peak_dbfs = _finite(headroom.get("peak_dbfs"))
        target_dbfs = _finite(headroom.get("target_dbfs"))
        level_reliable = str(headroom.get("source", "")).lower().startswith("rust") or bool(
            headroom.get("reliable")
        )
        if (
            peak_dbfs is not None
            and target_dbfs is not None
            and level_reliable
            and abs(peak_dbfs - target_dbfs) > 6.0
        ):
            causes.append(
                    {
                        "id": "output_scale_level",
                        "severity": "high" if abs(peak_dbfs - target_dbfs) > 18.0 else "medium",
                        "title": "Глобальный уровень выхода не сажает громкое на целевую полку",
                        "evidence": (
                            f"peak_dbfs={peak_dbfs:.1f} dBFS против цели {target_dbfs:+.1f} dBFS "
                            f"(источник {headroom.get('source')}); OUTPUT_SCALE=1/669; "
                            f"рекомендованный множитель "
                            f"{_fmt(headroom.get('recommended_output_scale'), 5)}"
                        ),
                    }
                )

    width = _finite(contact.get("hair_width_m"))
    width_delta = _finite(contact.get("width_delta_m"))
    if width is not None and width_delta is not None and abs(width_delta) > 1e-3:
        deltas = contact.get("width_n_points_delta")
        causes.append(
            {
                "id": "hair_width_too_wide",
                "severity": "high",
                "title": "Лента волоса жёстко прошита 14 мм и игнорирует паспорт",
                "evidence": (
                    f"паспорт hair_width={width:.4f} м, ядро BOW_HAIR_WIDTH="
                    f"{CORE_HAIR_WIDTH_M:.4f} м (Δ={width_delta:+.4f} м); "
                    f"число контактных точек ядро−паспорт={deltas}; "
                    f"Δприлипания={_fmt(contact.get('width_stick_delta'), 3)}"
                ),
            }
        )

    if data is not None:
        schelleng_strings = (data.get("schelleng_scan") or {}).get("strings") or []
        recommendation = None
        for entry in schelleng_strings:
            if isinstance(entry, dict) and isinstance(entry.get("recommendation"), dict):
                recommendation = entry["recommendation"]
                break
        if recommendation:
            k_min = _finite(recommendation.get("k_min"))
            k_max = _finite(recommendation.get("k_max"))
            e_min = _finite(recommendation.get("e_min"))
            e_max = _finite(recommendation.get("e_max"))
            suspicious = (
                (k_max is not None and k_max > 3.0)
                or (k_min is not None and k_min < 0.5)
                or (e_min is not None and abs(e_min + 2.0) > 0.7)
                or (e_max is not None and abs(e_max + 1.0) > 0.5)
            )
            if suspicious:
                causes.append(
                    {
                        "id": "schelleng_bass_constants",
                        "severity": "medium",
                        "title": "Константы клина Шелленга не масштабируются от баса к виолончели",
                        "evidence": (
                            f"рекомендация F=k·beta^e: k_min={_fmt(k_min, 2)}, "
                            f"e_min={_fmt(e_min, 2)}, k_max={_fmt(k_max, 2)}, "
                            f"e_max={_fmt(e_max, 2)}; теория F_min~beta^-2, F_max~beta^-1; "
                            f"r2_min={_fmt(recommendation.get('r2_min'), 3)}, "
                            f"r2_max={_fmt(recommendation.get('r2_max'), 3)}"
                        ),
                    }
                )

    rust_loss_rows: list[dict] = []
    if data is not None:
        for entry in data.get("string_audit") or []:
            if not isinstance(entry, dict):
                continue
            for row in entry.get("shifts") or []:
                if not isinstance(row, dict):
                    continue
                try:
                    shift = int(row.get("shift", -1))
                except (TypeError, ValueError):
                    continue
                if shift != 0:
                    continue
                block = row.get("loss") or {}
                rust_loss_rows.append(
                    {
                        "string": entry.get("string"),
                        "n_taps": block.get("n_taps"),
                        "group_delay_samples": block.get("group_delay_samples"),
                        "delay_share_of_period": block.get("delay_share_of_period"),
                        "h_mag": block.get("h_mag"),
                        "loop_gain_target": block.get("loop_gain_target"),
                        "loss_ratio": block.get("loss_ratio"),
                    }
                )
    loss_rows: list[dict] = rust_loss_rows
    loss_source = "rust string_audit"
    if not loss_rows and loss:
        loss_rows = [row for row in loss.get("strings", []) if isinstance(row, dict)]
        loss_source = "python loop_loss"
    if loss_rows:
        ratio_rows = [
            row for row in loss_rows if _finite(row.get("loss_ratio")) is not None
        ]
        if ratio_rows:
            worst_row = max(
                ratio_rows, key=lambda row: _finite(row.get("loss_ratio")) or 0.0
            )
            worst_ratio = _finite(worst_row.get("loss_ratio"))
            if worst_ratio is not None and worst_ratio > float(profile.max_loss_ratio):
                causes.append(
                    {
                        "id": "loop_loss_extra_loss",
                        "severity": "high"
                        if worst_ratio > 1.8 * float(profile.max_loss_ratio)
                        else "medium",
                        "title": "Фильтр потерь петли теряет в разы больше аналитической цели",
                        "evidence": (
                            f"loss_ratio={worst_ratio:.2f} на струне "
                            f"{worst_row.get('string')} "
                            f"(H(f0)={_fmt(worst_row.get('h_mag'), 5)} против цели "
                            f"{_fmt(worst_row.get('loop_gain_target'), 5)}); допуск "
                            f"{float(profile.max_loss_ratio):.2f}; отводов="
                            f"{worst_row.get('n_taps')}, групповая задержка="
                            f"{_fmt(worst_row.get('group_delay_samples'), 0)} отсч.; "
                            f"источник: {loss_source}"
                        ),
                    }
                )
        share_rows = [
            row for row in loss_rows if _finite(row.get("delay_share_of_period")) is not None
        ]
        if share_rows:
            share_row = max(
                share_rows, key=lambda row: _finite(row.get("delay_share_of_period")) or 0.0
            )
            worst_share = _finite(share_row.get("delay_share_of_period"))
            if worst_share is not None and worst_share > GROUP_DELAY_WARN_SHARE:
                beta = _finite(contact.get("beta")) or CORE_BETA
                causes.append(
                    {
                        "id": "loop_loss_groupdelay_detune",
                        "severity": "medium",
                        "title": "Групповая задержка КИХ-потерь съедает период и сдвигает позицию смычка",
                        "evidence": (
                            f"задержка фильтра "
                            f"{_fmt(share_row.get('group_delay_samples'), 0)} отсч. "
                            f"= {worst_share * 100.0:.1f}% периода на струне "
                            f"{share_row.get('string')} (taps={share_row.get('n_taps')}); "
                            f"эффективная beta {beta:.3f} → {beta * (1.0 - worst_share):.3f}; "
                            f"источник: {loss_source}"
                        ),
                    }
                )

    attack_ms = _finite(contact.get("max_attack_ms"))
    attack_name = None
    slow = max(
        contact.get("strings", []),
        key=lambda row: _finite(row.get("point", {}).get("attack_ms")) or -1.0,
        default=None,
    )
    if slow:
        attack_name = slow.get("name")
    rust_attacks = _rust_attack_rows(data) if data is not None else []
    if rust_attacks:
        worst_attack = max(rust_attacks, key=lambda item: item[0])
        attack_ms = _finite(worst_attack[0])
        attack_name = f"{worst_attack[1]} (shift {worst_attack[2]})"
    if attack_ms is not None and attack_ms > float(profile.attack_warn_ms):
        evidence = (
            f"attack_ms={attack_ms:.0f} мс > порога {float(profile.attack_warn_ms):.0f} мс "
            f"(цель {float(profile.attack_target_ms):.0f} мс) на струне {attack_name or '?'}; "
            f"lock_time={_fmt(contact.get('max_lock_time_ms'), 0)} мс"
        )
        causes.append(
            {
                "id": "lock_time_slow_attack",
                "severity": "high",
                "title": "Атака: захват Гельмгольца длится сотни миллисекунд",
                "evidence": evidence,
            }
        )

    share_60 = band_map.get("60_250")
    share_250 = band_map.get("250_800")
    low_limit = float(profile.band_share["60_250"][0])
    if share_60 is not None and share_60 < low_limit:
        causes.append(
            {
                "id": "low_frequency_energy_deficit",
                "severity": "high" if share_60 < 0.5 * low_limit else "medium",
                "title": "Дефицит низких частот: корпус почти не излучает 60–250 Гц",
                "evidence": (
                    f"доля 60–250 Гц = {share_60:.1f}% при коридоре от {low_limit:.0f}%; "
                    f"250–800 Гц = {_fmt(share_250, 1)}% при коридоре от "
                    f"{float(profile.band_share['250_800'][0]):.0f}%; "
                    f"источник полос: {band_source}"
                ),
            }
        )

    share_800 = band_map.get("800_2000")
    share_2000 = band_map.get("2000_5000")
    high_limit = float(profile.band_share["800_2000"][1])
    if share_800 is not None and share_800 > high_limit:
        causes.append(
            {
                "id": "midrange_energy_excess",
                "severity": "high" if share_800 > 1.5 * high_limit else "medium",
                "title": "Избыток середины: энергия сбита в 800–2000 Гц",
                "evidence": (
                    f"доля 800–2000 Гц = {share_800:.1f}% при коридоре до {high_limit:.0f}%; "
                    f"2000–5000 Гц = {_fmt(share_2000, 1)}% при коридоре "
                    f"{float(profile.band_share['2000_5000'][0]):.0f}–"
                    f"{float(profile.band_share['2000_5000'][1]):.0f}%"
                ),
            }
        )
    return causes


# ─────────────────────────────────────────────────────── рекомендации


def _pick_loss_max_share(inst, fs: float, profile) -> tuple[float, list[dict]]:
    """Подобрать ``max_share`` фильтра потерь так, чтобы loss_ratio влез в допуск.

    Перебор идёт по контрактному списку ``LOSS_MAX_SHARE_CANDIDATES``; выбирается
    первый кандидат, у которого худший ``loss_ratio`` по струнам попадает в
    ``targets.max_loss_ratio``. Если такого нет, возвращается кандидат с
    НАИМЕНЬШИМ худшим отношением (то есть текущий 0.22, если уменьшение доли
    только ухудшает АЧХ) — это и есть честный вывод: ручкой ``max_share`` дефект
    не лечится.
    """
    limit = float(profile.max_loss_ratio)
    details: list[dict] = []
    best_share = float(LOSS_MAX_SHARE_CANDIDATES[0])
    best_worst: float | None = None
    for share in LOSS_MAX_SHARE_CANDIDATES:
        worst = None
        for spec in inst.strings:
            try:
                row = _loop_loss_ratio(_string_spec(spec), fs, max_share=share)
            except Exception:
                continue
            ratio = _finite(row.get("loss_ratio"))
            if ratio is not None:
                worst = ratio if worst is None else max(worst, ratio)
        details.append({"max_share": float(share), "worst_loss_ratio": _finite(worst)})
        if worst is not None:
            if best_worst is None or worst < best_worst:
                best_worst = worst
                best_share = float(share)
            if worst <= limit:
                return float(share), details
    return best_share, details


def _recommendations(
    inst,
    fs: float,
    body_audit: dict,
    contact: dict,
    rust: dict | None,
    profile,
    loss: dict | None,
    headroom: dict | None,
) -> dict:
    """Конкретные ручки для починки — числа из измерений, не из головы."""
    _require_harness()
    data = _rust_data(rust)
    notes: list[str] = []

    output_scale = None
    if data is not None:
        output_scale = _finite(
            (data.get("phrase_suite") or {})
            .get("chord_fortissimo_headroom", {})
            .get("recommended_output_scale")
        )
    if output_scale is None and headroom:
        reliable = str(headroom.get("source", "")).lower().startswith("rust") or bool(
            headroom.get("reliable")
        )
        if reliable:
            output_scale = _finite(headroom.get("recommended_output_scale"))
    if output_scale is None:
        output_scale = CORE_OUTPUT_SCALE
        notes.append(
            "output_scale: fallback OUTPUT_SCALE=1/669 — python-оценка уровня вне "
            "доверия, нужен --run-rust (chord_fortissimo_headroom)"
        )
    else:
        notes.append(
            f"output_scale: {_fmt(output_scale, 5)} (было 1/669={CORE_OUTPUT_SCALE:.5f}; "
            f"источник {'Rust chord' if data is not None else str((headroom or {}).get('source'))})"
        )

    bow_raw = (getattr(inst, "raw", {}) or {}).get("bow", {}) or {}
    hair_width = _finite(bow_raw.get("hair_width"))

    loss_max_share, loss_details = _pick_loss_max_share(inst, fs, profile)
    loss_limit = float(profile.max_loss_ratio)
    loss_meets = any(
        item["worst_loss_ratio"] is not None and item["worst_loss_ratio"] <= loss_limit
        for item in loss_details
    )
    detail_text = ", ".join(
        f"{item['max_share']:.2f}->{_fmt(item['worst_loss_ratio'], 2)}"
        for item in loss_details
    )
    if loss_meets:
        notes.append(
            f"loss_max_share: {loss_max_share:.2f} (было 0.22); худший loss_ratio по "
            f"кандидатам {detail_text}; допуск {loss_limit:.2f}"
        )
    else:
        notes.append(
            f"loss_max_share: ни один кандидат {list(LOSS_MAX_SHARE_CANDIDATES)} не даёт "
            f"loss_ratio <= {loss_limit:.2f} (худшие: {detail_text}); выбран "
            f"{loss_max_share:.2f} как минимум худшего отношения — ручкой max_share дефект "
            "не лечится: нужен фильтр с бо́льшим числом отводов и точной компенсацией "
            "групповой задержки (core compile::design_loop_loss)"
        )

    schelleng = None
    if data is not None:
        for entry in (data.get("schelleng_scan") or {}).get("strings", []) or []:
            recommendation = entry.get("recommendation") if isinstance(entry, dict) else None
            if not isinstance(recommendation, dict):
                continue
            candidate = {
                key: _finite(recommendation.get(key))
                for key in ("k_min", "e_min", "k_max", "e_max")
            }
            # Пропускаем null-рекомендации струн без стабильной зоны (n_points=0).
            if any(value is not None for value in candidate.values()):
                schelleng = candidate
                break
    if schelleng is not None:
        notes.append(
            "schelleng: клин из Rust-скана; пересчитать константы под масштаб "
            f"{profile.family} (k_min={_fmt(schelleng.get('k_min'))}, "
            f"k_max={_fmt(schelleng.get('k_max'))})"
        )
    else:
        notes.append("schelleng: нет Rust-скана — рекомендация не выдана")

    max_q = _finite(body_audit.get("max_q"))
    body_damping_scale = 1.0
    q_limit = float(profile.max_body_mode_q)
    if max_q is not None and max_q > q_limit:
        body_damping_scale = min(3.0, max(1.0, max_q / q_limit))
        notes.append(
            f"body_damping_scale: {body_damping_scale:.2f} (max Q {max_q:.1f} при лимите "
            f"{q_limit:.0f}; alpha умножается, частоты не двигаются)"
        )
    else:
        notes.append(f"body_damping_scale: 1.0 (max Q {_fmt(max_q, 1)} в пределах {q_limit:.0f})")

    crown = _finite(body_audit.get("crown_lever_ratio"))
    bridge_crown_gain = 1.0
    if crown is not None and crown > CROWN_LEVER_WARN:
        bridge_crown_gain = max(0.02, min(1.0, CROWN_LEVER_WARN / crown))
        notes.append(
            f"bridge_crown_gain: {bridge_crown_gain:.3f} — ослабить съём/вес короны так, "
            f"чтобы crown_lever_ratio={crown:.1f} вернулось к {CROWN_LEVER_WARN:.0f}"
        )
    else:
        notes.append(f"bridge_crown_gain: 1.0 (crown_lever_ratio={_fmt(crown, 1)})")

    if data is None:
        notes.append("Rust-бенч не запускался: полосы/Q/строй/атака — Python-аппроксимации")
    return {
        "output_scale": _finite(output_scale),
        "hair_width_m": hair_width,
        "loss_max_share": _finite(loss_max_share),
        "schelleng": schelleng,
        "body_damping_scale": _finite(body_damping_scale),
        "bridge_crown_gain": _finite(bridge_crown_gain),
        "notes": notes,
    }


# ─────────────────────────────────────────────────────── отчёт Markdown


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Markdown-таблица только с ASCII-рамками."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return lines


def report_markdown(report: dict) -> str:
    """Собрать Markdown-отчёт: вердикт, числа, причины, рекомендации.

    Все рамки/таблицы — ASCII-пайпы; текст UTF-8. Статусы в таблице полос и в
    таблице проверок берутся из ОДНОГО источника (``report["checks"]``), чтобы
    отчёт не расходился с машинным вердиктом.
    """
    instrument = report.get("instrument") or {}
    verdict = report.get("verdict") or {}
    counts = verdict.get("counts") or {}
    body = report.get("body") or {}
    bands = body.get("bands") or {}
    contact = report.get("contact") or {}
    rust = report.get("rust")
    data = _rust_data(rust)
    refs = report.get("refs") or {}
    checks = report.get("checks") or []
    check_map = {item.get("id"): item for item in checks}
    causes = report.get("root_causes") or []
    recommendations = report.get("recommendations") or {}
    image = report.get("image") or {}
    image_info = image.get("consistency") or {}

    lines: list[str] = []
    lines.append(f"# ORCH-HARNESS AUDIT — {instrument.get('id', 'instrument')}")
    lines.append("")
    lines.append(
        f"**VERDICT: {verdict.get('status', '?')}** — pass={counts.get('pass', 0)}, "
        f"warn={counts.get('warn', 0)}, fail={counts.get('fail', 0)}"
    )
    if verdict.get("fail_ids"):
        lines.append("")
        lines.append("FAIL: " + ", ".join(f"`{item}`" for item in verdict["fail_ids"]))
    lines.append("")
    lines.append(f"* generated_at: {report.get('generated_at')}")
    lines.append(f"* fs: {report.get('fs')} Гц; quick={report.get('quick')}")
    lines.append(
        f"* паспорт: `{instrument.get('path')}`; семейство: `{instrument.get('family')}`; "
        f"профиль целей: `{instrument.get('profile')}`"
    )
    lines.append("")

    lines.append("## Инструмент")
    lines.append("")
    contact_params = contact.get("parameters") or {}
    rows = [
        ["id", str(instrument.get("id"))],
        ["путь", str(instrument.get("path"))],
        ["семейство", str(instrument.get("family"))],
        ["струны", ", ".join(str(item) for item in instrument.get("strings", []))],
        ["мод корпуса", str(len(body.get("modes") or []))],
        ["площадь деки, м2", _fmt(bands.get("body_area"), 4)],
        ["A0, Гц", _fmt(body.get("a0_hz"), 1)],
        ["B1-, Гц", _fmt(body.get("b1_minus_hz"), 1)],
        ["B1+, Гц", _fmt(body.get("b1_plus_hz"), 1)],
        ["холм подставки, Гц", _fmt(body.get("bridge_hill_hz"), 0)],
        ["max Q", _fmt(body.get("max_q"), 1)],
        ["Q сильной моды", _fmt(body.get("strong_bridge_mode_q"), 1)],
        ["crown_lever_ratio", _fmt(body.get("crown_lever_ratio"), 1)],
        [
            "ширина ленты паспорт/ядро, м",
            f"{_fmt(contact.get('hair_width_m'), 4)} / {CORE_HAIR_WIDTH_M:.4f}",
        ],
        [
            "контакт: damp_int / beta / источник",
            f"{_fmt(contact_params.get('damp_int'), 8)} / "
            f"{_fmt(contact_params.get('beta'), 3)} / image",
        ],
    ]
    lines.extend(_md_table(["параметр", "значение"], rows))
    lines.append("")

    lines.append("## Образ (.orchimg)")
    lines.append("")
    if image_info:
        image_rows = [
            ["путь", str(image.get("path"))],
            ["скомпилирован в этом прогоне", "да" if image.get("compiled") else "нет"],
            ["fs, Гц", _fmt(image_info.get("image_fs"), 0)],
            ["площадь, м2", _fmt(image_info.get("image_body_area"), 4)],
            ["площадь по паспорту, м2", _fmt(image_info.get("expected_body_area"), 4)],
            ["струн (образ/паспорт)", f"{image_info.get('n_strings')}/{len(instrument.get('strings', []))}"],
            ["мод (образ/ожидание)", f"{image_info.get('n_modes')}/{image_info.get('expected_n_modes')}"],
            ["Δf0 max, %", _fmt((_finite(image_info.get("f0_max_rel_err")) or 0.0) * 100.0, 3)],
            ["Δплощади, %", _fmt((_finite(image_info.get("area_rel_err")) or 0.0) * 100.0, 2)],
            ["damp_int = 2.8e-6", "да" if image_info.get("damp_int_ok") else "НЕТ"],
            ["beta = 0.09", "да" if image_info.get("beta_ok") else "НЕТ"],
            ["байт", str(image_info.get("bytes"))],
        ]
        lines.extend(_md_table(["свойство", "значение"], image_rows))
        image_status = (image.get("check") or {}).get("status", "?")
        lines.append("")
        lines.append(f"image.consistency: **{image_status}**")
    else:
        lines.append(
            "образа нет или он не читается — `--run-rust` невозможен; "
            "пересоберите через `--compile`."
        )
    lines.append("")

    lines.append("## Моды корпуса (топ-12 по |bridge_amp|)")
    lines.append("")
    lines.append(
        "Определения: **crown** = `|vectors[i_bridge, k]|` (качание короны, DOF с "
        "label `bridge`); **legs** = среднее `|vectors[i, k]|` по DOF верхней деки "
        "(label `top*`) — честный аналог среднего движения двух ног, поскольку "
        "`BodyModes` не переносит foot-вектор из `BodyCompiler.assemble`. "
        "`crown_lever_ratio = max(crown) / mean(legs)`. Ориентация `vectors`: "
        "(n_dofs, n_modes), мода — столбец (`scipy.linalg.eigh`)."
    )
    lines.append("")
    modes = sorted(
        body.get("modes") or [],
        key=lambda row: abs(_finite(row.get("bridge_amp")) or 0.0),
        reverse=True,
    )[:12]
    mode_rows = [
        [
            str(row.get("index")),
            _fmt(row.get("freq_hz"), 1),
            _fmt(row.get("q"), 1),
            _fmt(row.get("t60_s"), 3),
            _fmt(row.get("bridge_amp"), 3),
            _fmt(row.get("volume_weight"), 4),
            _fmt(row.get("crown_amp"), 3),
            _fmt(row.get("leg_amp"), 5),
            str(row.get("label")),
        ]
        for row in modes
    ]
    lines.extend(
        _md_table(
            ["idx", "freq Hz", "Q", "T60 s", "bridge_amp", "volume_w", "crown", "legs", "label"],
            mode_rows,
        )
    )
    lines.append("")

    lines.append("## Струны и контакт")
    lines.append("")
    lines.append(
        "Параметры контакта — ОБРАЗ, не паспорт: `damp_int=2.8e-6`, `beta=0.09`, "
        "`damp_air` паспортный. Ширина ленты в колонках «шир» — паспортная, "
        "«14мм» — жёстко прошитая в ядре (BOW_HAIR_WIDTH). Источник: image."
    )
    lines.append("")
    string_rows = []
    for row in contact.get("strings") or []:
        point = row.get("point") or {}
        wide = row.get("wide") or {}
        core = row.get("core_width") or {}
        string_rows.append(
            [
                str(row.get("name")),
                _fmt(row.get("f0_hz"), 2),
                _fmt(row.get("z_string"), 3),
                _fmt(point.get("slips_per_period"), 2),
                _fmt(point.get("stick_fraction"), 3),
                _fmt(point.get("lock_time_ms"), 0),
                _fmt(point.get("attack_ms"), 0),
                _fmt(wide.get("stick_fraction"), 3),
                str(wide.get("n_points")),
                _fmt(core.get("stick_fraction"), 3),
                str(core.get("n_points")),
            ]
        )
    lines.extend(
        _md_table(
            ["струна", "f0 Hz", "Z", "slips", "stick", "lock ms", "attack ms",
             "stick шир", "N шир", "stick 14мм", "N 14мм"],
            string_rows,
        )
    )
    lines.append("")

    lines.append("## Атака (Rust arco, мс)")
    lines.append("")
    if data is not None:
        shifts_axis: list[int] = []
        attack_by_string: dict[str, dict[int, float | None]] = {}
        for entry in data.get("string_audit") or []:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("string"))
            attack_by_string[name] = {}
            for row in entry.get("shifts") or []:
                try:
                    shift = int(row.get("shift", -1))
                except (TypeError, ValueError):
                    continue
                if shift not in shifts_axis:
                    shifts_axis.append(shift)
                attack_by_string[name][shift] = _finite((row.get("arco") or {}).get("attack_ms"))
        shifts_axis.sort()
        attack_rows = []
        flat: list[tuple[float, str, int]] = []
        for name, values in attack_by_string.items():
            cells = [name] + [_fmt(values.get(shift), 0) for shift in shifts_axis]
            attack_rows.append(cells)
            for shift, value in values.items():
                if value is not None:
                    flat.append((value, name, shift))
        lines.extend(
            _md_table(["струна"] + [f"shift {shift}" for shift in shifts_axis], attack_rows)
        )
        if flat:
            values_only = sorted(value for value, _, _ in flat)
            median = values_only[len(values_only) // 2]
            worst = max(flat)
            lines.append("")
            lines.append(
                f"min={_fmt(values_only[0], 0)} мс, median={_fmt(median, 0)} мс, "
                f"max={_fmt(values_only[-1], 0)} мс; худшая атака — струна "
                f"{worst[1]}, shift {worst[2]} ({_fmt(worst[0], 0)} мс)."
            )
    else:
        lines.append("Rust не запускался (`--run-rust`); атака меряется fallback-путём.")
    lines.append("")

    lines.append("## Полосы энергии (полное давление)")
    lines.append("")
    band_share: dict[str, float | None] = {}
    rust_shares = None
    if data is not None:
        rust_shares = (data.get("body_audit") or {}).get("total_pressure", {}).get(
            "band_energy_pct"
        )
    facts = bands.get("band_energy_pct") or []
    band_rows = []
    for index, (lo, hi) in enumerate(BANDS_HZ):
        key = f"{int(lo)}_{int(hi)}"
        check = check_map.get(f"body.band_{key}")
        target = str(check.get("target")) if check else "-"
        value = None
        source = "python"
        if isinstance(rust_shares, list) and index < len(rust_shares):
            value = _finite(rust_shares[index])
            source = "rust"
        if value is None and index < len(facts):
            value = _finite(facts[index])
        status = str(check.get("status")) if check else "-"
        band_share[key] = value
        band_rows.append(
            [f"{lo:.0f}..{hi:.0f}", target, _fmt(value, 1), status, source]
        )
    lines.extend(_md_table(["полоса, Гц", "цель", "факт, %", "статус", "источник"], band_rows))
    lines.append("")

    lines.append("## Схема Шелленга")
    lines.append("")
    schelleng = (data or {}).get("schelleng_scan")
    if isinstance(schelleng, dict) and schelleng.get("strings"):
        lines.append(
            f"v_bow={_fmt(schelleng.get('v_bow'), 2)} м/с, "
            f"beta_grid={schelleng.get('beta_grid')}, "
            f"k_grid={len(schelleng.get('k_grid') or [])} точек."
        )
        lines.append("")
        wedge_rows = []
        recommendation_rows = []
        for entry in schelleng.get("strings") or []:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("string"))
            rows_data = [row for row in (entry.get("rows") or []) if isinstance(row, dict)]
            by_beta: dict[float, list[dict]] = {}
            for row in rows_data:
                beta = _finite(row.get("beta"))
                if beta is None:
                    continue
                by_beta.setdefault(beta, []).append(row)
            for beta in sorted(by_beta):
                stable_rows = [row for row in by_beta[beta] if row.get("stable")]
                if stable_rows:
                    k_values = [k for k in (_finite(row.get("k")) for row in stable_rows) if k is not None]
                    f_values = [f for f in (_finite(row.get("force_n")) for row in stable_rows) if f is not None]
                    wedge_rows.append(
                        [
                            name,
                            _fmt(beta, 3),
                            _fmt(min(k_values), 3) if k_values else "-",
                            _fmt(max(k_values), 3) if k_values else "-",
                            _fmt(min(f_values), 2) if f_values else "-",
                            _fmt(max(f_values), 2) if f_values else "-",
                        ]
                    )
                else:
                    wedge_rows.append([name, _fmt(beta, 3), "-", "-", "-", "-"])
            recommendation = entry.get("recommendation") or {}
            if isinstance(recommendation, dict):
                recommendation_rows.append(
                    [
                        name,
                        _fmt(_finite(entry.get("open_hz")), 2),
                        _fmt(recommendation.get("k_min"), 3),
                        _fmt(recommendation.get("e_min"), 3),
                        _fmt(recommendation.get("k_max"), 3),
                        _fmt(recommendation.get("e_max"), 3),
                        _fmt(recommendation.get("r2_min"), 3),
                        _fmt(recommendation.get("r2_max"), 3),
                        str(recommendation.get("n_points")),
                    ]
                )
        lines.extend(
            _md_table(
                ["струна", "beta", "k входа", "k выхода", "F_min, Н", "F_max, Н"],
                wedge_rows,
            )
        )
        lines.append("")
        lines.append("Рекомендация F = k·beta^e по краям клина:")
        lines.append("")
        lines.extend(
            _md_table(
                ["струна", "f0 Hz", "k_min", "e_min", "k_max", "e_max",
                 "r2_min", "r2_max", "точек"],
                recommendation_rows,
            )
        )
    else:
        lines.append("Rust-скан не запускался (`--run-rust`).")
    lines.append("")

    lines.append("## Референсы")
    lines.append("")
    registry = refs.get("registry") or {}
    summary = refs.get("summary") or {}
    lines.append(
        f"status: **{refs.get('status', '?')}**; refs_dir: `{refs.get('refs_dir')}`; "
        f"источник: `{refs.get('source')}`; реестр: **{registry.get('status', '?')}**; "
        f"пар: {summary.get('n_pairs')}/{summary.get('n_total')} "
        f"(без синтеза: {summary.get('n_skipped')})"
    )
    lines.append("")
    registry_files = registry.get("files") or []
    if registry_files:
        registry_rows = [
            [
                str(item.get("name")),
                str(item.get("note") or "-"),
                str(item.get("kind") or "-"),
                str(item.get("articulation") or "-"),
                _fmt(item.get("f0_hz"), 2),
                _fmt(item.get("pitch_error_cents"), 0),
                _fmt(item.get("duration_s"), 2),
                _fmt(item.get("peak_dbfs"), 1),
                "PASS" if item.get("valid", True) else "FAIL: " + "; ".join(item.get("problems") or []),
            ]
            for item in registry_files
        ]
        lines.extend(
            _md_table(
                ["файл", "нота", "вид", "артикул.", "f0 изм., Гц", "ошибка, центы",
                 "длина, с", "пик, dBFS", "валиден"],
                registry_rows,
            )
        )
        lines.append("")
    if registry.get("missing"):
        lines.append("нет обязательных: " + ", ".join(f"`{name}`" for name in registry["missing"]))
        lines.append("")
    if registry.get("recommended_missing"):
        lines.append(
            "нет желательных: " + ", ".join(f"`{name}`" for name in registry["recommended_missing"])
        )
        lines.append("")
    matched_pairs = [pair for pair in (refs.get("pairs") or []) if pair.get("status") == "OK"]
    if matched_pairs:
        pair_rows = [
            [
                str(pair.get("ref")),
                str(pair.get("note") or "-"),
                str(pair.get("string") or "-"),
                _fmt(pair.get("lsd_db"), 2),
                _fmt(pair.get("crest_delta_db"), 1),
                _fmt(pair.get("centroid_delta_hz"), 0),
                _fmt(pair.get("attack_delta_ms"), 0),
            ]
            for pair in matched_pairs
        ]
        lines.extend(
            _md_table(
                ["реф", "нота", "струна синтеза", "LSD, дБ", "crest Δ, дБ", "центроид Δ, Гц", "атака Δ, мс"],
                pair_rows,
            )
        )
        lines.append("")
    unmatched = [
        pair for pair in (refs.get("pairs") or []) if pair.get("status") == "SKIPPED_NO_SYNTH"
    ]
    if unmatched:
        lines.append(
            "пропущены без синтеза (в средний LSD не входят): "
            + ", ".join(f"`{pair.get('ref')}`" for pair in unmatched)
        )
        lines.append("")
    lock = refs.get("lock")
    if isinstance(lock, dict):
        lines.append(
            f"замок: **{lock.get('status')}** (`{lock.get('lock_path')}`); файлов "
            f"{lock.get('n_files')}"
            + ("; расхождения: " + ", ".join(lock.get("mismatched") or []) if lock.get("mismatched") else "")
        )
        lines.append("")
    lines.append("")

    lines.append("## Проверки")
    lines.append("")
    check_rows = [
        [
            f"`{item.get('id')}`",
            _fmt(item.get("value"), 3),
            str(item.get("target")),
            str(item.get("status")),
            str(item.get("source", "python")),
            str(item.get("message")),
        ]
        for item in checks
    ]
    lines.extend(
        _md_table(["id", "значение", "цель", "статус", "источник", "комментарий"], check_rows)
    )
    lines.append("")

    lines.append("## Корневые причины")
    lines.append("")
    if causes:
        for cause in causes:
            lines.append(
                f"- **{cause.get('id')}** [{cause.get('severity')}]: "
                f"{cause.get('title')} — {cause.get('evidence')}"
            )
    else:
        lines.append("Не выявлено по фактическим метрикам.")
    lines.append("")

    lines.append("## Рекомендации")
    lines.append("")
    recommendation_rows = [
        ["output_scale", _fmt(recommendations.get("output_scale"), 6)],
        ["hair_width_m", _fmt(recommendations.get("hair_width_m"), 5)],
        ["loss_max_share", _fmt(recommendations.get("loss_max_share"), 3)],
        ["body_damping_scale", _fmt(recommendations.get("body_damping_scale"), 3)],
        ["bridge_crown_gain", _fmt(recommendations.get("bridge_crown_gain"), 4)],
        [
            "schelleng",
            json.dumps(recommendations.get("schelleng"), ensure_ascii=False)
            if recommendations.get("schelleng")
            else "null",
        ],
    ]
    lines.extend(_md_table(["ручка", "значение"], recommendation_rows))
    lines.append("")
    for note in recommendations.get("notes") or []:
        lines.append(f"- {note}")
    lines.append("")

    artifacts = report.get("artifacts") or {}
    lines.append("## Артефакты")
    lines.append("")
    for key, value in artifacts.items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────── полный прогон


def _resolve_toml(toml_path: str | Path) -> Path:
    """Абсолютный путь паспорта: как передали, от cwd или от корня проекта."""
    candidate = Path(toml_path)
    if candidate.is_absolute():
        return candidate.resolve()
    for base in (Path.cwd(), ROOT):
        resolved = (base / candidate).resolve()
        if resolved.is_file():
            return resolved
    return (Path.cwd() / candidate).resolve()


def _default_image_path(toml: Path) -> Path:
    """``cello.orch.toml`` → ``cello.orchimg`` (не ``cello.orch.orchimg``)."""
    name = toml.name
    for suffix in (".orch.toml", ".toml"):
        if name.endswith(suffix):
            return toml.with_name(name[: -len(suffix)] + ".orchimg")
    return toml.with_suffix(".orchimg")


def _parse_orchimg(image_path: str | Path) -> dict:
    """Разобрать ``.orchimg`` — формат ``core/src/image.rs`` (без переизобретения).

    MAGIC "ORCHIMG2" | <2d fs, body_area> | <u32 n_strings> | на струну:
      5d (f0, mu, tension, length, beta), 3d (damp_air, damp_int, q_floor),
      u32 n_taps, n_taps*8 байт отводов, u8 torsion (+3d при torsion);
    затем u32 n_modes и 4 массива по n_modes*8 байт (freqs, alphas,
    bridge_amp, volume_weight).
    """
    import struct  # локально: нужен только здесь

    blob = Path(image_path).read_bytes()
    if blob[:8] != IMAGE_MAGIC:
        raise ValueError("нет сигнатуры ORCHIMG2")
    offset = 8

    def unpack(fmt: str, advance: int):
        nonlocal offset
        if offset + advance > len(blob):
            raise ValueError(f"обрез файла на смещении {offset}")
        values = struct.unpack_from(fmt, blob, offset)
        offset += advance
        return values

    image_fs, body_area = unpack("<2d", 16)
    (n_strings,) = unpack("<I", 4)
    if n_strings > 64:
        raise ValueError(f"нефизичное число струн {n_strings}")
    strings = []
    for _ in range(n_strings):
        f0, mu, tension, length, beta = unpack("<5d", 40)
        damp_air, damp_int, q_floor = unpack("<3d", 24)
        (n_taps,) = unpack("<I", 4)
        if n_taps > 10000:
            raise ValueError(f"нефизичное число отводов {n_taps}")
        if offset + n_taps * 8 > len(blob):
            raise ValueError("обрез: отводы фильтра потерь выходят за файл")
        offset += n_taps * 8
        (has_torsion,) = unpack("<B", 1)
        if has_torsion:
            offset += 24
            if offset > len(blob):
                raise ValueError("обрез: торсионные параметры")
        strings.append(
            {
                "f0_hz": _finite(f0),
                "beta": _finite(beta),
                "damp_air": _finite(damp_air),
                "damp_int": _finite(damp_int),
                "q_floor": _finite(q_floor),
                "n_taps": int(n_taps),
                "has_torsion": bool(has_torsion),
            }
        )
    (n_modes,) = unpack("<I", 4)
    arrays: dict[str, list[float]] = {}
    for name in ("freqs", "alphas", "bridge_amp", "volume_weight"):
        if offset + n_modes * 8 > len(blob):
            raise ValueError(f"обрез: массив {name} ({n_modes} мод)")
        arrays[name] = [
            float(value) for value in struct.unpack_from(f"<{n_modes}d", blob, offset)
        ]
        offset += n_modes * 8
    return {
        "fs": _finite(image_fs),
        "body_area": _finite(body_area),
        "n_strings": int(n_strings),
        "strings": strings,
        "n_modes": int(n_modes),
        "freqs": arrays["freqs"],
        "alphas": arrays["alphas"],
        "bridge_amp": arrays["bridge_amp"],
        "volume_weight": arrays["volume_weight"],
        "bytes": len(blob),
    }


def check_image_consistency(
    inst,
    image_path: str | Path,
    modes,
    body_area: float,
    fs: float = 48000.0,
) -> tuple[dict | None, dict]:
    """Сверить ``.orchimg`` с паспортом и параметрами, с которыми играет ядро.

    Ожидания считаются по ПАРАМЕТРАМ ОБРАЗА (damp_int 2.8e-6, beta 0.09, fs
    48000), а не по паспортным ``damp_int``. Возвращает (сводка образа|None, check).
    """
    image = Path(image_path)
    info: dict = {"path": str(image), "exists": image.is_file()}
    if not image.is_file():
        return None, _check(
            "image.consistency",
            "image",
            "exists",
            None,
            "образ .orchimg существует",
            "WARN",
            "образа нет: --run-rust невозможен; соберите его через --compile",
            source="image",
        )
    try:
        parsed = _parse_orchimg(image)
    except Exception as exc:  # битый образ — FAIL-проверка, не падение
        return None, _check(
            "image.consistency",
            "image",
            "parse",
            None,
            "образ читается по формату ORCHIMG2",
            "FAIL",
            f"образ {image} не читается: {type(exc).__name__}: {exc}; "
            "рекомендация: --compile",
            source="image",
        )

    expected_strings = [_string_spec(spec) for spec in getattr(inst, "strings", [])]
    expected_f0 = [float(spec.f0) for spec in expected_strings]
    expected_n_modes = int(np.count_nonzero(np.asarray(modes.freqs) < 0.45 * float(fs)))
    image_f0 = [row.get("f0_hz") for row in parsed["strings"]]
    f0_errors = []
    for image_value, expected in zip(image_f0, expected_f0):
        if _finite(image_value) is None or expected <= 0.0:
            f0_errors.append(math.inf)
        else:
            f0_errors.append(abs(image_value - expected) / expected)
    f0_rel = max(f0_errors) if f0_errors else math.inf
    area_expected = float(body_area)
    area_rel = (
        abs(parsed["body_area"] - area_expected) / area_expected
        if parsed["body_area"] and area_expected > 0.0
        else math.inf
    )
    strings_equal = parsed["n_strings"] == len(expected_strings)
    modes_equal = parsed["n_modes"] == expected_n_modes
    fs_ok = _finite(parsed["fs"]) is not None and abs(parsed["fs"] - float(fs)) < 1.0
    damp_int_ok = all(
        row.get("damp_int") is not None
        and abs(row["damp_int"] - CORE_DAMP_INT) <= 1e-9
        for row in parsed["strings"]
    )
    beta_ok = all(
        row.get("beta") is not None and abs(row["beta"] - CORE_BETA) <= 1e-6
        for row in parsed["strings"]
    )

    info.update(
        {
            "image_fs": _finite(parsed["fs"]),
            "image_body_area": _finite(parsed["body_area"]),
            "expected_body_area": _finite(area_expected),
            "n_strings": parsed["n_strings"],
            "n_modes": parsed["n_modes"],
            "expected_n_modes": expected_n_modes,
            "f0_max_rel_err": _finite(f0_rel),
            "area_rel_err": _finite(area_rel),
            "damp_int_ok": bool(damp_int_ok),
            "beta_ok": bool(beta_ok),
            "fs_ok": bool(fs_ok),
            "bytes": parsed["bytes"],
            "strings": parsed["strings"],
        }
    )
    if (
        strings_equal
        and modes_equal
        and fs_ok
        and damp_int_ok
        and beta_ok
        and f0_rel <= 0.005
        and area_rel <= 0.01
    ):
        status = "PASS"
    elif (
        strings_equal
        and fs_ok
        and f0_rel <= 0.02
        and area_rel <= 0.05
        and (modes_equal or parsed["n_modes"] >= expected_n_modes)
        and damp_int_ok
    ):
        status = "WARN"
    else:
        status = "FAIL"
    message = (
        f"образ {image.name}: fs={_fmt(parsed['fs'], 0)} Гц "
        f"(Δ {'OK' if fs_ok else 'нет'}), площадь={_fmt(parsed['body_area'], 4)} м² "
        f"(Δ {_fmt(area_rel * 100.0, 2)}%), струн {parsed['n_strings']}/"
        f"{len(expected_strings)}, мод {parsed['n_modes']}/{expected_n_modes}, "
        f"f0 Δ={_fmt(f0_rel * 100.0, 3)}%, damp_int "
        f"{'=2.8e-6' if damp_int_ok else 'НЕ 2.8e-6'}, beta "
        f"{'=0.09' if beta_ok else 'НЕ 0.09'}"
    )
    if status != "PASS":
        message += "; рекомендация: пересобрать образ через --compile"
    return info, _check(
        "image.consistency",
        "image",
        "f0_max_rel_err",
        _finite(f0_rel),
        "|Δf0| < 0.5%, |Δarea| < 1%, струны/моды/damp_int/beta совпадают",
        status,
        message,
        source="image",
    )


def _compile_image(toml_path: Path, image_path: Path) -> dict:
    """Пересобрать ``.orchimg`` существующим ``lab/build_image.py`` (subprocess)."""
    script = LAB / "build_image.py"
    if not script.is_file():
        raise RuntimeError(f"нет сборщика образа: {script}")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(script), str(toml_path), "-o", str(image_path)]
    proc = subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300.0,
        check=False,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-8:])
        raise RuntimeError(
            f"lab/build_image.py завершился с кодом {proc.returncode}: {tail or 'нет stderr'}"
        )
    if not image_path.is_file() or image_path.stat().st_size < 8:
        raise RuntimeError(f"сборщик не создал образ: {image_path}")
    return {
        "command": command,
        "stdout": (proc.stdout or "").strip(),
        "bytes": int(image_path.stat().st_size),
    }


def run_audit(
    toml_path,
    *,
    compile_image: bool = False,
    run_rust: bool = False,
    refs_dir=None,
    no_refs: bool = False,
    out_dir=None,
    fs: float = 48000.0,
    n_plate_modes: int = 60,
    order: int = 10,
    quad: int = 64,
    quick: bool = False,
    rust_bin: str = "target/release/orch_bench",
    write_reports: bool = True,
    image_out=None,
) -> dict:
    """Полный аудит инструмента. ``write_reports=False`` ничего не пишет на диск.

    Рефы: ``refs_dir`` — явный каталог; без него берётся ``ORCH_REFS_DIR`` или
    ``lab/refs/<семейство>`` (см. :func:`_resolve_refs`). ``no_refs=True``
    отключает сравнение полностью — герметичный прогон для CI без записей.
    """
    _require_harness()
    started = time.perf_counter()
    toml = _resolve_toml(toml_path)
    if not toml.is_file():
        raise FileNotFoundError(f"паспорт не найден: {toml}")
    fs = float(fs)
    # --quick НЕ трогает компайлер корпуса: полный набор (60/10/64) считается за
    # ~0.04 с, и только на нём воспроизводится дефект (мода 1673 Гц, Q=80.1,
    # |bridge_amp|=9.04). Быстрый режим сокращает лишь контактные прогоны и рендер.

    inst = schema.load(toml)
    profile = _profile(getattr(inst, "name", "") or getattr(inst, "family", ""))
    inst_id = instrument_id(inst, toml)

    image_path = (
        Path(image_out).resolve()
        if image_out is not None
        else _default_image_path(toml)
    )
    image_compiled = None
    if compile_image:
        image_compiled = _compile_image(toml, image_path)

    body_started = time.perf_counter()
    body_spec = passport.body_spec(inst, int(n_plate_modes), int(order), int(quad))
    body_area = float(plate.polygon_area(body_spec.top.outline))
    modes = body.BodyCompiler(body_spec).compile(couple_air=True, couple_post=True)
    body_compile_s = time.perf_counter() - body_started

    body_audit = audit_body_modes(modes, profile.family, fs=fs)
    bands_started = time.perf_counter()
    bands = audit_body_bands(modes, fs, body_area)
    bands_s = time.perf_counter() - bands_started
    body_audit["bands"] = bands
    body_audit["body_area_m2"] = _finite(body_area)
    body_audit["n_modes"] = int(len(modes.freqs))
    body_audit["fs"] = _finite(fs)

    contact = audit_contact(inst, fs, duration_s=0.35 if quick else 1.0)
    loss = audit_loop_loss(inst, fs)
    image_info, image_check = check_image_consistency(
        inst, image_path, modes, body_area, fs
    )
    synth_info = _render_reference_synth(inst, modes, fs, quick, body_area)
    refs_info = _resolve_refs(refs_dir, no_refs, profile.family)
    synth_by_ref, refs_matched = _render_ref_synths(
        inst, modes, fs, quick, body_area, refs_info.get("registry")
    )
    refs = ref_compare.compare_refs(
        synth_by_ref,
        fs,
        refs_info.get("path"),
        registry=refs_info.get("registry"),
        source=refs_info.get("source"),
    )
    refs["lock"] = refs_info.get("lock")
    refs["matched"] = refs_matched
    refs["candidates"] = refs_info.get("candidates")
    headroom = estimate_headroom(inst, synth_info, profile)
    synth_meta = {key: value for key, value in synth_info.items() if key != "synth"}

    rust = None
    rust_out = None
    if run_rust:
        if out_dir is not None and write_reports:
            rust_out = Path(out_dir) / f"{inst_id}_rust.json"
        rust = run_rust_bench(image_path, fs=fs, rust_bin=rust_bin, out_path=rust_out)
    rust_headroom = _rust_headroom(rust)
    if rust_headroom is not None:
        headroom.update(rust_headroom)

    checks = build_checks(
        body_audit,
        contact,
        rust=rust,
        refs=refs,
        instrument_targets=profile,
        loss=loss,
        headroom=headroom,
        image_check=image_check,
    )
    root_causes = _root_causes(body_audit, contact, rust, profile, loss, headroom)
    recommendations = _recommendations(
        inst, fs, body_audit, contact, rust, profile, loss, headroom
    )
    verdict = verdict_of(checks)

    report_dir = None
    if write_reports:
        report_dir = Path(out_dir) if out_dir is not None else ROOT / "renders" / "harness"
        report_dir = report_dir.resolve()
    artifacts: dict = {
        "report_json": str(report_dir / f"{inst_id}_report.json") if report_dir else None,
        "report_md": str(report_dir / f"{inst_id}_report.md") if report_dir else None,
        "image": str(image_path) if image_path.is_file() else None,
        "rust_json": rust.get("json_path") if isinstance(rust, dict) else None,
        "out_dir": str(report_dir) if report_dir else None,
    }

    report = {
        "schema": HARNESS_SCHEMA,
        "instrument": {
            "id": inst_id,
            "path": str(toml),
            "family": getattr(inst, "family", None),
            "profile": profile.family,
            "name": getattr(inst, "name", None),
            "strings": [spec.name for spec in inst.strings],
        },
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "argv": list(sys.argv),
        "fs": _finite(fs),
        "quick": bool(quick),
        "n_plate_modes": int(n_plate_modes),
        "order": int(order),
        "quad": int(quad),
        "timing": {
            "body_compile_s": _finite(body_compile_s),
            "body_bands_s": _finite(bands_s),
            "total_s": None,
        },
        "image": {
            "path": str(image_path),
            "exists": bool(image_path.is_file()),
            "compiled": image_compiled,
            "consistency": image_info,
            "check": image_check,
        },
        "body": body_audit,
        "contact": contact,
        "loss": loss,
        "synth": synth_meta,
        "headroom": headroom,
        "rust": rust,
        "refs": refs,
        "checks": checks,
        "root_causes": root_causes,
        "recommendations": recommendations,
        "verdict": verdict,
        "artifacts": artifacts,
    }
    report["timing"]["total_s"] = _finite(time.perf_counter() - started)
    report = _json_safe(report)

    if write_reports and report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        json_path = Path(artifacts["report_json"])
        md_path = Path(artifacts["report_md"])
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(report_markdown(report), encoding="utf-8")
    return report


def verdict_of(checks: list[dict]) -> dict:
    """Свод вердикта по проверкам: PASS, пока нет FAIL/WARN.

    ``SKIPPED`` — не выполненная проверка (нет рефов/бенча): она считается
    отдельно и на вердикт не влияет, иначе отсутствие данных выглядело бы как
    поломка.
    """
    counts = {"pass": 0, "warn": 0, "fail": 0, "skipped": 0}
    fail_ids: list[str] = []
    warn_ids: list[str] = []
    skipped_ids: list[str] = []
    for item in checks or []:
        status = item.get("status")
        if status == "FAIL":
            counts["fail"] += 1
            fail_ids.append(str(item.get("id")))
        elif status == "WARN":
            counts["warn"] += 1
            warn_ids.append(str(item.get("id")))
        elif status == "PASS":
            counts["pass"] += 1
        elif status == "SKIPPED":
            counts["skipped"] += 1
            skipped_ids.append(str(item.get("id")))
    if counts["fail"]:
        status = "FAIL"
    elif counts["warn"]:
        status = "WARN"
    else:
        status = "PASS"
    return {
        "status": status,
        "counts": counts,
        "fail_ids": fail_ids,
        "warn_ids": warn_ids,
        "skipped_ids": skipped_ids,
    }


# ─────────────────────────────────────────────────────── CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Аудит инструмента les.orchestra: корпус, смычок, Rust-бенч, отчёты",
    )
    parser.add_argument("toml", help="путь к паспорту .orch.toml")
    parser.add_argument("--compile", action="store_true", help="пересобрать .orchimg")
    parser.add_argument("--image-out", default=None, help="куда писать образ (по умолчанию рядом с toml)")
    parser.add_argument("--run-rust", action="store_true", help="запустить orch_bench и слить метрики")
    parser.add_argument(
        "--refs",
        default=None,
        help="папка с референсными .wav (по умолчанию ORCH_REFS_DIR или lab/refs/<семейство>)",
    )
    parser.add_argument(
        "--no-refs",
        action="store_true",
        help="не сравнивать с рефами (герметичный прогон без записей)",
    )
    parser.add_argument("--out-dir", default="renders/harness", help="папка отчётов")
    parser.add_argument("--strict", action="store_true", help="exit 1 при любом FAIL")
    parser.add_argument("--fs", type=float, default=48000.0, help="частота дискретизации прогона")
    parser.add_argument("--n-plate-modes", type=int, default=60, help="мод на деку")
    parser.add_argument("--order", type=int, default=10, help="порядок базиса пластин")
    parser.add_argument("--quad", type=int, default=64, help="квадратура пластин")
    parser.add_argument("--quick", action="store_true", help="быстрый режим (тесты/дым)")
    parser.add_argument(
        "--rust-bin",
        default="target/release/orch_bench",
        help="путь к orch_bench (иначе cargo run --release --offline)",
    )
    return parser


def main(argv=None) -> int:
    """Точка входа CLI: вернуть код выхода (1 — строгий режим и есть FAIL)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = _build_parser()
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        report = run_audit(
            args.toml,
            compile_image=bool(args.compile),
            run_rust=bool(args.run_rust),
            refs_dir=args.refs,
            no_refs=bool(args.no_refs),
            out_dir=args.out_dir,
            fs=float(args.fs),
            n_plate_modes=int(args.n_plate_modes),
            order=int(args.order),
            quad=int(args.quad),
            quick=bool(args.quick),
            rust_bin=args.rust_bin,
            write_reports=True,
            image_out=args.image_out,
        )
    except Exception as exc:
        print(f"ОШИБКА аудита: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    verdict = report.get("verdict") or {}
    counts = verdict.get("counts") or {}
    print(
        f"VERDICT: {verdict.get('status', '?')}  pass={counts.get('pass', 0)} "
        f"warn={counts.get('warn', 0)} fail={counts.get('fail', 0)} "
        f"skipped={counts.get('skipped', 0)}  ({elapsed:.1f} с)"
    )
    refs_info = report.get("refs") or {}
    registry = refs_info.get("registry") or {}
    print(
        f"refs: {refs_info.get('status', '?')}  реестр={registry.get('status', '?')}  "
        f"каталог={refs_info.get('refs_dir')}  пар="
        f"{(refs_info.get('summary') or {}).get('n_pairs')}"
    )
    if verdict.get("fail_ids"):
        print("FAIL: " + ", ".join(verdict["fail_ids"]))
    artifacts = report.get("artifacts") or {}
    if artifacts.get("report_md"):
        print(f"отчёт: {artifacts['report_md']}")
    if artifacts.get("report_json"):
        print(f"json:  {artifacts['report_json']}")
    if args.strict and counts.get("fail", 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


