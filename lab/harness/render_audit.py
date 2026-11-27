"""render_audit.py — аудит внешнего рендера плагина/DAW (``orch-render-audit/1``).

Зачем это отдельным модулем: :mod:`harness.audit` меряет **эталонную Python-
модель** (а с ``--run-rust`` — Rust-ядро через ``orch_bench``). А музыкант
слышит и сдаёт **рендер плагина в DAW**: тот же звук, но после хоста, громкости
канала, возможных эффектов и экспорта. До этого модуля у обвязки не было
способа заверять такой файл: композитор мерил его руками (``analyze.py``,
посторонние скрипты), а харнесс о нём не знал.

Модуль принимает готовый WAV (рендер из MorningDAW/Reaper/Ableton, экспорт
плагина) и возвращает тот же по форме отчёт-вердикт, что и аудит инструмента:

    python -m harness.render_audit renders/les_orch_headless.wav --family cello

Что меряется на самом файле:
    * формат и целостность (fs, каналы, длительность, DC, клиппинг, тишина);
    * пик и RMS в dBFS — уровень полки, из-за которой инструмент «тише всех»;
    * доли энергии по 5 полосам 60 Гц…20 кГц и спектральный центроид;
    * атака первой ноты (10→90 % огибающей), число онсетов — играет ли файл
      столько нот, сколько в него положили;
    * сравнение LTAS с референсными записями из ``lab/refs/<семейство>``
      (если они есть): та же шкала LSD, что и в ``ref_compare``.

Статусы и источники проверок — как в контракте: ``PASS``/``WARN``/``FAIL``/
``SKIPPED`` и ``source="wav"``. Пороги полос берутся из
:mod:`harness.targets` по семейству инструмента, но для полос рендер может быть
миксом/обработанным сигналом, поэтому выход за коридор здесь — ``WARN``, а не
``FAIL``: харнесс не судит аранжировку, он показывает числа.

Отчёты пишутся так же, как у аудита: ``<stem>_render_report.json`` и
``<stem>_render_report.md`` в ``--out-dir`` (по умолчанию ``renders/harness``).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import RENDER_SCHEMA, ROOT, ref_compare, refs, targets, wav_io

__all__ = ["RENDER_SCHEMA", "audit_render", "report_markdown", "verdict_of", "main"]

#: Полосы отчёта, Гц — те же, что в аудите инструмента.
BANDS_HZ: tuple[tuple[float, float], ...] = (
    (60.0, 250.0),
    (250.0, 800.0),
    (800.0, 2000.0),
    (2000.0, 5000.0),
    (5000.0, 20000.0),
)

#: Ключи проверок полос (без верхней 5–20 кГц: у неё нет цели).
BAND_CHECK_KEYS: tuple[str, ...] = ("60_250", "250_800", "800_2000", "2000_5000")

#: Порог клиппинга: доля отсчётов на пределе, выше которой файл считается битым.
CLIP_FAIL_FRACTION = 0.001
CLIP_WARN_FRACTION = 0.0001
#: Порог «тишины» и предупреждения.
SILENCE_FAIL_DBFS = -80.0
SILENCE_WARN_DBFS = -60.0
#: Допустимая постоянная составляющая.
DC_WARN = 0.01
DC_FAIL = 0.05
#: Пик ближе этого к 0 dBFS — риск клиппинга на выходе хоста (WARN).
PEAK_WARN_DBFS = -0.1


def _finite(value) -> float | None:
    """Конечное число или ``None`` (JSON без NaN/Inf)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fmt(value, digits: int = 3) -> str:
    """Отформатировать число для Markdown; ``None`` — прочерк."""
    number = _finite(value)
    if number is None:
        return "n/a"
    return f"{number:.{digits}g}"


def _check(check_id: str, section: str, metric: str, value, target: str,
           status: str, message: str, source: str = "wav") -> dict:
    """Проверка в формате контракта (те же поля и статусы, что у аудита)."""
    if status not in ("PASS", "WARN", "FAIL", "SKIPPED"):
        raise ValueError(f"недопустимый статус проверки {status!r}")
    if source not in ("wav", "python", "refs"):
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


def verdict_of(checks: list[dict]) -> dict:
    """Свод вердикта: PASS, пока нет FAIL/WARN; SKIPPED считается отдельно."""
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


def _mono(samples) -> np.ndarray:
    """Моно float64 из ``(n,)``/``(n, channels)``; нечисловое → 0."""
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 2:
        array = np.mean(array, axis=1) if array.shape[1] else np.zeros(0)
    elif array.ndim > 2:
        array = np.ravel(array)
    flat = np.ravel(array).astype(np.float64, copy=True)
    return np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)


def _band_energy_pct(mono: np.ndarray, fs: float) -> list[float | None]:
    """Доли энергии по полосам 60…20000 Гц, % (как в аудите корпуса)."""
    if mono.size < 64:
        return [None] * len(BANDS_HZ)
    window = np.hanning(mono.size)
    power = np.abs(np.fft.rfft(mono * window)) ** 2
    freqs = np.fft.rfftfreq(mono.size, 1.0 / float(fs))
    total_mask = (freqs >= 60.0) & (freqs <= 20000.0)
    total = float(power[total_mask].sum())
    shares: list[float | None] = []
    for low, high in BANDS_HZ:
        mask = (freqs >= low) & (freqs < high)
        shares.append(_finite(100.0 * float(power[mask].sum()) / total) if total > 0.0 else None)
    return shares


def _spectral_centroid(mono: np.ndarray, fs: float) -> float | None:
    """Спектральный центроид, Гц."""
    if mono.size < 64:
        return None
    power = np.abs(np.fft.rfft(mono * np.hanning(mono.size))) ** 2
    freqs = np.fft.rfftfreq(mono.size, 1.0 / float(fs))
    total = float(power.sum())
    if total <= 0.0:
        return None
    return _finite(float((power * freqs).sum() / total))


def _clip_fraction(samples) -> float | None:
    """Доля отсчётов на пределе диапазона (|x| >= 0.999)."""
    array = np.asarray(samples, dtype=np.float64)
    if array.size == 0:
        return None
    return _finite(float(np.mean(np.abs(array) >= 0.999)))


def _onsets(mono: np.ndarray, fs: float, hop_ms: float = 10.0) -> list[float]:
    """Простые онсеты по огибающей: рост уровня на ≥ 6 дБ за кадр.

    Не претендует на качество onset-детектора librosa: задача — убедиться,
    что в файле играются ноты (и сколько их примерно). Рост меньше 6 дБ
    считается дрожанием огибающей, а не новой нотой; минимальный зазор между
    онсетами — 80 мс (быстрее ноты в этом регистре всё равно не сыграть).
    """
    if mono.size == 0 or fs <= 0:
        return []
    hop = max(int(round(hop_ms / 1000.0 * fs)), 1)
    n_frames = mono.size // hop
    if n_frames < 4:
        return []
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    energy = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(energy.max())
    if peak <= 1e-12:
        return []
    level_db = 20.0 * np.log10(energy + 1e-12)
    onsets: list[float] = []
    if energy[0] > 0.05 * peak:  # файл начинается сразу со звука: атака в кадре 0
        onsets.append(0.0)
    for index in range(1, n_frames):
        rise_db = float(level_db[index] - level_db[index - 1])
        if rise_db < 6.0:
            continue
        if energy[index] < 0.05 * peak:
            continue
        onset_s = index * hop / float(fs)
        if onsets and onset_s - onsets[-1] < 0.08:
            continue
        onsets.append(round(float(onset_s), 3))
    return onsets


def _first_note_attack_ms(mono: np.ndarray, fs: float) -> float | None:
    """Атака ПЕРВОЙ ноты файла: 10→90 % огибающей в окне 5 мс."""
    if mono.size == 0 or fs <= 0:
        return None
    hop = max(int(round(0.005 * fs)), 1)
    n_frames = mono.size // hop
    if n_frames < 8:
        return None
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    envelope = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(envelope.max())
    if peak <= 1e-12:
        return None
    first_ten = int(np.argmax(envelope >= 0.1 * peak))
    first_ninety = int(np.argmax(envelope >= 0.9 * peak))
    if first_ninety < first_ten:
        first_ninety = first_ten
    return _finite((first_ninety - first_ten) * hop / float(fs) * 1000.0)


def _corridor_status(value, low: float, high: float) -> str:
    """Статус коридора для рендера: внутри PASS, снаружи WARN (не FAIL)."""
    number = _finite(value)
    if number is None:
        return "WARN"
    return "PASS" if low <= number <= high else "WARN"


def _build_checks(measurements: dict, profile, refs_result: dict | None) -> list[dict]:
    """Собрать проверки рендера по измерениям и профилю семейства."""
    checks: list[dict] = []
    peak = _finite(measurements.get("peak_dbfs"))
    if peak is not None:
        status = "FAIL" if peak > 0.0 else "WARN" if peak > PEAK_WARN_DBFS else "PASS"
        checks.append(
            _check(
                "render.peak_dbfs",
                "render",
                "peak_dbfs",
                peak,
                "-1.0 dBFS … 0 dBFS",
                status,
                f"пик рендера = {_fmt(peak, 1)} dBFS; клиппинг или близость к 0 dBFS — "
                "вина экспорта/микса, а не физики инструмента",
            )
        )
    rms = _finite(measurements.get("rms_dbfs"))
    if rms is not None:
        status = "FAIL" if rms < SILENCE_FAIL_DBFS else "WARN" if rms < SILENCE_WARN_DBFS else "PASS"
        checks.append(
            _check(
                "render.silence",
                "render",
                "rms_dbfs",
                rms,
                f"> {SILENCE_WARN_DBFS:.0f} dBFS",
                status,
                f"RMS рендера = {_fmt(rms, 1)} dBFS; ниже {SILENCE_WARN_DBFS:.0f} dBFS — "
                "подозрение на тишину/незагруженный плагин",
            )
        )
    clip = _finite(measurements.get("clip_fraction"))
    if clip is not None:
        status = "FAIL" if clip > CLIP_FAIL_FRACTION else "WARN" if clip > CLIP_WARN_FRACTION else "PASS"
        checks.append(
            _check(
                "render.clip_fraction",
                "render",
                "clip_fraction",
                clip,
                f"<= {CLIP_FAIL_FRACTION}",
                status,
                f"доля отсчётов на пределе = {100.0 * clip:.3f} %; > 0.1 % — жёсткий клиппинг",
            )
        )
    dc = _finite(measurements.get("dc_offset"))
    if dc is not None:
        status = "FAIL" if abs(dc) > DC_FAIL else "WARN" if abs(dc) > DC_WARN else "PASS"
        checks.append(
            _check(
                "render.dc_offset",
                "render",
                "dc_offset",
                dc,
                f"|DC| <= {DC_WARN}",
                status,
                f"постоянная составляющая = {dc:+.4f}; DC в экспорте съедает запас",
            )
        )
    shares = measurements.get("band_energy_pct") or []
    for index, key in enumerate(BAND_CHECK_KEYS):
        if index >= len(shares):
            continue
        bounds = profile.band_share.get(key)
        if bounds is None:
            continue
        low, high = bounds
        value = _finite(shares[index])
        checks.append(
            _check(
                f"render.band_{key}",
                "render",
                "band_share_pct",
                value,
                f"{low:g}..{high:g} %",
                _corridor_status(value, low, high),
                f"доля энергии {key.replace('_', '..')} Гц = {_fmt(value, 1)} %; коридор профиля "
                f"{profile.family} {low:g}..{high:g} % (в рендере может быть микс — WARN, не FAIL)",
            )
        )
    attack = _finite(measurements.get("first_attack_ms"))
    if attack is not None:
        target_ms = _finite(profile.attack_target_ms)
        warn_ms = _finite(profile.attack_warn_ms)
        status = "PASS"
        if warn_ms is not None and attack > warn_ms:
            status = "FAIL"
        elif target_ms is not None and attack > target_ms:
            status = "WARN"
        checks.append(
            _check(
                "render.attack_ms",
                "render",
                "attack_ms",
                attack,
                f"<= {_fmt(target_ms, 0)} мс (WARN до {_fmt(warn_ms, 0)} мс)",
                status,
                f"атака первой ноты = {_fmt(attack, 0)} мс; в рендере атака складывается из "
                "плагина и хоста (fade-in канала может её удлинить)",
            )
        )
    if isinstance(refs_result, dict):
        summary = refs_result.get("summary") or {}
        lsd = _finite(summary.get("mean_lsd_db"))
        if refs_result.get("status") == "OK" and lsd is not None:
            checks.append(
                _check(
                    "render.refs.ltas",
                    "render",
                    "mean_lsd_db",
                    lsd,
                    "<= 6.0 dB (WARN), <= 3.0 dB PASS",
                    "PASS" if lsd <= 3.0 else "WARN" if lsd <= 6.0 else "FAIL",
                    f"LTAS рендера против {int(summary.get('n_pairs') or 0)} реф. записей: "
                    f"средний LSD = {_fmt(lsd, 2)} дБ; сравнивается спектральная огибающая "
                    "(рендер — фраза, реф — нота: это тембр, не построение)",
                    source="refs",
                )
            )
        else:
            checks.append(
                _check(
                    "render.refs.ltas",
                    "render",
                    "mean_lsd_db",
                    None,
                    "рефы заданы и сравнимы",
                    "SKIPPED",
                    f"сравнение с рефами не выполнено: {refs_result.get('status')} "
                    f"({refs_result.get('reason') or 'нет пар'})",
                    source="refs",
                )
            )
    return checks


def audit_render(
    wav_path,
    *,
    family: str | None = None,
    refs_dir=None,
    no_refs: bool = False,
    out_dir=None,
    write_reports: bool = True,
    label: str | None = None,
) -> dict:
    """Аудит внешнего WAV-рендера. Исключений не бросает: битый файл → статус.

    Args:
        wav_path: путь к WAV (рендер плагина/DAW).
        family: семейство инструмента (``cello``/``contrabass``) — задаёт
            коридоры целей и каталог рефов по умолчанию; ``None`` → общий
            смычковый профиль.
        refs_dir: явный каталог рефов; ``None`` — автопоиск (см.
            :func:`harness.refs.resolve_dir`).
        no_refs: не сравнивать с рефами (герметичный прогон/CI).
        out_dir: куда писать отчёты (по умолчанию ``renders/harness``).
        write_reports: ``False`` — только вернуть отчёт, ничего не писать.
        label: имя для файлов отчёта (по умолчанию stem WAV).

    Returns:
        Отчёт ``orch-render-audit/1``: ``measurements``, ``checks``,
        ``verdict``, ``refs`` (реестр + сравнение), ``artifacts``.
    """
    path = Path(wav_path)
    started = _dt.datetime.now(_dt.timezone.utc)
    profile = targets.targets_for(family) if family else targets.targets_for(None)
    report: dict = {
        "schema": RENDER_SCHEMA,
        "generated_at": started.isoformat(timespec="seconds"),
        "argv": list(sys.argv),
        "file": {"path": str(path), "exists": path.is_file(), "label": label or path.stem},
        "family": {"arg": family, "profile": profile.family},
        "measurements": {},
        "refs": None,
        "checks": [],
        "verdict": {"status": "FAIL", "counts": {"pass": 0, "warn": 0, "fail": 0, "skipped": 0},
                    "fail_ids": [], "warn_ids": [], "skipped_ids": []},
        "artifacts": {"report_json": None, "report_md": None, "out_dir": None},
    }
    if not path.is_file():
        report["error"] = f"файл не найден: {path}"
        return report
    try:
        samples, fs = wav_io.read_wav(path)
    except Exception as exc:
        report["error"] = f"не читается как WAV: {type(exc).__name__}: {exc}"
        return report
    array = np.asarray(samples, dtype=np.float64)
    mono = _mono(array)
    fs = float(fs)
    n_samples = int(array.shape[0])
    duration = n_samples / fs if fs > 0 else 0.0
    channels = 1 if array.ndim == 1 else int(array.shape[1])
    onset_list = _onsets(mono, fs)
    measurements = {
        "fs": _finite(fs),
        "channels": channels,
        "duration_s": _finite(duration),
        "peak_dbfs": _finite(wav_io.dbfs_peak(mono)) if mono.size else None,
        "rms_dbfs": _finite(wav_io.dbfs_rms(mono)) if mono.size else None,
        "clip_fraction": _clip_fraction(array),
        "dc_offset": _finite(float(np.mean(mono))) if mono.size else None,
        "band_energy_pct": _band_energy_pct(mono, fs),
        "spectral_centroid_hz": _spectral_centroid(mono, fs),
        "first_attack_ms": _first_note_attack_ms(mono, fs),
        "n_onsets": len(onset_list),
        "first_onsets_s": onset_list[:12],
    }
    report["measurements"] = measurements

    resolved = refs.resolve_dir(None if no_refs else refs_dir, profile.family)
    if no_refs:
        resolved = dict(resolved)
        resolved.update({"dir": None, "path": None, "source": "disabled"})
    directory = resolved.get("path")
    registry = refs.validate(directory, profile.family) if directory is not None else refs.validate(None, profile.family)
    refs_result = None
    if directory is not None and ref_compare is not None:
        refs_result = ref_compare.compare(mono, fs, directory)
        refs_result["source"] = resolved.get("source")
        refs_result["registry"] = registry
    report["refs"] = refs_result or {
        "status": "SKIPPED_NO_REFS",
        "refs_dir": resolved.get("dir"),
        "source": resolved.get("source"),
        "registry": registry,
    }
    checks = _build_checks(measurements, profile, report["refs"])
    report["checks"] = checks
    report["verdict"] = verdict_of(checks)
    report["timing_s"] = _finite((_dt.datetime.now(_dt.timezone.utc) - started).total_seconds())
    report = json.loads(json.dumps(report, ensure_ascii=False, allow_nan=False))
    if write_reports:
        report_dir = Path(out_dir) if out_dir is not None else ROOT / "renders" / "harness"
        report_dir = report_dir.resolve()
        report_dir.mkdir(parents=True, exist_ok=True)
        stem = label or path.stem
        json_path = report_dir / f"{stem}_render_report.json"
        md_path = report_dir / f"{stem}_render_report.md"
        report["artifacts"] = {
            "report_json": str(json_path),
            "report_md": str(md_path),
            "out_dir": str(report_dir),
        }
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(report_markdown(report), encoding="utf-8")
    return report


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Markdown-таблица без внешних зависимостей."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def report_markdown(report: dict) -> str:
    """Markdown-версия отчёта рендера."""
    label = (report.get("file") or {}).get("label") or "render"
    lines: list[str] = [f"# RENDER AUDIT — {label}", ""]
    verdict = report.get("verdict") or {}
    counts = verdict.get("counts") or {}
    lines.append(
        f"**VERDICT: {verdict.get('status', '?')}** — pass={counts.get('pass', 0)}, "
        f"warn={counts.get('warn', 0)}, fail={counts.get('fail', 0)}, "
        f"skipped={counts.get('skipped', 0)}"
    )
    lines.append("")
    if verdict.get("fail_ids"):
        lines.append("FAIL: " + ", ".join(f"`{item}`" for item in verdict["fail_ids"]))
        lines.append("")
    measurements = report.get("measurements") or {}
    if measurements:
        lines.append("## Измерения файла")
        lines.append("")
        simple = [
            ("файл", f"`{(report.get('file') or {}).get('path')}`"),
            ("fs, Гц", _fmt(measurements.get("fs"), 6)),
            ("каналы", str(measurements.get("channels"))),
            ("длительность, с", _fmt(measurements.get("duration_s"), 4)),
            ("пик, dBFS", _fmt(measurements.get("peak_dbfs"), 2)),
            ("RMS, dBFS", _fmt(measurements.get("rms_dbfs"), 2)),
            ("клиппинг, %", _fmt(100.0 * (measurements.get("clip_fraction") or 0.0), 4)),
            ("DC", _fmt(measurements.get("dc_offset"), 5)),
            ("центроид, Гц", _fmt(measurements.get("spectral_centroid_hz"), 1)),
            ("атака первой ноты, мс", _fmt(measurements.get("first_attack_ms"), 0)),
            ("онсетов", str(measurements.get("n_onsets"))),
        ]
        lines.extend(_md_table(["свойство", "значение"], [[key, value] for key, value in simple]))
        lines.append("")
        shares = measurements.get("band_energy_pct") or []
        if shares:
            rows = [
                [f"{low:g}..{high:g}", _fmt(shares[index], 1)]
                for index, (low, high) in enumerate(BANDS_HZ[: len(shares)])
            ]
            lines.extend(_md_table(["полоса, Гц", "доля энергии, %"], rows))
            lines.append("")
    refs_info = report.get("refs") or {}
    registry = refs_info.get("registry") or {}
    lines.append("## Референсы")
    lines.append("")
    lines.append(
        f"status: **{refs_info.get('status', '?')}**; каталог: `{refs_info.get('refs_dir')}`; "
        f"реестр: **{registry.get('status', '?')}**; пар: "
        f"{(refs_info.get('summary') or {}).get('n_pairs')}"
    )
    lines.append("")
    checks = report.get("checks") or []
    if checks:
        lines.append("## Проверки")
        lines.append("")
        lines.extend(
            _md_table(
                ["id", "значение", "цель", "статус", "комментарий"],
                [
                    [
                        f"`{item.get('id')}`",
                        _fmt(item.get("value"), 3),
                        str(item.get("target")),
                        str(item.get("status")),
                        str(item.get("message")),
                    ]
                    for item in checks
                ],
            )
        )
        lines.append("")
    artifacts = report.get("artifacts") or {}
    if artifacts.get("report_json"):
        lines.append(f"json: `{artifacts['report_json']}`")
        lines.append("")
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    """CLI-парсер аудита рендера."""
    parser = argparse.ArgumentParser(
        description="Аудит внешнего рендера les.orchestra (плагин/DAW): уровень, полосы, атака, рефы",
    )
    parser.add_argument("wav", help="WAV-рендер (44.1/48/96 кГц, моно/стерео)")
    parser.add_argument("--family", default=None, help="cello | contrabass (по умолчанию общий смычковый)")
    parser.add_argument("--refs", default=None, help="каталог рефов (по умолчанию lab/refs/<семейство>)")
    parser.add_argument("--no-refs", action="store_true", help="не сравнивать с рефами (герметичный прогон)")
    parser.add_argument("--out-dir", default=None, help="куда писать отчёты (по умолчанию renders/harness)")
    parser.add_argument("--label", default=None, help="имя файлов отчёта (по умолчанию stem WAV)")
    parser.add_argument("--strict", action="store_true", help="exit 1 при любом FAIL")
    parser.add_argument("--json", action="store_true", help="напечатать JSON отчёта целиком")
    return parser


def main(argv=None) -> int:
    """Точка входа CLI: код 0 — отчёт собран, 1 — строгий режим и есть FAIL, 2 — ошибка файла."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = _build_parser()
    args = parser.parse_args(argv)
    report = audit_render(
        args.wav,
        family=args.family,
        refs_dir=args.refs,
        no_refs=bool(args.no_refs),
        out_dir=args.out_dir,
        write_reports=True,
        label=args.label,
    )
    if report.get("error"):
        print(f"ОШИБКА: {report['error']}", file=sys.stderr)
        return 2
    verdict = report.get("verdict") or {}
    counts = verdict.get("counts") or {}
    print(
        f"RENDER VERDICT: {verdict.get('status', '?')}  pass={counts.get('pass', 0)} "
        f"warn={counts.get('warn', 0)} fail={counts.get('fail', 0)} "
        f"skipped={counts.get('skipped', 0)}"
    )
    if verdict.get("fail_ids"):
        print("FAIL: " + ", ".join(verdict["fail_ids"]))
    artifacts = report.get("artifacts") or {}
    if artifacts.get("report_md"):
        print(f"отчёт: {artifacts['report_md']}")
    if artifact_json := artifacts.get("report_json"):
        print(f"json:  {artifact_json}")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if args.strict and counts.get("fail", 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
