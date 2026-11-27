"""Целевые коридоры метрик для аудита смычковых инструментов.

Числа — физически осмысленные границы из литературы по смычковым
инструментам (модальные частоты корпуса A0/B1-/B1+, «холм подставки»,
распределение энергии по полосам, артикуляция и потери), а не подгонка под
текущий синтез: смысл коридоров — ловить дефекты модели, а не зеленеть на
них. Поэтому виолончельные 87.6 % энергии в 800–2000 Гц и Q сильной моды
подставки 80–105 обязаны выходить за границы.

Профили:
    * ``cello`` — виолончель 4/4 (оркестровая);
    * ``contrabass`` — контрабас 3/4 (оркестровый);
    * ``bowed_string`` — общий смычковый профиль, default для неизвестных id.

Пример:
    >>> from harness.targets import targets_for, band_keys, band_bounds
    >>> t = targets_for("Виолончель 4/4 (оркестровая)")
    >>> t.family
    'cello'
    >>> band_keys()
    ('60_250', '250_800', '800_2000', '2000_5000')
    >>> band_bounds("60_250")
    (60.0, 250.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "InstrumentTargets",
    "RealismTargets",
    "TARGETS",
    "REALISM_TARGETS",
    "targets_for",
    "realism_targets_for",
    "band_keys",
    "band_bounds",
]

#: Ключи полос энергии — фиксированный порядок снизу вверх по частоте.
BAND_KEYS: tuple[str, ...] = ("60_250", "250_800", "800_2000", "2000_5000")


@dataclass(frozen=True)
class InstrumentTargets:
    """Допустимые значения метрик аудита для одного семейства инструментов.

    Поля повторяют интерфейсный контракт ``orch-harness/1``:

    * ``a0_hz``, ``b1_minus_hz``, ``b1_plus_hz`` — коридоры резонансов корпуса
      (воздушная мода A0 и моды дек B1-/B1+), Гц;
    * ``bridge_hill_hz`` — коридор «холма подставки», Гц;
    * ``max_body_mode_q`` — предел Q моды корпуса; ``max_strong_bridge_mode_q``
      и ``strong_bridge_amp`` — предел Q и минимальная амплитуда «сильной»
      моды подставки (дефект: излучение через коронку подставки);
    * ``band_share`` — доли энергии по полосам, %; значение — ``(min, max)``;
    * ``max_pitch_error_cents_12`` / ``_19`` — допуск строя на 12/19 полутонов
      выше открытой струны, центы;
    * ``attack_target_ms`` / ``attack_warn_ms`` — целевая и предупредительная
      длительность атаки (10→90 % огибающей), мс;
    * ``slips_per_period`` — допустимое число проскальзываний смычка за период;
    * ``stick_fraction_tol`` — допуск доли «сцепления»;
    * ``max_loss_ratio`` — предел отношения фактических потерь петли к
      аналитической цели;
    * ``short_to_steady_db_max`` — верхняя граница RMS коротких (16-х) нот
      относительно стационарных, дБ;
    * ``loudness_spread_db_max`` — допустимый разброс громкости по нотам, дБ;
    * ``chord_headroom_dbfs`` — запас аккорда fortissimo, dBFS;
    * ``release_residual_dbfs`` — допустимый остаток после снятия смычка на
      отметках 1/3/5 с, dBFS.
    """

    family: str
    a0_hz: tuple[float, float]
    b1_minus_hz: tuple[float, float]
    b1_plus_hz: tuple[float, float]
    bridge_hill_hz: tuple[float, float]
    max_body_mode_q: float
    max_strong_bridge_mode_q: float
    strong_bridge_amp: float
    band_share: dict[str, tuple[float, float]]
    max_pitch_error_cents_12: float
    max_pitch_error_cents_19: float
    attack_target_ms: float
    attack_warn_ms: float
    slips_per_period: tuple[float, float]
    stick_fraction_tol: float
    max_loss_ratio: float
    short_to_steady_db_max: float
    loudness_spread_db_max: float
    chord_headroom_dbfs: float
    release_residual_dbfs: dict[float, float]


def _common() -> dict:
    """Коридоры, не зависящие от размера инструмента (общие для всех семейств)."""
    return {
        "max_body_mode_q": 65.0,
        "max_strong_bridge_mode_q": 35.0,
        "strong_bridge_amp": 3.0,
        "max_pitch_error_cents_12": 8.0,
        "max_pitch_error_cents_19": 15.0,
        "attack_target_ms": 60.0,
        "attack_warn_ms": 180.0,
        "slips_per_period": (0.90, 1.10),
        "stick_fraction_tol": 0.035,
        "max_loss_ratio": 1.35,
        "short_to_steady_db_max": -6.0,
        "loudness_spread_db_max": 6.0,
        "chord_headroom_dbfs": -3.0,
        "release_residual_dbfs": {1.0: -60.0, 3.0: -80.0, 5.0: -90.0},
    }


TARGETS: dict[str, InstrumentTargets] = {
    "cello": InstrumentTargets(
        family="cello",
        a0_hz=(100.0, 125.0),
        b1_minus_hz=(150.0, 215.0),
        b1_plus_hz=(260.0, 340.0),
        bridge_hill_hz=(2000.0, 3500.0),
        band_share={
            "60_250": (18.0, 100.0),
            "250_800": (20.0, 100.0),
            "800_2000": (0.0, 45.0),
            "2000_5000": (5.0, 30.0),
        },
        **_common(),
    ),
    "contrabass": InstrumentTargets(
        family="contrabass",
        a0_hz=(50.0, 85.0),
        b1_minus_hz=(70.0, 125.0),
        b1_plus_hz=(110.0, 220.0),
        bridge_hill_hz=(1800.0, 3200.0),
        band_share={
            "60_250": (22.0, 100.0),
            "250_800": (18.0, 100.0),
            "800_2000": (0.0, 40.0),
            "2000_5000": (3.0, 25.0),
        },
        **_common(),
    ),
    "bowed_string": InstrumentTargets(
        family="bowed_string",
        a0_hz=(50.0, 130.0),
        b1_minus_hz=(70.0, 250.0),
        b1_plus_hz=(110.0, 400.0),
        bridge_hill_hz=(1700.0, 3500.0),
        band_share={
            "60_250": (15.0, 100.0),
            "250_800": (15.0, 100.0),
            "800_2000": (0.0, 50.0),
            "2000_5000": (3.0, 35.0),
        },
        **_common(),
    ),
}

#: Подстроки-алиасы; контрабас проверяется первым (в «contrabass» нет «cello»,
#: но так надёжнее для имён вроде «double bass / контрабас»).
_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "contrabass",
        ("contrabass", "contra-bass", "contra bass", "double bass",
         "double-bass", "doublebass", "контрабас"),
    ),
    (
        "cello",
        ("cello", "violonc", "виолончел"),
    ),
)


def targets_for(family_or_id: str | Path) -> InstrumentTargets:
    """Профиль по семейству, id, имени инструмента или пути к паспорту.

    Регистр не важен, сравнение — по подстрокам: ``cello`` / ``виолончел`` /
    ``violonc`` дают виолончель (в т.ч. для id ``cello.orchestral.4-4`` и
    имени «Виолончель 4/4 (оркестровая)»), ``contrabass`` / ``контрабас`` /
    ``double bass`` — контрабас. Неизвестное значение возвращает общий профиль
    ``bowed_string``; он же возвращается для ``None``.

    >>> targets_for("cello.orchestral.4-4").family
    'cello'
    >>> targets_for("Контрабас 3/4 (оркестровый)").family
    'contrabass'
    >>> targets_for("unknown").family
    'bowed_string'
    """
    if family_or_id is None:
        return TARGETS["bowed_string"]
    text = str(family_or_id).strip().casefold()
    for key, aliases in _ALIASES:
        if any(alias in text for alias in aliases):
            return TARGETS[key]
    normalized = text.replace("-", "_").replace(" ", "_")
    if normalized in TARGETS:
        return TARGETS[normalized]
    return TARGETS["bowed_string"]


def band_keys() -> tuple[str, ...]:
    """Ключи полос энергии в фиксированном порядке снизу вверх."""
    return BAND_KEYS


def band_bounds(key: str) -> tuple[float, float]:
    """Границы полосы по ключу: ``"60_250"`` → ``(60.0, 250.0)``.

    Raises:
        KeyError: если ключ не из :data:`BAND_KEYS`.
    """
    text = str(key).strip()
    if text not in BAND_KEYS:
        allowed = ", ".join(BAND_KEYS)
        raise KeyError(f"неизвестная полоса {key!r}; допустимые: {allowed}")
    low, high = text.split("_")
    return float(low), float(high)


@dataclass(frozen=True)
class RealismTargets:
    """Коридоры многоосевой валидации реалистичности (схема ``orch-realism/1``).

    Охватывают 5 ортогональных осей:
      1. Тимбр и психоакустика (Bark-LSD, MR-STFT, баланс ветвей излучения, CPP, squillo).
      2. Микро-текстура возбуждения (ВЧ-шум канифоли/дыхания, щелчки Каргыраа).
      3. Артикуляция и фразировка (длительность атаки, динамический контраст).
      4. Живость и микродинамика (модуляция 0.5–12 Гц, вариативность центроида, джиттер высоты).
      5. Пространственность и 3D-излучение (IACC, Side/Mid, активные стерео-полосы, ранние отражения).
    """

    family: str
    # Axis 1: Timbre & Psychoacoustics
    bark_lsd_pass_db: float
    bark_lsd_warn_db: float
    mr_stft_pass_db: float
    mr_stft_warn_db: float
    radiation_hi_lo_ratio: tuple[float, float] | None
    cpp_min_db: float
    squillo_ratio_db: tuple[float, float] | None
    # Axis 2: Excitation & Surface Micro-Texture
    hf_noise_to_harmonic_db: tuple[float, float]
    hf_air_delta_max_db: float
    kargyraa_click_crest_max_db: float | None
    # Axis 3: Temporal & Phrase Articulation
    attack_target_ms: float
    attack_warn_ms: float
    phrase_env_mod_db_min: float
    # Axis 4: Organic Liveliness & Microdynamics
    sustain_mod_index_range: tuple[float, float]
    centroid_cv_min: float
    pitch_jitter_cents_range: tuple[float, float]
    # Axis 5: 3D Spatial & Body Radiation
    iacc_range: tuple[float, float]
    side_to_mid_db_range: tuple[float, float]
    active_stereo_bands_min: int
    early_reflection_ratio_min: float


def _realism_common() -> dict:
    """Базовые пороги реалистичности для всех семейств."""
    return {
        "bark_lsd_pass_db": 3.5,
        "bark_lsd_warn_db": 7.0,
        "mr_stft_pass_db": 4.0,
        "mr_stft_warn_db": 8.0,
        "cpp_min_db": 8.0,
        "hf_air_delta_max_db": 12.0,
        "attack_target_ms": 60.0,
        "attack_warn_ms": 150.0,
        "phrase_env_mod_db_min": 4.5,
        "sustain_mod_index_range": (0.008, 0.35),
        "centroid_cv_min": 0.012,
        "pitch_jitter_cents_range": (0.3, 45.0),
        "iacc_range": (0.25, 0.92),
        "side_to_mid_db_range": (-24.0, -3.0),
        "active_stereo_bands_min": 2,
        "early_reflection_ratio_min": 0.015,
    }


REALISM_TARGETS: dict[str, RealismTargets] = {
    "cello": RealismTargets(
        family="cello",
        radiation_hi_lo_ratio=(0.45, 2.2),
        squillo_ratio_db=None,
        hf_noise_to_harmonic_db=(-28.0, -4.0),
        kargyraa_click_crest_max_db=None,
        **_realism_common(),
    ),
    "contrabass": RealismTargets(
        family="contrabass",
        radiation_hi_lo_ratio=(0.45, 2.2),
        squillo_ratio_db=None,
        hf_noise_to_harmonic_db=(-28.0, -4.0),
        kargyraa_click_crest_max_db=None,
        **_realism_common(),
    ),
    "bowed_string": RealismTargets(
        family="bowed_string",
        radiation_hi_lo_ratio=(0.45, 2.2),
        squillo_ratio_db=None,
        hf_noise_to_harmonic_db=(-28.0, -4.0),
        kargyraa_click_crest_max_db=None,
        **_realism_common(),
    ),
    "voice": RealismTargets(
        family="voice",
        radiation_hi_lo_ratio=None,
        squillo_ratio_db=(-18.0, 6.0),
        hf_noise_to_harmonic_db=(-30.0, -3.0),
        kargyraa_click_crest_max_db=18.0,
        **_realism_common(),
    ),
}

_VOICE_ALIASES: tuple[str, ...] = (
    "voice",
    "human_voice",
    "human-voice",
    "vocal",
    "kargyraa",
    "basso",
    "bass_voice",
    "голос",
)


def realism_targets_for(family_or_id: str | Path | None) -> RealismTargets:
    """Профиль реалистичности (с поддержкой голоса и всех смычковых)."""
    if family_or_id is None:
        return REALISM_TARGETS["bowed_string"]
    text = str(family_or_id).strip().casefold()
    if any(alias in text for alias in _VOICE_ALIASES):
        return REALISM_TARGETS["voice"]
    base = targets_for(family_or_id)
    return REALISM_TARGETS.get(base.family, REALISM_TARGETS["bowed_string"])
