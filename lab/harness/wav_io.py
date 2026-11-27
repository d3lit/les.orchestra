"""RIFF WAVE: чтение и запись без внешних зависимостей.

Модуль держится только на ``struct``, ``math`` и numpy — этого достаточно для
всего пайплайна: звук пишется и читается в PCM 16/24/32 бит и IEEE float
32/64, моно и многоканал. Внешние библиотеки (soundfile/librosa/wavefile и
т.п.) не нужны и запрещены контрактом.

Формат обмена:
    * :func:`read_wav` возвращает ``(samples, sample_rate)``; ``samples`` —
      float64, ``(n,)`` для моно и ``(n, channels)`` для многоканала; PCM
      масштабируется в ``[-1, 1]``, IEEE float читается «как есть» (без
      масштабирования и без клиппинга);
    * :func:`write_wav` принимает ``(n,)`` или ``(n, channels)`` и пишет
      канонический 44-байтный RIFF-заголовок: 12 (RIFF/WAVE) + 8+16 (fmt) +
      8 (data).

Важные ограничения (сознательные, а не недоделки):
    * поддерживаются только PCM 16/24/32 и IEEE float 32/64; PCM 8 бит,
      A-law/µ-law, ADPCM и прочее сжатие → :class:`WavError`;
    * ``WAVE_FORMAT_EXTENSIBLE`` (0xFFFE) поддержан: фактический формат берётся
      из первых двух байт SubFormat GUID;
    * при записи все значения клиппятся в ``[-1, 1]`` — и целочисленные PCM,
      и float; это гарантирует валидный файл без «заворота» сэмплов. PCM
      дополнительно квантуется с округлением к ближайшему шагу (погрешность
      чтения не больше шага квантования: 1/32768, 1/8388608, 1/2**31);
    * парсер не доверяет полю размера RIFF: он идёт по чанкам, пропускает
      незнакомые (LIST/INFO, fact, bext, cue, JUNK и т.п.), учитывает
      padding нечётных чанков, принимает чанки в любом порядке.

Пример:
    >>> import pathlib, tempfile
    >>> import numpy as np
    >>> fs = 48000
    >>> t = np.arange(4800) / fs
    >>> x = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
    >>> path = pathlib.Path(tempfile.gettempdir()) / "tone.wav"
    >>> write_wav(path, x, fs, encoding="pcm24")
    >>> y, fs_back = read_wav(path)
    >>> float(np.max(np.abs(y - x))) < 1.0 / 8388608
    True
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

__all__ = [
    "WavError",
    "read_wav",
    "write_wav",
    "to_mono",
    "rms",
    "peak",
    "dbfs_peak",
    "dbfs_rms",
    "normalize_rms",
    "EPS",
    "SUPPORTED_ENCODINGS",
]

#: eps для dBFS-логарифмов: нулевой сигнал даёт -240 dBFS, а не -inf/NaN.
EPS = 1e-12

#: Кодировки, которые умеет писать :func:`write_wav`.
SUPPORTED_ENCODINGS: tuple[str, ...] = ("pcm16", "pcm24", "pcm32", "float32", "float64")

_FMT_PCM = 1
_FMT_IEEE_FLOAT = 3
_FMT_EXTENSIBLE = 0xFFFE

#: tag, bits_per_sample для каждой поддерживаемой кодировки.
_ENCODING_FMT: dict[str, tuple[int, int]] = {
    "pcm16": (_FMT_PCM, 16),
    "pcm24": (_FMT_PCM, 24),
    "pcm32": (_FMT_PCM, 32),
    "float32": (_FMT_IEEE_FLOAT, 32),
    "float64": (_FMT_IEEE_FLOAT, 64),
}

#: Раскладка первых 16 байт чанка ``fmt ``.
_FMT_STRUCT = struct.Struct("<HHIIHH")

#: Канонический заголовок: RIFF + fmt(16) + data.
_HEADER_STRUCT = struct.Struct("<4sI4s4sIHHIIHH4sI")


class WavError(Exception):
    """Битый RIFF/WAVE, неподдерживаемый формат или ошибка ввода-вывода."""


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Прочитать WAV-файл: ``(samples float64, sample_rate)``.

    Для моно возвращается массив формы ``(n,)``, для стерео и большего числа
    каналов — ``(n, channels)``. PCM масштабируется в ``[-1, 1]``, IEEE float
    возвращается как есть.

    Raises:
        WavError: файл не RIFF/WAVE, обрезан, не содержит ``fmt ``/``data``
            или формат не поддерживается.
    """
    source = Path(path)
    try:
        blob = source.read_bytes()
    except OSError as exc:
        raise WavError(f"{source}: не удалось прочитать файл: {exc}") from exc
    fmt_chunk, data_chunk = _scan_chunks(blob, source)
    return _decode(fmt_chunk, data_chunk, source)


def write_wav(
    path: str | Path,
    samples,
    sample_rate: int,
    encoding: str = "float32",
) -> None:
    """Записать WAV с каноническим 44-байтным RIFF-заголовком.

    Args:
        path: куда писать (родительский каталог должен существовать).
        samples: ``(n,)`` для моно или ``(n, channels)`` для многоканала;
            приведение к float64, всё клиппится в ``[-1, 1]`` (NaN → 0,
            ±inf → ±1).
        sample_rate: частота в Гц; принимается и ``int``, и целое ``float``.
        encoding: одна из :data:`SUPPORTED_ENCODINGS`.

    Raises:
        ValueError: неизвестная кодировка, неположительный sample_rate или
            неподходящая форма массива.
        WavError: ошибка записи на диск.
    """
    if encoding not in _ENCODING_FMT:
        allowed = ", ".join(SUPPORTED_ENCODINGS)
        raise ValueError(f"encoding={encoding!r}; допустимо: {allowed}")
    try:
        rate = float(sample_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"sample_rate={sample_rate!r} не число") from exc
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"sample_rate={sample_rate!r} должен быть положительным")
    fs = int(round(rate))

    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        raise ValueError(f"ожидается (n,) или (n, channels), получено {arr.shape}")
    channels = int(arr.shape[1])
    if channels < 1:
        raise ValueError("нулевое число каналов")
    if channels > 65535:
        raise ValueError(f"слишком много каналов: {channels} > 65535")

    clipped = np.clip(
        np.nan_to_num(arr, copy=True, nan=0.0, posinf=1.0, neginf=-1.0),
        -1.0,
        1.0,
    )
    fmt_tag, bits = _ENCODING_FMT[encoding]
    payload = _encode(clipped, encoding)
    block_align = channels * (bits // 8)
    byte_rate = fs * block_align
    padding = len(payload) & 1
    riff_size = 36 + len(payload) + padding
    header = _HEADER_STRUCT.pack(
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        fmt_tag,
        channels,
        fs,
        byte_rate,
        block_align,
        bits,
        b"data",
        len(payload),
    )
    try:
        with open(path, "wb") as handle:
            handle.write(header)
            handle.write(payload)
            if padding:
                handle.write(b"\x00")
    except OSError as exc:
        raise WavError(f"{path}: не удалось записать файл: {exc}") from exc


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Свести сигнал в моно: 1-D как есть, ``(n, channels)`` — среднее по каналам."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            return np.zeros(arr.shape[0], dtype=np.float64)
        return arr.mean(axis=1)
    raise ValueError(f"ожидается (n,) или (n, channels), получено {arr.shape}")


def rms(samples: np.ndarray) -> float:
    """Корень из среднего квадрата (по всем отсчётам/каналам), неотрицательный."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


def peak(samples: np.ndarray) -> float:
    """Максимум модуля; 0.0 для пустого массива."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.max(np.abs(arr)))


def dbfs_peak(samples: np.ndarray) -> float:
    """Пиковый уровень в dBFS: ``20*log10(peak + EPS)``; для нуля — -240 dBFS."""
    return 20.0 * math.log10(peak(samples) + EPS)


def dbfs_rms(samples: np.ndarray) -> float:
    """RMS-уровень в dBFS: ``20*log10(rms + EPS)``; для нуля — -240 dBFS."""
    return 20.0 * math.log10(rms(samples) + EPS)


def normalize_rms(samples: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    """Масштабировать сигнал так, чтобы его RMS был равен ``target_dbfs`` dBFS.

    Тишину (нулевой RMS) не трогаем — делить на ноль нечего, возвращается
    float64-копия. Форма входа сохраняется; результат — всегда float64.
    """
    arr = np.asarray(samples, dtype=np.float64)
    current = rms(arr)
    if current <= 0.0:
        return arr.copy()
    gain = 10.0 ** (float(target_dbfs) / 20.0) / current
    return arr * gain


def _scan_chunks(blob: bytes, source: Path) -> tuple[bytes, bytes]:
    """Найти первые чанки ``fmt `` и ``data``, устойчиво шагая по RIFF."""
    if len(blob) < 12:
        raise WavError(f"{source}: файл короче 12 байт — это не RIFF")
    if blob[0:4] != b"RIFF":
        raise WavError(f"{source}: нет сигнатуры 'RIFF'")
    if blob[8:12] != b"WAVE":
        raise WavError(f"{source}: нет сигнатуры 'WAVE'")

    fmt_chunk: bytes | None = None
    data_chunk: bytes | None = None
    offset = 12
    while offset + 8 <= len(blob):
        chunk_id = blob[offset : offset + 4]
        size = struct.unpack_from("<I", blob, offset + 4)[0]
        start = offset + 8
        end = start + size
        if end > len(blob):
            raise WavError(
                f"{source}: чанк {chunk_id!r} размером {size} Б выходит за конец "
                f"файла (файл {len(blob)} Б)"
            )
        if chunk_id == b"fmt " and fmt_chunk is None:
            fmt_chunk = blob[start:end]
        elif chunk_id == b"data" and data_chunk is None:
            data_chunk = blob[start:end]
        # Нечётный размер чанка дополняется одним байтом до чётного.
        offset = end + (size & 1)

    if fmt_chunk is None:
        raise WavError(f"{source}: в файле нет чанка 'fmt '")
    if data_chunk is None:
        raise WavError(f"{source}: в файле нет чанка 'data'")
    return fmt_chunk, data_chunk


def _decode(fmt_chunk: bytes, data: bytes, source: Path) -> tuple[np.ndarray, int]:
    """Разобрать ``fmt ``/``data`` в float64-массив и частоту дискретизации."""
    if len(fmt_chunk) < 16:
        raise WavError(f"{source}: чанк 'fmt ' короче 16 байт ({len(fmt_chunk)} Б)")
    audio_format, channels, sample_rate, _byte_rate, block_align, bits = (
        _FMT_STRUCT.unpack_from(fmt_chunk, 0)
    )

    if audio_format == _FMT_EXTENSIBLE:
        # cbSize (2 Б) + valid_bits (2 Б) + channel_mask (4 Б) + SubFormat (16 Б).
        if len(fmt_chunk) < 40:
            raise WavError(
                f"{source}: WAVE_FORMAT_EXTENSIBLE, но чанк 'fmt ' короче "
                f"40 байт — нет SubFormat GUID"
            )
        audio_format = struct.unpack_from("<H", fmt_chunk, 24)[0]

    if channels < 1:
        raise WavError(f"{source}: некорректное число каналов {channels}")
    if sample_rate <= 0:
        raise WavError(f"{source}: некорректная частота дискретизации {sample_rate}")
    if bits <= 0 or bits % 8 != 0:
        raise WavError(f"{source}: некорректная разрядность {bits} бит")

    if audio_format == _FMT_PCM and bits not in (16, 24, 32):
        raise WavError(f"{source}: PCM {bits} бит не поддерживается (только 16/24/32)")
    if audio_format == _FMT_IEEE_FLOAT and bits not in (32, 64):
        raise WavError(f"{source}: IEEE float {bits} бит не поддерживается (только 32/64)")
    if audio_format not in (_FMT_PCM, _FMT_IEEE_FLOAT):
        raise WavError(f"{source}: формат WAV {audio_format:#06x} не поддерживается")

    bytes_per_sample = bits // 8
    frame_size = channels * bytes_per_sample
    if block_align not in (0, frame_size):
        raise WavError(
            f"{source}: block_align={block_align} не согласован с "
            f"{channels} кан. × {bits} бит (= {frame_size})"
        )
    n_frames = len(data) // frame_size
    if n_frames * frame_size != len(data):
        # Хвост меньше кадра считаем мусором/паддингом и отбрасываем.
        data = data[: n_frames * frame_size]

    if audio_format == _FMT_PCM:
        if bits == 16:
            flat = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
        elif bits == 24:
            unsigned = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
            value = (
                unsigned[:, 0].astype(np.int32)
                | (unsigned[:, 1].astype(np.int32) << 8)
                | (unsigned[:, 2].astype(np.int32) << 16)
            )
            negative = (value & 0x800000) != 0
            signed = np.where(negative, value - 0x1000000, value)
            flat = signed.astype(np.float64) / 8388608.0
        else:  # bits == 32
            flat = np.frombuffer(data, dtype="<i4").astype(np.float64) / 2147483648.0
    elif bits == 32:
        flat = np.frombuffer(data, dtype="<f4").astype(np.float64)
    else:  # IEEE float, 64 бита
        flat = np.frombuffer(data, dtype="<f8").astype(np.float64)

    out = flat.reshape(n_frames, channels)
    if channels == 1:
        return out[:, 0], int(sample_rate)
    return out, int(sample_rate)


def _encode(arr: np.ndarray, encoding: str) -> bytes:
    """float64 ``(n, channels)`` → interleaved байты выбранной кодировки."""
    if encoding == "float32":
        return arr.astype("<f4").tobytes()
    if encoding == "float64":
        return arr.astype("<f8").tobytes()
    if encoding == "pcm16":
        quantized = np.clip(np.rint(arr * 32768.0), -32768.0, 32767.0).astype("<i2")
        return quantized.tobytes()
    if encoding == "pcm24":
        quantized = np.clip(np.rint(arr * 8388608.0), -8388608.0, 8388607.0).astype(
            np.int32
        )
        octets = np.empty(quantized.shape + (3,), dtype=np.uint8)
        octets[..., 0] = quantized & 0xFF
        octets[..., 1] = (quantized >> 8) & 0xFF
        octets[..., 2] = (quantized >> 16) & 0xFF
        return octets.tobytes()
    # pcm32 — последняя кодировка из _ENCODING_FMT.
    quantized = np.clip(np.rint(arr * 2147483648.0), -2147483648.0, 2147483647.0).astype(
        "<i4"
    )
    return quantized.tobytes()
