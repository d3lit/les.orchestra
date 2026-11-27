//! Быстрый стенд realtime-ядра: образ инструмента → JSON `orch-bench/1`.
//!
//! Бин ничего не решает про звук — он МЕРИТ то, что ядро на самом деле играет,
//! и складывает в плоский JSON, который потом читает `lab/harness/audit.py`.
//! Поэтому здесь нет ни serde, ни внешних крейтов, ни аудио-устройств:
//! только std, собственный радакс-2 FFT и собственный RIFF-писатель.
//!
//! Разделы (`mode=`):
//!   body      — импульс единичной силы в модальный корпус, АЧХ давления,
//!               полосы, центроид, вклад мод в излучение;
//!   strings   — для каждой струны и сдвига 0/5/7/12/19 полутонов: потери
//!               петли, арко-рендер (f0, атака, наклоны гармоник, полосы) и
//!               пиццикато;
//!   schelleng — эмпирический клин Шелленга для самой низкой и самой высокой
//!               струны: сетка (beta, k) → устойчивость → степенная подгонка
//!               границ F(beta);
//!   phrases   — быстрый деташе на 140 BPM, фортиссимо-аккорд на четырёх
//!               струнах (headroom) и хвост после снятия смычка;
//!   loudness  — только аккорд/headroom (быстрый прогон для отдельного замера).
//!
//! ```text
//! orch_bench image=instruments/cello.orchimg out=renders/harness/cello_rust.json
//! orch_bench image=instruments/contrabass.orchimg mode=body fs=44100
//! orch_bench image=instruments/cello.orchimg wav_dir=renders/harness/wav
//! ```
//!
//! Числа обязаны быть конечными: NaN/Inf на выходе JSON превращаются в `null`
//! и дублируются предупреждением `non_finite_<поле>`. Молча врать нельзя.

#![forbid(unsafe_code)]
// Measurement CLI: keep the dense loops readable; clippy style nits are noise here.
#![allow(
    clippy::manual_range_contains,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::unnecessary_map_or,
    clippy::vec_init_then_push
)]

use std::path::Path;
use std::time::Instant;

use orch_core::body::{ModalBody, Radiation};
use orch_core::compile;
use orch_core::performer::{choose_string, force_in_band, BowRide};
use orch_core::waveguide::{BowedWaveguide, BowState, Bridge, LoopLoss, BOW_HAIR_WIDTH};
use orch_core::{Instrument, InstrumentImage, Rosin, StringGesture, OUTPUT_SCALE};

// ─────────────────────────────────────────────────────────────────────────────
// Константы стенда
// ─────────────────────────────────────────────────────────────────────────────

const SCHEMA: &str = "orch-bench/1";

/// Длина импульсного отклика корпуса, отсчётов (2^k, как требует радакс-2).
const BODY_N: usize = 65536;

/// Полосы энергии, Гц. Перекрываются вплотную — доли в сумме дают ~100 %.
const BANDS: [(f64, f64); 5] = [
    (60.0, 250.0),
    (250.0, 800.0),
    (800.0, 2000.0),
    (2000.0, 5000.0),
    (5000.0, 20000.0),
];

/// Сдвиги в полутонах от открытой струны.
const SHIFTS: [i32; 5] = [0, 5, 7, 12, 19];

/// Порог «сильной моды подставки», Н/м (борьба с самой громкой модой корпуса).
const STRONG_BRIDGE_AMP: f64 = 3.0;

/// Параметры арко/деташе по умолчанию: средняя скорость ведения.
const BOW_SPEED: f64 = 0.18;

/// Скорость смычка в скане Шелленга, м/с (по контракту).
const SCHELLENG_V: f64 = 0.20;
/// Длина одного прогона скана, с. Короче 0.6 с нельзя: режим не успевает
/// установиться, а дольше 1.2 — стенд перестаёт быть быстрым.
const SCHELLENG_DURATION: f64 = 1.2;
const BETA_GRID: [f64; 4] = [0.05, 0.08, 0.12, 0.18];
const K_GRID: [f64; 16] = [
    0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.22, 0.32, 0.46, 0.68, 1.0, 1.5, 2.2, 3.2, 4.6, 5.0,
];

/// Критерии устойчивости клина (эвристика по огибающей силы на подставке).
const STABLE_CREST_MAX: f64 = 4.5;
const STABLE_RIPPLE_MAX: f64 = 0.5;
const STABLE_SUBHARMONIC_MAX: f64 = 0.3;
const STABLE_F0_TOL: f64 = 0.05;
const STABLE_F0_SHARE_MIN: f64 = 0.10;
const STABLE_DECAY_MIN: f64 = 0.5;
const STABLE_REL_RMS_MIN: f64 = 0.02;
/// Минимальная высота автокорреляции силы на периоде (периодичность).
const STABLE_PERIODICITY_MIN: f64 = 0.60;
/// Допуск кинематического критерия: доля прилипания против `1 - beta`.
/// Асимметрично: у чистого Гельмгольца прилипание чуть НИЖЕ 1-beta
/// (измерено 0.948 при 0.950 и 0.904 при 0.910), а залипшая струна даёт
/// прилипание выше 1-beta — её и надо отсечь.
const STABLE_STICK_MINUS: f64 = 0.04;
const STABLE_STICK_PLUS: f64 = 0.005;

/// Деташе 140 BPM: четверть = 60/140 с.
const DETACHE_BPM: f64 = 140.0;
const DETACHE_QUARTER_S: f64 = 60.0 / 140.0;
const DETACHE_SIXTEENTH_S: f64 = DETACHE_QUARTER_S / 4.0;
const DETACHE_EIGHTH_S: f64 = DETACHE_QUARTER_S / 2.0;

const CELLO_REGISTER: [f64; 2] = [196.00, 349.23];
const BASS_REGISTER: [f64; 2] = [49.00, 87.31];
const CELLO_PITCHES: [f64; 7] = [196.00, 220.00, 246.94, 261.63, 293.66, 329.63, 349.23];
const BASS_PITCHES: [f64; 7] = [49.00, 55.00, 61.74, 65.41, 73.42, 82.41, 87.31];
/// Индексы нот в фразе деташе: чередование шестнадцатых и восьмых.
const DETACHE_SEQ: [(usize, bool); 8] = [
    (0, true),
    (1, false),
    (2, true),
    (3, false),
    (4, true),
    (5, false),
    (6, true),
    (3, false),
];

const CHORD_VELOCITY: f64 = 0.35;
const CHORD_BETA: f64 = 0.045;
const CHORD_GRIP: f64 = 1.1;
const CHORD_DAMPING: f64 = 0.5;
const CHORD_SECONDS: f64 = 2.0;
const TARGET_DBFS: f64 = -3.0;

const RELEASE_DAMPER: f64 = 0.85;
const RELEASE_SILENCE: [f64; 3] = [1.0, 3.0, 5.0];
const RELEASE_NOTE_S: f64 = 0.25;
/// Длина опорной длинной ноты и хвост, по которому берётся её стационар.
const REFERENCE_NOTE_S: f64 = 1.1;
const STEADY_TAIL_S: f64 = 0.5;
/// Глушилка соседних струн на время изолированного замера одной струны.
const ISOLATION_DAMPER: f64 = 0.95;

/// Нижний порог для логарифмов: чтобы dBFS был конечным даже в полной тишине.
const DB_FLOOR_PA: f64 = 1e-30;

// ─────────────────────────────────────────────────────────────────────────────
// CLI
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    All,
    Body,
    Strings,
    Schelleng,
    Phrases,
    Loudness,
}

struct Options {
    image: String,
    mode: Mode,
    hair_width: f64,
    fs: f64,
    out: String,
    wav_dir: Option<String>,
    warnings: Vec<String>,
}

impl Options {
    fn section_names(&self) -> Vec<&'static str> {
        match self.mode {
            Mode::All => vec!["body", "strings", "schelleng", "phrases"],
            Mode::Body => vec!["body"],
            Mode::Strings => vec!["strings"],
            Mode::Schelleng => vec!["schelleng"],
            Mode::Phrases => vec!["phrases"],
            Mode::Loudness => vec!["loudness"],
        }
    }
}

fn parse_args() -> Options {
    let mut opts = Options {
        image: "instruments/cello.orchimg".to_string(),
        mode: Mode::All,
        hair_width: BOW_HAIR_WIDTH,
        fs: 48000.0,
        out: String::new(),
        wav_dir: None,
        warnings: Vec::new(),
    };

    for arg in std::env::args().skip(1) {
        let Some((key, value)) = arg.split_once('=') else {
            push_warning(&mut opts.warnings, format!("bad_arg_{arg}"));
            eprintln!("orch_bench: аргумент без '=' проигнорирован: {arg}");
            continue;
        };
        match key {
            "image" => {
                if value.is_empty() {
                    push_warning(&mut opts.warnings, "empty_image_arg".to_string());
                } else {
                    opts.image = value.to_string();
                }
            }
            "mode" => match value {
                "all" => opts.mode = Mode::All,
                "body" => opts.mode = Mode::Body,
                "strings" => opts.mode = Mode::Strings,
                "schelleng" => opts.mode = Mode::Schelleng,
                "phrases" => opts.mode = Mode::Phrases,
                "loudness" => opts.mode = Mode::Loudness,
                other => {
                    push_warning(&mut opts.warnings, format!("unknown_mode_{other}"));
                    eprintln!("orch_bench: неизвестный mode={other}, беру all");
                }
            },
            "hair_width" => match value.parse::<f64>() {
                Ok(v) if v.is_finite() && v >= 0.0 => opts.hair_width = v,
                _ => {
                    push_warning(&mut opts.warnings, "invalid_hair_width".to_string());
                    eprintln!("orch_bench: hair_width={value} не число — беру {BOW_HAIR_WIDTH}");
                }
            },
            "fs" => match value.parse::<f64>() {
                Ok(v) if v.is_finite() && v >= 8000.0 && v <= 768000.0 => opts.fs = v,
                _ => {
                    push_warning(&mut opts.warnings, "invalid_fs".to_string());
                    eprintln!("orch_bench: fs={value} вне 8000..768000 — беру 48000");
                }
            },
            "out" => opts.out = value.to_string(),
            "wav_dir" => {
                if value.is_empty() {
                    push_warning(&mut opts.warnings, "empty_wav_dir_arg".to_string());
                } else {
                    opts.wav_dir = Some(value.to_string());
                }
            }
            other => {
                push_warning(&mut opts.warnings, format!("unknown_arg_{other}"));
                eprintln!("orch_bench: неизвестный ключ '{other}' проигнорирован");
            }
        }
    }
    opts
}

// ─────────────────────────────────────────────────────────────────────────────
// JSON: своё дерево и свой писатель. Без serde, детерминированно.
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

fn push_warning(warnings: &mut Vec<String>, message: String) {
    if !warnings.iter().any(|w| w == &message) {
        warnings.push(message);
    }
}

/// Число в дерево: не-конечное становится `null` и предупреждением.
fn jnum(value: f64, warnings: &mut Vec<String>, field: &str) -> J {
    if value.is_finite() {
        J::Num(value)
    } else {
        push_warning(warnings, format!("non_finite_{field}"));
        J::Null
    }
}

fn jnums(values: &[f64], warnings: &mut Vec<String>, field: &str) -> J {
    J::Arr(
        values
            .iter()
            .map(|v| jnum(*v, warnings, field))
            .collect(),
    )
}

fn jobj(fields: Vec<(&str, J)>) -> J {
    J::Obj(
        fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

/// Число для сырых строк скана: не-конечное → `null` БЕЗ предупреждения.
///
/// Строка (beta, k) — это измерение, а не отчётное поле: на краях сетки
/// сигнала может не быть, и `null` там ожидаем. Предупреждения остаются только
/// за полями сводного отчёта, где `null` означает потерю метрики.
fn jnum_quiet(value: f64) -> J {
    if value.is_finite() {
        J::Num(value)
    } else {
        J::Null
    }
}

fn jstr(value: impl Into<String>) -> J {
    J::Str(value.into())
}

fn is_flat(value: &J) -> bool {
    matches!(value, J::Null | J::Bool(_) | J::Num(_) | J::Str(_))
}

impl J {
    fn render(&self, out: &mut String, level: usize) {
        match self {
            J::Null => out.push_str("null"),
            J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Num(v) => out.push_str(&format_f64(*v)),
            J::Str(s) => write_json_string(out, s),
            J::Arr(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                if items.iter().all(is_flat) {
                    out.push('[');
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        item.render(out, level);
                    }
                    out.push(']');
                } else {
                    out.push_str("[\n");
                    for (i, item) in items.iter().enumerate() {
                        push_indent(out, level + 1);
                        item.render(out, level + 1);
                        if i + 1 < items.len() {
                            out.push(',');
                        }
                        out.push('\n');
                    }
                    push_indent(out, level);
                    out.push(']');
                }
            }
            J::Obj(fields) => {
                if fields.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (i, (key, value)) in fields.iter().enumerate() {
                    push_indent(out, level + 1);
                    write_json_string(out, key);
                    out.push_str(": ");
                    value.render(out, level + 1);
                    if i + 1 < fields.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, level);
                out.push('}');
            }
        }
    }

    fn to_pretty_string(&self) -> String {
        let mut out = String::with_capacity(1 << 17);
        self.render(&mut out, 0);
        out.push('\n');
        out
    }
}

fn push_indent(out: &mut String, level: usize) {
    for _ in 0..level {
        out.push_str("  ");
    }
}

/// Детерминированное представление конечного f64, валидное как JSON-число.
///
/// Display у f64 даёт кратчайшую десятичную запись, которая читается обратно
/// бит в бит; экспоненциальной формы он не выдаёт, поэтому получается
/// обычный JSON-number.
fn format_f64(value: f64) -> String {
    if !value.is_finite() {
        return "null".to_string();
    }
    format!("{value}")
}

fn write_json_string(out: &mut String, value: &str) {
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ─────────────────────────────────────────────────────────────────────────────
// FFT: итеративное радакс-2 Кули–Тьюки на парах (re, im)
// ─────────────────────────────────────────────────────────────────────────────

fn next_pow2(n: usize) -> usize {
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p.max(2)
}

fn fft(buf: &mut [(f64, f64)]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    debug_assert!(n.is_power_of_two(), "FFT требует степень двойки");
    // Битовое реверсирование индексов.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    // Бабочки.
    let mut len = 2usize;
    while len <= n {
        let angle = -2.0 * std::f64::consts::PI / len as f64;
        let (ws_re, ws_im) = (angle.cos(), angle.sin());
        let half = len / 2;
        let mut start = 0usize;
        while start < n {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let i0 = start + k;
                let i1 = i0 + half;
                let (ur, ui) = buf[i0];
                let (vr0, vi0) = buf[i1];
                let vr = vr0 * wr - vi0 * wi;
                let vi = vr0 * wi + vi0 * wr;
                buf[i0] = (ur + vr, ui + vi);
                buf[i1] = (ur - vr, ui - vi);
                let nwr = wr * ws_re - wi * ws_im;
                wi = wr * ws_im + wi * ws_re;
                wr = nwr;
                let _ = k;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Мощность спектра `|X_k|^2`, k = 0..nfft/2. Сигнал дополняется нулями.
fn power_of_windowed(xw: &[f64], nfft: usize) -> Vec<f64> {
    power_of_signal(xw, nfft)
}

/// Мощность спектра БЕЗ окна: для импульсных откликов окно только врёт.
///
/// Импульсный отклик корпуса — это конечная импульсная характеристика: вся
/// энергия в первых десятках миллисекунд, и окно Ханна с его нулём на краю
/// режет ровно её. Для стационарных и медленно затухающих сигналов доля энергии
/// в полосе — тоже физическая величина, поэтому окно здесь не нужно нигде:
/// считается энергия, а не амплитуда тона.
fn power_of_signal(x: &[f64], nfft: usize) -> Vec<f64> {
    let mut buf = vec![(0.0f64, 0.0f64); nfft];
    for (i, v) in x.iter().enumerate() {
        if i >= nfft {
            break;
        }
        buf[i] = (*v, 0.0);
    }
    fft(&mut buf);
    (0..=nfft / 2)
        .map(|k| {
            let (re, im) = buf[k];
            re * re + im * im
        })
        .collect()
}

/// Окно Ханна плюс удаление среднего. Возвращает (сигнал, сумма окна).
fn windowed(x: &[f64]) -> (Vec<f64>, f64) {
    let n = x.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let mean = x.iter().sum::<f64>() / n as f64;
    let denom = if n > 1 { (n - 1) as f64 } else { 1.0 };
    let mut out = Vec::with_capacity(n);
    let mut wsum = 0.0f64;
    for (i, v) in x.iter().enumerate() {
        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / denom).cos();
        out.push((v - mean) * w);
        wsum += w;
    }
    (out, wsum)
}

/// Амплитуда синусоиды на частоте `f` в уже оконном сигнале.
fn tone_amp(xw: &[f64], wsum: f64, fs: f64, f: f64) -> f64 {
    if xw.is_empty() || wsum <= 0.0 || !(f > 0.0) || f >= fs / 2.0 {
        return 0.0;
    }
    let step = 2.0 * std::f64::consts::PI * f / fs;
    let (ss, cc) = (step.sin(), step.cos());
    let (mut osc_re, mut osc_im) = (1.0f64, 0.0f64);
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for v in xw.iter() {
        re += v * osc_re;
        im -= v * osc_im;
        let nre = osc_re * cc - osc_im * ss;
        osc_im = osc_re * ss + osc_im * cc;
        osc_re = nre;
    }
    let mag = (re * re + im * im).sqrt();
    2.0 * mag / wsum
}

// ─────────────────────────────────────────────────────────────────────────────
// Общие измерения: RMS, пик, полосы, центроид, автокорреляционный f0
// ─────────────────────────────────────────────────────────────────────────────

fn rms(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    let sum: f64 = x.iter().map(|v| v * v).sum();
    (sum / x.len() as f64).sqrt()
}

fn peak_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// dBFS от физического давления: `20 log10(pa / 669)`.
fn dbfs_pa(pa: f64) -> f64 {
    20.0 * (pa.abs() * OUTPUT_SCALE).max(DB_FLOOR_PA).log10()
}

fn db_ratio(value: f64) -> f64 {
    20.0 * value.max(DB_FLOOR_PA).log10()
}

struct SpectrumStats {
    band_pct: [f64; 5],
    centroid_hz: f64,
    peak_to_median_db: f64,
    /// Полная мощность в 20 Гц..Найквист (для доли первой гармоники).
    power_all: f64,
}

fn spectrum_stats(power: &[f64], fs: f64) -> SpectrumStats {
    let nfft = 2 * power.len().saturating_sub(1);
    let df = if nfft > 0 { fs / nfft as f64 } else { 1.0 };
    let mut band_sum = [0.0f64; 5];
    let mut power_bands = 0.0f64;
    let mut power_all = 0.0f64;
    let mut centroid_num = 0.0f64;
    let mut peak_band = 0.0f64;
    let mut peak_hz = 0.0f64;

    for (k, p) in power.iter().enumerate() {
        let f = k as f64 * df;
        if f >= 20.0 && f < fs / 2.0 {
            power_all += p;
        }
        if (60.0..20000.0).contains(&f) {
            power_bands += p;
            centroid_num += f * p;
        }
        for (b, (lo, hi)) in BANDS.iter().enumerate() {
            if f >= *lo && f < *hi {
                band_sum[b] += p;
            }
        }
        if (100.0..=5000.0).contains(&f) && *p > peak_band {
            peak_band = *p;
            peak_hz = f;
        }
    }

    let mut band_pct = [0.0f64; 5];
    if power_bands > 0.0 {
        for b in 0..5 {
            band_pct[b] = 100.0 * band_sum[b] / power_bands;
        }
    } else {
        for item in band_pct.iter_mut() {
            *item = f64::NAN;
        }
    }

    let centroid_hz = if power_bands > 0.0 {
        centroid_num / power_bands
    } else {
        f64::NAN
    };

    let mut vals: Vec<f64> = power
        .iter()
        .enumerate()
        .filter(|(k, _)| {
            let f = *k as f64 * df;
            (100.0..=5000.0).contains(&f)
        })
        .map(|(_, p)| *p)
        .collect();
    let peak_to_median_db = if vals.len() >= 2 {
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = if vals.len() % 2 == 1 {
            vals[vals.len() / 2]
        } else {
            0.5 * (vals[vals.len() / 2 - 1] + vals[vals.len() / 2])
        };
        let peak = vals[vals.len() - 1];
        if median > 0.0 && peak > 0.0 {
            10.0 * (peak / median).log10()
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };
    let _ = peak_hz;

    SpectrumStats {
        band_pct,
        centroid_hz,
        peak_to_median_db,
        power_all,
    }
}

/// Мощность в полосе частот по бинам спектра.
fn band_bin_power(power: &[f64], fs: f64, lo_hz: f64, hi_hz: f64) -> f64 {
    let nfft = 2 * power.len().saturating_sub(1);
    if nfft == 0 {
        return 0.0;
    }
    let df = fs / nfft as f64;
    let mut sum = 0.0f64;
    for (k, p) in power.iter().enumerate() {
        let f = k as f64 * df;
        if f >= lo_hz && f <= hi_hz {
            sum += p;
        }
    }
    sum
}

/// Оценка f0 автокорреляцией с параболической интерполяцией.
///
/// Окно поиска задаётся относительно известной цели: струна уже перестроена
/// `set_string_frequency`, и настоящая частота обязана быть рядом. Широкий
/// поиск ловит не тот максимум: у широкой ленты волоса на пиле Гельмгольца
/// есть боковые лепестки, и ACF уезжает на 4/3 периода (проверено на
/// виолончели: +524 цента — это артефакт измерения, а не строй). Поэтому для
/// строя окно узкое, а для классификации режима в клине Шелленга — широкое.
fn estimate_f0(x: &[f64], fs: f64, expected: f64, rel_tol: f64) -> Option<(f64, f64)> {
    let n = x.len();
    if n < 128 || !(expected > 0.0) || !fs.is_finite() {
        return None;
    }
    let mean = x.iter().sum::<f64>() / n as f64;
    let xs: Vec<f64> = x.iter().map(|v| v - mean).collect();

    let tol = rel_tol.clamp(0.02, 0.45);
    let lag_lo = ((fs / (expected * (1.0 + tol))).floor() as usize).max(2);
    let lag_hi = ((fs / (expected * (1.0 - tol))).ceil() as usize).min(n / 2);
    if lag_hi <= lag_lo + 3 {
        return None;
    }

    let mut pref = vec![0.0f64; n + 1];
    for i in 0..n {
        pref[i + 1] = pref[i] + xs[i] * xs[i];
    }
    let mut r = vec![0.0f64; lag_hi + 2];
    for lag in lag_lo.saturating_sub(1)..=lag_hi + 1 {
        if lag >= n {
            break;
        }
        let mut acc = 0.0f64;
        for t in 0..n - lag {
            acc += xs[t] * xs[t + lag];
        }
        let e0 = pref[n - lag] - pref[0];
        let e1 = pref[n] - pref[lag];
        let den = (e0 * e1).sqrt();
        r[lag] = if den > 1e-300 { acc / den } else { 0.0 };
    }

    let mut k = lag_lo;
    let mut best = f64::NEG_INFINITY;
    for lag in lag_lo..=lag_hi {
        if r[lag] > best {
            best = r[lag];
            k = lag;
        }
    }
    if !best.is_finite() || best <= 0.10 {
        return None;
    }
    if k == 0 || k + 1 >= r.len() {
        return None;
    }
    let (rm, r0, rp) = (r[k - 1], r[k], r[k + 1]);
    let den = rm - 2.0 * r0 + rp;
    let delta = if den.abs() > 1e-12 {
        (0.5 * (rm - rp) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let lag = k as f64 + delta;
    let f0 = fs / lag;
    if f0.is_finite() && f0 > 0.0 {
        Some((f0, r0))
    } else {
        None
    }
}

/// Время до −3 дБ от стационарного RMS по окнам `window_ms`. NaN — не добралось.
fn attack_time_ms(x: &[f64], fs: f64, steady_rms: f64, window_ms: f64) -> f64 {
    let w = ((window_ms * 0.001 * fs).round() as usize).max(1);
    if x.len() < w || !(steady_rms > 0.0) || !steady_rms.is_finite() {
        return f64::NAN;
    }
    let threshold = steady_rms * 10f64.powf(-3.0 / 20.0);
    let mut i = 0usize;
    while (i + 1) * w <= x.len() {
        if rms(&x[i * w..(i + 1) * w]) >= threshold {
            return (i as f64 + 1.0) * window_ms;
        }
        i += 1;
    }
    f64::NAN
}

/// Наклон огибающей гармоник 1..10: МНК по (ln n, ln amp).
fn harmonic_slope(x: &[f64], fs: f64, f0: f64) -> f64 {
    if !(f0 > 0.0) || x.len() < 64 {
        return f64::NAN;
    }
    let (xw, wsum) = windowed(x);
    let mut points: Vec<(f64, f64)> = Vec::new();
    for h in 1..=10usize {
        let f = h as f64 * f0;
        if f >= 0.45 * fs {
            break;
        }
        let amp = tone_amp(&xw, wsum, fs, f);
        if amp > 0.0 && amp.is_finite() {
            points.push((h as f64, amp));
        }
    }
    if points.len() < 2 {
        return f64::NAN;
    }
    let n = points.len() as f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    for (h, a) in points.iter() {
        let xx = h.ln();
        let yy = a.ln();
        sx += xx;
        sy += yy;
        sxx += xx * xx;
        sxy += xx * yy;
    }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        return f64::NAN;
    }
    (n * sxy - sx * sy) / denom
}

/// Средняя/пиковая/полосная статистика по буферу давления.
struct SignalStats {
    rms_pa: f64,
    peak_pa: f64,
    crest_db: f64,
    band_pct: [f64; 5],
    centroid_hz: f64,
}

fn signal_stats(x: &[f64], fs: f64, spectrum_slice: &[f64]) -> SignalStats {
    let r = rms(x);
    let p = peak_abs(x);
    let crest_db = if r > 0.0 {
        db_ratio(p / r)
    } else {
        f64::NAN
    };
    let (xw, _) = windowed(spectrum_slice);
    let nfft = next_pow2(spectrum_slice.len().max(2));
    let _ = xw;
    let power = power_of_signal(spectrum_slice, nfft);
    let spec = spectrum_stats(&power, fs);
    SignalStats {
        rms_pa: r,
        peak_pa: p,
        crest_db,
        band_pct: spec.band_pct,
        centroid_hz: spec.centroid_hz,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WAV: RIFF WAVE IEEE float32, моно
// ─────────────────────────────────────────────────────────────────────────────

fn write_wav_f32(path: &Path, fs: f64, samples: &[f64]) -> std::io::Result<()> {
    use std::io::Write as _;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let n = samples.len();
    let data_bytes = (n * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let sample_rate = fs.round() as u32;
    file.write_all(b"RIFF")?;
    file.write_all(&riff_size.to_le_bytes())?;
    file.write_all(b"WAVE")?;
    file.write_all(b"fmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&3u16.to_le_bytes())?; // WAVE_FORMAT_IEEE_FLOAT
    file.write_all(&1u16.to_le_bytes())?; // моно
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&(sample_rate * 4).to_le_bytes())?; // byte rate
    file.write_all(&4u16.to_le_bytes())?; // block align
    file.write_all(&32u16.to_le_bytes())?; // bits per sample
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;
    for v in samples {
        let sample = if v.is_finite() { *v } else { 0.0 } as f32;
        file.write_all(&sample.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// BODY AUDIT
// ─────────────────────────────────────────────────────────────────────────────

struct ModeInfo {
    index: usize,
    freq_hz: f64,
    q: f64,
    t60_s: f64,
    bridge_amp: f64,
    volume_weight: f64,
    radiation_weight: f64,
    radiation_share_pct: f64,
    label: &'static str,
}

impl ModeInfo {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("index", J::Num(self.index as f64)),
            ("freq_hz", jnum(self.freq_hz, warnings, "freq_hz")),
            ("q", jnum(self.q, warnings, "q")),
            ("t60_s", jnum(self.t60_s, warnings, "t60_s")),
            ("bridge_amp", jnum(self.bridge_amp, warnings, "bridge_amp")),
            (
                "volume_weight",
                jnum(self.volume_weight, warnings, "volume_weight"),
            ),
            (
                "radiation_weight",
                jnum(self.radiation_weight, warnings, "radiation_weight"),
            ),
            (
                "radiation_share_pct",
                jnum(self.radiation_share_pct, warnings, "radiation_share_pct"),
            ),
            ("label", jstr(self.label)),
        ])
    }
}

struct BranchStats {
    band_pct: [f64; 5],
    centroid_hz: f64,
    peak_to_median_db: f64,
}

struct BodyAudit {
    n_modes: usize,
    ka1_cutoff_hz: f64,
    impulse_peak_pa: f64,
    rms_pa: f64,
    band_pct: [f64; 5],
    total: SignalStats,
    total_peak_to_median_db: f64,
    volume: BranchStats,
    bridge: BranchStats,
    modes: Vec<ModeInfo>,
    bridge_modes: Vec<ModeInfo>,
    mode_q_max: f64,
    bridge_mode_q_max: f64,
}

fn compute_body_audit(
    img: &InstrumentImage,
    fs: f64,
    warnings: &mut Vec<String>,
) -> Result<BodyAudit, String> {
    let body_img = img.body.below_nyquist(fs);
    let n_below = body_img.freqs.len();
    let mut body = ModalBody::new(&body_img, fs).map_err(|e| e.to_string())?;
    let mut rad = Radiation::new(fs, img.body_area);
    let mut rad_vol = Radiation::new(fs, img.body_area);
    let mut rad_vel = Radiation::new(fs, img.body_area);
    let cutoff = rad.cutoff;
    if !(cutoff > 0.0 && cutoff.is_finite()) {
        push_warning(warnings, "invalid_ka1_cutoff".to_string());
    }

    let mut total = vec![0.0f64; BODY_N];
    let mut volume = vec![0.0f64; BODY_N];
    let mut bridge = vec![0.0f64; BODY_N];
    for i in 0..BODY_N {
        if i == 0 {
            body.drive(1.0);
        }
        body.advance();
        let vol = body.volume();
        let bv = body.bridge_velocity();
        total[i] = rad.process(vol, bv);
        volume[i] = rad_vol.process(vol, 0.0);
        bridge[i] = rad_vel.process(0.0, bv);
    }

    let impulse_peak = peak_abs(&total);
    let impulse_rms = rms(&total);

    // Три спектра мощности: полный, объёмная ветвь, ветвь скорости подставки.
    // Окно не нужно: это импульсные характеристики, энергия в них конечна.
    let nfft = BODY_N.max(next_pow2(total.len().max(1)));
    let p_total = power_of_signal(&total, nfft);
    let p_volume = power_of_signal(&volume, nfft);
    let p_bridge = power_of_signal(&bridge, nfft);
    let st_total = spectrum_stats(&p_total, fs);
    let st_volume = spectrum_stats(&p_volume, fs);
    let st_bridge = spectrum_stats(&p_bridge, fs);

    // Аналитические веса излучения каждой моды (нижняя и верхняя ветвь).
    let n = body_img.freqs.len();
    let mut weights = vec![0.0f64; n];
    let mut weight_sum = 0.0f64;
    for i in 0..n {
        let alpha = body_img.alphas[i].max(1e-12);
        let omega = 2.0 * std::f64::consts::PI * body_img.freqs[i];
        let lower = (body_img.volume_weight[i] * omega * omega).powi(2) / alpha;
        let upper = (body_img.bridge_amp[i] * omega * 2.0 * std::f64::consts::PI * cutoff
            * img.body_area * orch_core::body::RADIATION_EFFECTIVE_AREA)
            .powi(2)
            / alpha;
        let w = lower + upper;
        weights[i] = w;
        weight_sum += w;
    }

    let mut q_all = vec![0.0f64; n];
    for i in 0..n {
        q_all[i] = std::f64::consts::PI * body_img.freqs[i] / body_img.alphas[i].max(1e-12);
    }
    let mode_q_max = q_all.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let make_mode = |idx: usize| -> ModeInfo {
        let alpha = body_img.alphas[idx].max(1e-12);
        let freq = body_img.freqs[idx];
        let q = std::f64::consts::PI * freq / alpha;
        let share = if weight_sum > 0.0 {
            100.0 * weights[idx] / weight_sum
        } else {
            f64::NAN
        };
        let strong = body_img.bridge_amp[idx].abs() >= STRONG_BRIDGE_AMP;
        ModeInfo {
            index: idx,
            freq_hz: freq,
            q,
            t60_s: 6.0 * std::f64::consts::LN_10 / alpha,
            bridge_amp: body_img.bridge_amp[idx],
            volume_weight: body_img.volume_weight[idx],
            radiation_weight: weights[idx],
            radiation_share_pct: share,
            label: if strong { "bridge" } else { "panel" },
        }
    };

    // Топ-8 по аналитическому вкладу в излучение.
    let mut by_radiation: Vec<usize> = (0..n).collect();
    by_radiation.sort_by(|a, b| {
        weights[*b]
            .partial_cmp(&weights[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let modes: Vec<ModeInfo> = by_radiation.iter().take(8).map(|&i| make_mode(i)).collect();

    // Топ-8 по |bridge_amp| — кто реально трясёт подставку.
    let mut by_bridge: Vec<usize> = (0..n).collect();
    by_bridge.sort_by(|a, b| {
        body_img.bridge_amp[*b]
            .abs()
            .partial_cmp(&body_img.bridge_amp[*a].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let bridge_modes: Vec<ModeInfo> = by_bridge.iter().take(8).map(|&i| make_mode(i)).collect();

    let mut bridge_q = f64::NEG_INFINITY;
    for i in 0..n {
        if body_img.bridge_amp[i].abs() >= STRONG_BRIDGE_AMP {
            bridge_q = bridge_q.max(q_all[i]);
        }
    }
    let bridge_mode_q_max = if bridge_q.is_finite() { bridge_q } else { f64::NAN };

    Ok(BodyAudit {
        n_modes: n_below,
        ka1_cutoff_hz: cutoff,
        impulse_peak_pa: impulse_peak,
        rms_pa: impulse_rms,
        band_pct: st_total.band_pct,
        total: SignalStats {
            rms_pa: impulse_rms,
            peak_pa: impulse_peak,
            crest_db: if impulse_rms > 0.0 {
                db_ratio(impulse_peak / impulse_rms)
            } else {
                f64::NAN
            },
            band_pct: st_total.band_pct,
            centroid_hz: st_total.centroid_hz,
        },
        total_peak_to_median_db: st_total.peak_to_median_db,
        volume: BranchStats {
            band_pct: st_volume.band_pct,
            centroid_hz: st_volume.centroid_hz,
            peak_to_median_db: st_volume.peak_to_median_db,
        },
        bridge: BranchStats {
            band_pct: st_bridge.band_pct,
            centroid_hz: st_bridge.centroid_hz,
            peak_to_median_db: st_bridge.peak_to_median_db,
        },
        modes,
        bridge_modes,
        mode_q_max,
        bridge_mode_q_max,
    })
}

impl BodyAudit {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        let bands_hz = J::Arr(
            BANDS.iter()
                .map(|(lo, hi)| J::Arr(vec![J::Num(*lo), J::Num(*hi)]))
                .collect(),
        );
        let total_pressure = jobj(vec![
            (
                "band_energy_pct",
                jnums(&self.total.band_pct, warnings, "band_energy_pct"),
            ),
            (
                "spectral_centroid_hz",
                jnum(self.total.centroid_hz, warnings, "spectral_centroid_hz"),
            ),
            (
                "peak_to_median_db",
                jnum(self.total_peak_to_median_db, warnings, "peak_to_median_db"),
            ),
            ("peak_pa", jnum(self.total.peak_pa, warnings, "peak_pa")),
            ("rms_pa", jnum(self.total.rms_pa, warnings, "rms_pa")),
        ]);
        let volume_branch = jobj(vec![
            (
                "band_energy_pct",
                jnums(&self.volume.band_pct, warnings, "band_energy_pct"),
            ),
            (
                "spectral_centroid_hz",
                jnum(self.volume.centroid_hz, warnings, "spectral_centroid_hz"),
            ),
            (
                "peak_to_median_db",
                jnum(self.volume.peak_to_median_db, warnings, "peak_to_median_db"),
            ),
        ]);
        let bridge_branch = jobj(vec![
            (
                "band_energy_pct",
                jnums(&self.bridge.band_pct, warnings, "band_energy_pct"),
            ),
            (
                "spectral_centroid_hz",
                jnum(self.bridge.centroid_hz, warnings, "spectral_centroid_hz"),
            ),
            (
                "peak_to_median_db",
                jnum(self.bridge.peak_to_median_db, warnings, "peak_to_median_db"),
            ),
        ]);
        jobj(vec![
            ("n_modes", J::Num(self.n_modes as f64)),
            (
                "ka1_cutoff_hz",
                jnum(self.ka1_cutoff_hz, warnings, "ka1_cutoff_hz"),
            ),
            (
                "impulse_peak_pa",
                jnum(self.impulse_peak_pa, warnings, "impulse_peak_pa"),
            ),
            ("rms_pa", jnum(self.rms_pa, warnings, "rms_pa")),
            ("bands_hz", bands_hz),
            (
                "band_energy_pct",
                jnums(&self.band_pct, warnings, "band_energy_pct"),
            ),
            ("total_pressure", total_pressure),
            ("volume_accel_branch", volume_branch),
            ("bridge_vel_branch", bridge_branch),
            (
                "modes",
                J::Arr(self.modes.iter().map(|m| m.to_json(warnings)).collect()),
            ),
            (
                "bridge_modes",
                J::Arr(self.bridge_modes.iter().map(|m| m.to_json(warnings)).collect()),
            ),
            ("mode_q_max", jnum(self.mode_q_max, warnings, "mode_q_max")),
            (
                "bridge_mode_q_max",
                jnum(self.bridge_mode_q_max, warnings, "bridge_mode_q_max"),
            ),
            ("strong_bridge_amp", J::Num(STRONG_BRIDGE_AMP)),
        ])
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// STRING AUDIT
// ─────────────────────────────────────────────────────────────────────────────

struct LossAudit {
    n_taps: usize,
    group_delay_samples: f64,
    delay_share_of_period: f64,
    h_mag: f64,
    loop_gain_target: f64,
    loss_ratio: f64,
}

impl LossAudit {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("n_taps", J::Num(self.n_taps as f64)),
            (
                "group_delay_samples",
                jnum(self.group_delay_samples, warnings, "group_delay_samples"),
            ),
            (
                "delay_share_of_period",
                jnum(self.delay_share_of_period, warnings, "delay_share_of_period"),
            ),
            ("h_mag", jnum(self.h_mag, warnings, "h_mag")),
            (
                "loop_gain_target",
                jnum(self.loop_gain_target, warnings, "loop_gain_target"),
            ),
            ("loss_ratio", jnum(self.loss_ratio, warnings, "loss_ratio")),
        ])
    }
}

struct ArcoAudit {
    freq_hz: f64,
    pitch_error_cents: f64,
    attack_ms: f64,
    bridge_force_slope: f64,
    pressure_slope: f64,
    band_pct: [f64; 5],
    centroid_hz: f64,
    rms_pa: f64,
    peak_pa: f64,
    crest_db: f64,
    slips_per_period: f64,
    stick_fraction: f64,
}

impl ArcoAudit {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("freq_hz", jnum(self.freq_hz, warnings, "freq_hz")),
            (
                "pitch_error_cents",
                jnum(self.pitch_error_cents, warnings, "pitch_error_cents"),
            ),
            ("attack_ms", jnum(self.attack_ms, warnings, "attack_ms")),
            (
                "bridge_force_slope",
                jnum(self.bridge_force_slope, warnings, "bridge_force_slope"),
            ),
            (
                "pressure_slope",
                jnum(self.pressure_slope, warnings, "pressure_slope"),
            ),
            (
                "band_energy_pct",
                jnums(&self.band_pct, warnings, "band_energy_pct"),
            ),
            (
                "spectral_centroid_hz",
                jnum(self.centroid_hz, warnings, "spectral_centroid_hz"),
            ),
            ("rms_pa", jnum(self.rms_pa, warnings, "rms_pa")),
            ("peak_pa", jnum(self.peak_pa, warnings, "peak_pa")),
            ("crest_db", jnum(self.crest_db, warnings, "crest_db")),
            (
                "slips_per_period",
                jnum(self.slips_per_period, warnings, "slips_per_period"),
            ),
            (
                "stick_fraction",
                jnum(self.stick_fraction, warnings, "stick_fraction"),
            ),
        ])
    }
}

struct PizzAudit {
    freq_hz: f64,
    pitch_error_cents: f64,
    rms_pa: f64,
    peak_pa: f64,
    band_pct: [f64; 5],
    centroid_hz: f64,
}

impl PizzAudit {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("freq_hz", jnum(self.freq_hz, warnings, "freq_hz")),
            (
                "pitch_error_cents",
                jnum(self.pitch_error_cents, warnings, "pitch_error_cents"),
            ),
            ("rms_pa", jnum(self.rms_pa, warnings, "rms_pa")),
            ("peak_pa", jnum(self.peak_pa, warnings, "peak_pa")),
            (
                "band_energy_pct",
                jnums(&self.band_pct, warnings, "band_energy_pct"),
            ),
            (
                "spectral_centroid_hz",
                jnum(self.centroid_hz, warnings, "spectral_centroid_hz"),
            ),
        ])
    }
}

struct ShiftAudit {
    shift: i32,
    target_hz: f64,
    loss: LossAudit,
    arco: ArcoAudit,
    pizz: PizzAudit,
}

impl ShiftAudit {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("shift", J::Num(self.shift as f64)),
            ("target_hz", jnum(self.target_hz, warnings, "target_hz")),
            ("loss", self.loss.to_json(warnings)),
            ("arco", self.arco.to_json(warnings)),
            ("pizz", self.pizz.to_json(warnings)),
        ])
    }
}

struct StringAudit {
    string: usize,
    open_hz: f64,
    z_string: f64,
    shifts: Vec<ShiftAudit>,
}

impl StringAudit {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("string", J::Num(self.string as f64)),
            ("open_hz", jnum(self.open_hz, warnings, "open_hz")),
            ("z_string", jnum(self.z_string, warnings, "z_string")),
            (
                "shifts",
                J::Arr(self.shifts.iter().map(|s| s.to_json(warnings)).collect()),
            ),
        ])
    }
}

fn cents_error(measured: f64, target: f64) -> f64 {
    if measured > 0.0 && target > 0.0 {
        1200.0 * (measured / target).log2()
    } else {
        f64::NAN
    }
}

/// Оставить звучать только одну струну: остальные приглушены.
///
/// Без этого соседние открытые струны раскачиваются через общую подставку и
/// дают биения огибающей. На замере это выглядит как «медленная атака»
/// (750 мс на открытой D3) и как уехавший строй щипка — артефакт измерения,
/// а не модели. Для изолированного замера струны это законно: живой музыкант
/// тоже глушит соседние, когда играет одну.
fn isolate_string(inst: &mut Instrument, string_index: usize) {
    for i in 0..inst.n_strings() {
        inst.set_string_damper(
            i,
            if i == string_index {
                0.0
            } else {
                ISOLATION_DAMPER
            },
        );
    }
}

fn audit_loss(s: &orch_core::image::StringImage, fs: f64, target_hz: f64) -> LossAudit {
    let taps = match s.loss_taps_for(fs) {
        Ok(t) => t,
        Err(_) => {
            return LossAudit {
                n_taps: 0,
                group_delay_samples: f64::NAN,
                delay_share_of_period: f64::NAN,
                h_mag: f64::NAN,
                loop_gain_target: f64::NAN,
                loss_ratio: f64::NAN,
            }
        }
    };
    let n_taps = taps.len();
    if n_taps == 0 {
        return LossAudit {
            n_taps: 0,
            group_delay_samples: f64::NAN,
            delay_share_of_period: f64::NAN,
            h_mag: f64::NAN,
            loop_gain_target: f64::NAN,
            loss_ratio: f64::NAN,
        };
    }
    // Групповая задержка: у симметричного линейно-фазового КИХ она ровно (N-1)/2.
    let group_delay = match LoopLoss::from_taps(&taps) {
        Ok(loss) => loss.delay,
        Err(_) => (n_taps - 1) as f64 / 2.0,
    };
    let period = fs / target_hz;
    let delay_share = group_delay / period;

    // АЧХ на целевой частоте: прямой расчёт по коэффициентам.
    let omega = 2.0 * std::f64::consts::PI * target_hz / fs;
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for (k, tap) in taps.iter().enumerate() {
        let phase = omega * k as f64;
        re += tap * phase.cos();
        im -= tap * phase.sin();
    }
    let h_mag = (re * re + im * im).sqrt();

    // Цель фильтра — та кривая, под которую он проектировался, то есть с
    // основным тоном ОТКРЫТОЙ струны: set_string_frequency фильтр не
    // перекомпилирует, и АЧХ на прижатой ноте сравнивается именно с этой целью.
    let loop_gain_target = compile::loop_gain(
        target_hz,
        s.f0,
        s.damp_air,
        s.damp_int,
        s.q_floor,
    );
    let loss_ratio = (1.0 - h_mag) / (1.0 - loop_gain_target).max(1e-12);

    LossAudit {
        n_taps,
        group_delay_samples: group_delay,
        delay_share_of_period: delay_share,
        h_mag,
        loop_gain_target,
        loss_ratio,
    }
}

/// Один арко-прогон: инструмент целиком плюс параллельный одиночный волновод
/// для статистики контакта (срывы/прилипание — из `BowedWaveguide::tick`).
fn measure_arco(
    inst: &mut Instrument,
    img: &InstrumentImage,
    fs: f64,
    hair_width: f64,
    tap_cache: &[Vec<f64>],
    string_index: usize,
    target_hz: f64,
    beta: f64,
    warnings: &mut Vec<String>,
) -> ArcoAudit {
    inst.reset();
    isolate_string(inst, string_index);
    if let Err(e) = inst.set_string_frequency(string_index, target_hz) {
        push_warning(
            warnings,
            format!("set_string_frequency_{string_index}_{target_hz:.1}: {e}"),
        );
    }
    inst.set_string_position(string_index, beta);

    let z = inst.string_impedance(string_index);
    let force = force_in_band(z, BOW_SPEED, beta, 0.5);
    let n = (1.5 * fs).round() as usize;
    let n_strings = inst.n_strings();
    let mut gestures = vec![StringGesture::default(); n_strings];
    let mut ride = BowRide::new(fs, 0.02, 0.10);
    ride.start(force, BOW_SPEED);

    // Параллельный волновод: та же потеря, та же позиция, та же лента волоса.
    let s = &img.strings[string_index];
    let wave_speed = (s.tension / s.mu).sqrt();
    let bridge = Bridge {
        admittance: inst.bridge_admittance(),
    };
    let rosin = Rosin::default();
    let mut contact_wg = BowedWaveguide::new(fs, target_hz, z, beta, &tap_cache[string_index], None)
        .ok()
        .map(|mut wg| {
            wg.set_hair_width(hair_width, wave_speed);
            wg
        });

    let mut pressure = Vec::with_capacity(n);
    let mut bridge_force = Vec::with_capacity(n);
    let start = n / 2; // стационарный участок: последние 0.75 с
    let mut stick_samples = 0usize;
    let mut slip_onsets = 0usize;
    let mut prev_sticking = false;
    for i in 0..n {
        gestures[string_index] = ride.tick();
        let p = inst.tick(&gestures);
        pressure.push(p);
        bridge_force.push(inst.bridge_force());
        if let Some(wg) = contact_wg.as_mut() {
            let gesture = gestures[string_index];
            let (_, contact) = wg.tick(
                BowState {
                    force: gesture.force,
                    velocity: gesture.velocity,
                },
                &rosin,
                &bridge,
                0.0,
            );
            if i >= start {
                if contact.sticking {
                    stick_samples += 1;
                } else if prev_sticking {
                    slip_onsets += 1;
                }
            }
            prev_sticking = contact.sticking;
        }
    }

    let stat_samples = n - start;
    let stationary = &pressure[start..];
    // Частоту меряем по СИЛЕ на подставке, а не по давлению: давление в дальнем
    // поле несёт горб корпуса (у виолончели 1673 Гц), и автокорреляция давления
    // на высоких нотах ловит моду корпуса вместо основного тона струны.
    let force_stat = &bridge_force[start..];
    let measured = estimate_f0(force_stat, fs, target_hz, 0.15)
        .map(|(f, _)| f)
        .unwrap_or(f64::NAN);
    let pitch_error = cents_error(measured, target_hz);
    let freq_for_harmonics = if measured.is_finite() { measured } else { target_hz };

    let steady_samples = (0.5 * fs).round() as usize;
    let steady_from = n.saturating_sub(steady_samples.max(1));
    let steady_rms = rms(&pressure[steady_from..]);
    let attack = attack_time_ms(&pressure, fs, steady_rms, 10.0);
    if attack.is_nan() {
        push_warning(
            warnings,
            format!("attack_ms_not_reached_string{string_index}_shift_measured"),
        );
    }

    let force_stat = &bridge_force[start..];
    let pressure_slope = harmonic_slope(stationary, fs, freq_for_harmonics);
    let bridge_force_slope = harmonic_slope(force_stat, fs, freq_for_harmonics);
    let stats = signal_stats(&pressure, fs, stationary);
    let slips_per_period = if stat_samples > 0 && target_hz > 0.0 {
        let seconds = stat_samples as f64 / fs;
        slip_onsets as f64 / (seconds * target_hz)
    } else {
        f64::NAN
    };
    let stick_fraction = if stat_samples > 0 {
        stick_samples as f64 / stat_samples as f64
    } else {
        f64::NAN
    };

    ArcoAudit {
        freq_hz: measured,
        pitch_error_cents: pitch_error,
        attack_ms: attack,
        bridge_force_slope,
        pressure_slope,
        band_pct: stats.band_pct,
        centroid_hz: stats.centroid_hz,
        rms_pa: stats.rms_pa,
        peak_pa: stats.peak_pa,
        crest_db: stats.crest_db,
        slips_per_period,
        stick_fraction,
    }
}

fn measure_pizz(
    inst: &mut Instrument,
    fs: f64,
    string_index: usize,
    target_hz: f64,
    beta: f64,
) -> PizzAudit {
    inst.reset();
    isolate_string(inst, string_index);
    let _ = inst.set_string_frequency(string_index, target_hz);
    inst.pluck(string_index, beta, 0.7);
    let n = (2.0 * fs).round() as usize;
    let n_strings = inst.n_strings();
    let gestures = vec![StringGesture::default(); n_strings];
    let mut pressure = Vec::with_capacity(n);
    let mut bridge_force = Vec::with_capacity(n);
    for _ in 0..n {
        pressure.push(inst.tick(&gestures));
        bridge_force.push(inst.bridge_force());
    }

    let f_lo = (0.10 * fs) as usize;
    let f_hi = (1.30 * fs) as usize;
    // Основной тон — по силе на подставке (см. комментарий в measure_arco):
    // давление окрашено горбом корпуса и для строя не годится.
    let measured = if f_hi <= bridge_force.len() && f_hi > f_lo + 128 {
        estimate_f0(&bridge_force[f_lo..f_hi], fs, target_hz, 0.15)
            .map(|(f, _)| f)
            .unwrap_or(f64::NAN)
    } else {
        f64::NAN
    };
    let s_lo = (0.05 * fs) as usize;
    let s_hi = (1.05 * fs).min(pressure.len() as f64) as usize;
    let spectrum_slice = if s_hi > s_lo + 128 {
        &pressure[s_lo..s_hi]
    } else {
        &pressure[..]
    };
    let stats = signal_stats(&pressure, fs, spectrum_slice);
    PizzAudit {
        freq_hz: measured,
        pitch_error_cents: cents_error(measured, target_hz),
        rms_pa: stats.rms_pa,
        peak_pa: stats.peak_pa,
        band_pct: stats.band_pct,
        centroid_hz: stats.centroid_hz,
    }
}

fn compute_string_audit(
    img: &InstrumentImage,
    fs: f64,
    hair_width: f64,
    warnings: &mut Vec<String>,
) -> Result<Vec<StringAudit>, String> {
    let mut inst = Instrument::from_image_at_with_hair(img, fs, Rosin::default(), hair_width)
        .map_err(|e| e.to_string())?;
    let mut tap_cache: Vec<Vec<f64>> = Vec::with_capacity(img.strings.len());
    for (i, s) in img.strings.iter().enumerate() {
        match s.loss_taps_for(fs) {
            Ok(t) => tap_cache.push(t),
            Err(e) => {
                push_warning(warnings, format!("loss_taps_for_string{i}: {e}"));
                tap_cache.push(Vec::new());
            }
        }
    }

    let mut out = Vec::with_capacity(img.strings.len());
    for (i, s) in img.strings.iter().enumerate() {
        let beta = s.beta.clamp(0.01, 0.45);
        let mut shifts = Vec::with_capacity(SHIFTS.len());
        for shift in SHIFTS.iter() {
            let target_hz = s.f0 * 2f64.powf(*shift as f64 / 12.0);
            let loss = audit_loss(s, fs, target_hz);
            if !loss.loss_ratio.is_finite() {
                push_warning(
                    warnings,
                    format!("loss_audit_unavailable_string{i}_shift{shift}"),
                );
            }
            let arco = measure_arco(
                &mut inst,
                img,
                fs,
                hair_width,
                &tap_cache,
                i,
                target_hz,
                beta,
                warnings,
            );
            let pizz = measure_pizz(&mut inst, fs, i, target_hz, beta);
            shifts.push(ShiftAudit {
                shift: *shift,
                target_hz,
                loss,
                arco,
                pizz,
            });
        }
        out.push(StringAudit {
            string: i,
            open_hz: s.f0,
            z_string: s.z(),
            shifts,
        });
    }
    Ok(out)
}

// ─────────────────────────────────────────────────────────────────────────────
// SCHELLENG SCAN
// ─────────────────────────────────────────────────────────────────────────────

struct SchellengRow {
    beta: f64,
    k: f64,
    force_n: f64,
    crest: f64,
    ripple: f64,
    decay_ratio: f64,
    f0_ratio: f64,
    subharmonic_ratio: f64,
    stable: bool,
}

impl SchellengRow {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        let _ = warnings;
        jobj(vec![
            ("beta", jnum_quiet(self.beta)),
            ("k", jnum_quiet(self.k)),
            ("force_n", jnum_quiet(self.force_n)),
            ("crest", jnum_quiet(self.crest)),
            ("ripple", jnum_quiet(self.ripple)),
            ("decay_ratio", jnum_quiet(self.decay_ratio)),
            ("f0_ratio", jnum_quiet(self.f0_ratio)),
            ("subharmonic_ratio", jnum_quiet(self.subharmonic_ratio)),
            ("stable", J::Bool(self.stable)),
        ])
    }
}

struct Recommendation {
    k_min: f64,
    e_min: f64,
    k_max: f64,
    e_max: f64,
    r2_min: f64,
    r2_max: f64,
    n_points: usize,
}

impl Recommendation {
    fn empty() -> Self {
        Self {
            k_min: f64::NAN,
            e_min: f64::NAN,
            k_max: f64::NAN,
            e_max: f64::NAN,
            r2_min: f64::NAN,
            r2_max: f64::NAN,
            n_points: 0,
        }
    }

    fn to_json(&self, _warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("k_min", jnum_quiet(self.k_min)),
            ("e_min", jnum_quiet(self.e_min)),
            ("k_max", jnum_quiet(self.k_max)),
            ("e_max", jnum_quiet(self.e_max)),
            ("r2_min", jnum_quiet(self.r2_min)),
            ("r2_max", jnum_quiet(self.r2_max)),
            ("n_points", J::Num(self.n_points as f64)),
        ])
    }
}

struct SchellengString {
    string: usize,
    open_hz: f64,
    z_string: f64,
    rows: Vec<SchellengRow>,
    recommendation: Recommendation,
}

impl SchellengString {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("string", J::Num(self.string as f64)),
            ("open_hz", jnum(self.open_hz, warnings, "open_hz")),
            ("z_string", jnum(self.z_string, warnings, "z_string")),
            (
                "rows",
                J::Arr(self.rows.iter().map(|r| r.to_json(warnings)).collect()),
            ),
            ("recommendation", self.recommendation.to_json(warnings)),
        ])
    }
}

struct SchellengScan {
    v_bow: f64,
    duration_s: f64,
    beta_grid: Vec<f64>,
    k_grid: Vec<f64>,
    strings: Vec<SchellengString>,
}

impl SchellengScan {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("v_bow", J::Num(self.v_bow)),
            ("duration_s", J::Num(self.duration_s)),
            (
                "beta_grid",
                J::Arr(self.beta_grid.iter().map(|v| J::Num(*v)).collect()),
            ),
            (
                "k_grid",
                J::Arr(self.k_grid.iter().map(|v| J::Num(*v)).collect()),
            ),
            (
                "strings",
                J::Arr(self.strings.iter().map(|s| s.to_json(warnings)).collect()),
            ),
        ])
    }
}

/// Клин Шелленга меряется ТОЧЕЧНЫМ смычком (ширина 0), как в docs/DECISIONS #11.
///
/// Конечная лента волоса размазывает угол Гельмгольца и расширяет клин — это
/// полезно для звука, но делает границу режима зависимой от ширины ленты, и
/// измеренная по ней степенная подгонка перестаёт быть свойством струны.
/// Поэтому клин — точечный, а полоса (hair_width) применяется к arco/pizz/
/// фразам и аккорду.
fn schelleng_scan_hair() -> f64 {
    0.0
}

/// Метрики одного прогона (beta, k) по силе на подставке.
///
/// `stick_fraction` — доля времени, когда контакт смычка прилип, на
/// установившемся участке. Это ГЛАВНЫЙ критерий режима, ровно тот, которым
/// диаграмма Шелленга измерена в docs/DECISIONS #11: у чистого Гельмгольца
/// прилипание равно кинематическому `1 - beta`. Огибающая силы и энергия на
/// субгармонике — страховка: полностью залипшая струна даёт ровную силу
/// (прилипание -> 1, ф0-доля -> 0), а рваные срывы дают субгармонику.
fn measure_schelleng_row(
    force: &[f64],
    fs: f64,
    target_hz: f64,
    beta: f64,
    k: f64,
    force_n: f64,
    stick_fraction: f64,
) -> SchellengRow {
    let n = force.len();
    // Установившийся хвост прогона: последние 0.35 с из 1.2 с. Захват
    // Гельмгольца у басовой струны занимает сотни миллисекунд (docs #8/#11),
    // поэтому начало окна анализа — после 0.85 с.
    let start = ((0.85 * fs).round() as usize).min(n.saturating_sub(16));
    let stat = &force[start..];
    let stat_peak = peak_abs(stat);
    let stat_rms = rms(stat);

    if !stat_rms.is_finite() || stat_peak <= 1e-12 || stat.len() < 64 {
        return SchellengRow {
            beta,
            k,
            force_n,
            crest: f64::NAN,
            ripple: f64::NAN,
            decay_ratio: f64::NAN,
            f0_ratio: f64::NAN,
            subharmonic_ratio: f64::NAN,
            stable: false,
        };
    }

    let crest = stat_peak / stat_rms;

    // Огибающая: RMS по окнам не короче ДВУХ периодов струны.
    // На контрабасе E1 период 24 мс, и окно 10 мс короче периода: RMS скачет
    // от фазы к фазе, «пульсация» выходит 1.2 при идеально ровной огибающей.
    let w_ms = (2000.0 / target_hz.max(1e-9)).max(10.0);
    let w = ((w_ms * 0.001 * fs).round() as usize).max(1);
    let mut win_rms: Vec<f64> = Vec::new();
    let mut i = 0usize;
    while (i + 1) * w <= stat.len() {
        win_rms.push(rms(&stat[i * w..(i + 1) * w]));
        i += 1;
    }
    let (mut win_max, mut win_min, mut win_sum) = (0.0f64, f64::INFINITY, 0.0f64);
    for v in win_rms.iter() {
        win_max = win_max.max(*v);
        win_min = win_min.min(*v);
        win_sum += *v;
    }
    let win_mean = if win_rms.is_empty() {
        f64::NAN
    } else {
        win_sum / win_rms.len() as f64
    };
    let ripple = if win_mean > 0.0 {
        (win_max - win_min) / win_mean
    } else {
        f64::NAN
    };
    let rel_floor = if win_max > 0.0 { win_min / win_max } else { 0.0 };

    // Затухание: вторая половина стационарного участка к первой.
    let half = stat.len() / 2;
    let first_rms = rms(&stat[..half.max(1)]);
    let second_rms = rms(&stat[half..]);
    let decay_ratio = if first_rms > 0.0 {
        second_rms / first_rms
    } else {
        f64::NAN
    };

    // Частота основного тона по силе: у устойчивого Гельмгольца она равна цели.
    // Окно широкое: режим может съехать, и это как раз надо увидеть.
    let (f_est, periodicity) = match estimate_f0(stat, fs, target_hz, 0.30) {
        Some((f, r)) => (Some(f), r),
        None => (None, f64::NAN),
    };
    let f0_ratio = match f_est {
        Some(f) if target_hz > 0.0 => f / target_hz,
        _ => f64::NAN,
    };

    // Спектр: доля первой гармоники и энергия на половине частоты.
    let (sw, wsum) = windowed(stat);
    let nfft = next_pow2(sw.len().max(2));
    let power = power_of_windowed(&sw, nfft);
    let spec = spectrum_stats(&power, fs);
    let p_f0 = band_bin_power(
        &power,
        fs,
        target_hz * 0.96,
        target_hz * 1.04,
    );
    let f0_share = if spec.power_all > 0.0 {
        p_f0 / spec.power_all
    } else {
        0.0
    };
    let half_target = target_hz / 2.0;
    let sub_amp = tone_amp(&sw, wsum, fs, half_target);
    let f0_amp = tone_amp(&sw, wsum, fs, target_hz);
    let subharmonic_ratio = if f0_amp > 0.0 {
        (sub_amp / f0_amp).powi(2)
    } else {
        f64::NAN
    };

    let finite = crest.is_finite()
        && ripple.is_finite()
        && decay_ratio.is_finite()
        && f0_ratio.is_finite()
        && subharmonic_ratio.is_finite()
        && periodicity.is_finite()
        && stick_fraction.is_finite();
    let stable = finite
        && crest <= STABLE_CREST_MAX
        && ripple <= STABLE_RIPPLE_MAX
        && rel_floor >= STABLE_REL_RMS_MIN
        && (f0_ratio - 1.0).abs() <= STABLE_F0_TOL
        && subharmonic_ratio < STABLE_SUBHARMONIC_MAX
        && f0_share >= STABLE_F0_SHARE_MIN
        && decay_ratio >= STABLE_DECAY_MIN
        // Сила обязана быть ПЕРИОДИЧНОЙ: у срывного шума и у полностью
        // залипшей струны автокорреляция на периоде низкая.
        && periodicity >= STABLE_PERIODICITY_MIN
        // Кинематика Гельмгольца: прилипание равно 1 − beta (docs/DECISIONS #11).
        // Ниже клина струна больше скользит (прилипание меньше), выше —
        // залипает совсем (прилипание стремится к 1).
        && stick_fraction <= 1.0 - beta + STABLE_STICK_PLUS
        && stick_fraction >= 1.0 - beta - STABLE_STICK_MINUS;


    SchellengRow {
        beta,
        k,
        force_n,
        crest,
        ripple,
        decay_ratio,
        f0_ratio,
        subharmonic_ratio,
        stable,
    }
}

/// МНК по логарифмам для модели `F = k * beta^e`. Возвращает (k, e, r2).
fn fit_power_law(points: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let pts: Vec<(f64, f64)> = points
        .iter()
        .filter(|(b, f)| *b > 0.0 && *f > 0.0 && b.is_finite() && f.is_finite())
        .map(|(b, f)| (b.ln(), f.ln()))
        .collect();
    if pts.len() < 2 {
        return None;
    }
    let n = pts.len() as f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    for (x, y) in pts.iter() {
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        return None;
    }
    let e = (n * sxy - sx * sy) / denom;
    let intercept = (sy - e * sx) / n;
    let mean_y = sy / n;
    let mut ss_res = 0.0f64;
    let mut ss_tot = 0.0f64;
    for (x, y) in pts.iter() {
        let pred = intercept + e * x;
        ss_res += (y - pred) * (y - pred);
        ss_tot += (y - mean_y) * (y - mean_y);
    }
    let r2 = if ss_tot > 1e-12 {
        1.0 - ss_res / ss_tot
    } else {
        1.0
    };
    Some((intercept.exp(), e, r2))
}

fn compute_schelleng(
    img: &InstrumentImage,
    fs: f64,
    _hair_width: f64,
    warnings: &mut Vec<String>,
) -> Result<SchellengScan, String> {
    // Клин меряется точечным смычком, поэтому ширина ленты из CLI здесь не
    // используется: см. комментарий к `schelleng_scan_hair`.
    let body = ModalBody::new(&img.body.below_nyquist(fs), fs).map_err(|e| e.to_string())?;
    let admittance = body.admittance();
    let rosin = Rosin::default();

    // Крайние струны: самая низкая и самая высокая по открытой ноте.
    let mut order: Vec<usize> = (0..img.strings.len()).collect();
    order.sort_by(|a, b| {
        img.strings[*a]
            .f0
            .partial_cmp(&img.strings[*b].f0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut scan_indices: Vec<usize> = Vec::new();
    if let Some(&low) = order.first() {
        scan_indices.push(low);
    }
    if let Some(&high) = order.last() {
        if high != order.first().copied().unwrap_or(usize::MAX) {
            scan_indices.push(high);
        }
    }

    let mut strings = Vec::with_capacity(scan_indices.len());
    for &idx in scan_indices.iter() {
        let s = &img.strings[idx];
        let z = s.z();
        let wave_speed = (s.tension / s.mu).sqrt();
        let taps = match s.loss_taps_for(fs) {
            Ok(t) => t,
            Err(e) => {
                push_warning(warnings, format!("schelleng_loss_taps_string{idx}: {e}"));
                Vec::new()
            }
        };
        let n_samples = (SCHELLENG_DURATION * fs).round() as usize;
        let mut rows = Vec::with_capacity(BETA_GRID.len() * K_GRID.len());
        let mut bridge_force = vec![0.0f64; n_samples];

        for &beta in BETA_GRID.iter() {
            let mut wg = match BowedWaveguide::new(fs, s.f0, z, beta, &taps, None) {
                Ok(wg) => wg,
                Err(e) => {
                    push_warning(warnings, format!("schelleng_waveguide_string{idx}: {e}"));
                    for &k in K_GRID.iter() {
                        rows.push(SchellengRow {
                            beta,
                            k,
                            force_n: k * z * SCHELLENG_V * beta.powf(-1.75),
                            crest: f64::NAN,
                            ripple: f64::NAN,
                            decay_ratio: f64::NAN,
                            f0_ratio: f64::NAN,
                            subharmonic_ratio: f64::NAN,
                            stable: false,
                        });
                    }
                    continue;
                }
            };
            wg.set_hair_width(schelleng_scan_hair(), wave_speed);
            let bridge = Bridge { admittance };
            for &k in K_GRID.iter() {
                let force_n = k * z * SCHELLENG_V * beta.powf(-1.75);
                wg.reset();
                let mut ride = BowRide::new(fs, 0.05, 0.05);
                ride.start(force_n, SCHELLENG_V);
                let stat_start = ((0.85 * fs).round() as usize).min(n_samples.saturating_sub(16));
                let mut stick_samples = 0usize;
                let mut stat_samples = 0usize;
                for (i, slot) in bridge_force.iter_mut().enumerate() {
                    let g = ride.tick();
                    let (f_bridge, contact) = wg.tick(
                        BowState {
                            force: g.force,
                            velocity: g.velocity,
                        },
                        &rosin,
                        &bridge,
                        0.0,
                    );
                    *slot = f_bridge;
                    if i >= stat_start {
                        stat_samples += 1;
                        if contact.sticking {
                            stick_samples += 1;
                        }
                    }
                }
                let stick_fraction = if stat_samples > 0 {
                    stick_samples as f64 / stat_samples as f64
                } else {
                    f64::NAN
                };
                rows.push(measure_schelleng_row(
                    &bridge_force,
                    fs,
                    s.f0,
                    beta,
                    k,
                    force_n,
                    stick_fraction,
                ));
            }
        }

        // Границы устойчивой зоны по каждой beta: крайние k самого длинного
        // непрерывного участка stable.
        let mut min_points: Vec<(f64, f64)> = Vec::new();
        let mut max_points: Vec<(f64, f64)> = Vec::new();
        for &beta in BETA_GRID.iter() {
            let idxs: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter(|(_, r)| (r.beta - beta).abs() < 1e-12)
                .map(|(i, _)| i)
                .collect();
            let mut best_run: Option<(usize, usize)> = None;
            let mut run_start: Option<usize> = None;
            for (pos, &row_idx) in idxs.iter().enumerate() {
                if rows[row_idx].stable {
                    if run_start.is_none() {
                        run_start = Some(pos);
                    }
                } else if let Some(start) = run_start.take() {
                    if best_run.map_or(true, |(a, b)| pos - start > b - a) {
                        best_run = Some((start, pos - 1));
                    }
                }
            }
            if let Some(start) = run_start {
                if best_run.map_or(true, |(a, b)| idxs.len() - start > b - a) {
                    best_run = Some((start, idxs.len() - 1));
                }
            }
            if let Some((lo_pos, hi_pos)) = best_run.filter(|(lo, hi)| hi > lo) {
                // Граница зоны лежит МЕЖДУ соседними узлами сетки, поэтому
                // берём геометрическую середину сил: так подгонка видит
                // настоящий край клина, а не шаг сетки.
                let f_lo = rows[idxs[lo_pos]].force_n;
                let f_hi = rows[idxs[hi_pos]].force_n;
                let min_bound = if lo_pos > 0 {
                    (rows[idxs[lo_pos - 1]].force_n * f_lo).sqrt()
                } else {
                    f_lo
                };
                let max_bound = if hi_pos + 1 < idxs.len() {
                    (f_hi * rows[idxs[hi_pos + 1]].force_n).sqrt()
                } else {
                    f_hi
                };
                min_points.push((beta, min_bound));
                max_points.push((beta, max_bound));
            }
        }

        let mut recommendation = Recommendation::empty();
        recommendation.n_points = min_points.len() + max_points.len();
        if let Some((k_min, e_min, r2_min)) = fit_power_law(&min_points) {
            if e_min.abs() <= 4.5 {
                recommendation.k_min = k_min;
                recommendation.e_min = e_min;
                recommendation.r2_min = r2_min;
            }
        }
        if let Some((k_max, e_max, r2_max)) = fit_power_law(&max_points) {
            if e_max.abs() <= 4.5 {
                recommendation.k_max = k_max;
                recommendation.e_max = e_max;
                recommendation.r2_max = r2_max;
            }
        }
        if min_points.len() < 2 || max_points.len() < 2 {
            push_warning(
                warnings,
                format!("schelleng_recommendation_unavailable_string{idx}"),
            );
        }
        strings.push(SchellengString {
            string: idx,
            open_hz: s.f0,
            z_string: z,
            rows,
            recommendation,
        });
    }

    Ok(SchellengScan {
        v_bow: SCHELLENG_V,
        duration_s: SCHELLENG_DURATION,
        beta_grid: BETA_GRID.to_vec(),
        k_grid: K_GRID.to_vec(),
        strings,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// PHRASES
// ─────────────────────────────────────────────────────────────────────────────

struct NoteInfo {
    index: usize,
    kind: &'static str,
    hz: f64,
    rms_pa: f64,
    peak_pa: f64,
    attack_ms: f64,
    steady_rms_pa: f64,
}

impl NoteInfo {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("index", J::Num(self.index as f64)),
            ("kind", jstr(self.kind)),
            ("hz", jnum(self.hz, warnings, "hz")),
            ("rms_pa", jnum(self.rms_pa, warnings, "rms_pa")),
            ("peak_pa", jnum(self.peak_pa, warnings, "peak_pa")),
            ("attack_ms", jnum(self.attack_ms, warnings, "attack_ms")),
            (
                "steady_rms_pa",
                jnum(self.steady_rms_pa, warnings, "steady_rms_pa"),
            ),
        ])
    }
}

struct FastDetache {
    register: [f64; 2],
    notes: Vec<NoteInfo>,
    rms_steady_pa: f64,
    short_to_steady_db: f64,
    loudness_spread_db: f64,
    attack_ms_short: f64,
}

impl FastDetache {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        let durations = jobj(vec![
            ("sixteenth", J::Num(DETACHE_SIXTEENTH_S)),
            ("eighth", J::Num(DETACHE_EIGHTH_S)),
            ("quarter", J::Num(DETACHE_QUARTER_S)),
        ]);
        jobj(vec![
            ("bpm", J::Num(DETACHE_BPM)),
            (
                "register_hz",
                J::Arr(vec![J::Num(self.register[0]), J::Num(self.register[1])]),
            ),
            ("note_durations_s", durations),
            (
                "notes",
                J::Arr(self.notes.iter().map(|n| n.to_json(warnings)).collect()),
            ),
            (
                "rms_steady_pa",
                jnum(self.rms_steady_pa, warnings, "rms_steady_pa"),
            ),
            (
                "short_to_steady_db",
                jnum(self.short_to_steady_db, warnings, "short_to_steady_db"),
            ),
            (
                "loudness_spread_db",
                jnum(self.loudness_spread_db, warnings, "loudness_spread_db"),
            ),
            (
                "attack_ms_short",
                jnum(self.attack_ms_short, warnings, "attack_ms_short"),
            ),
        ])
    }
}

struct ChordHeadroom {
    strings_used: usize,
    max_pa: f64,
    peak_dbfs: f64,
    recommended_output_scale: f64,
}

impl ChordHeadroom {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        let params = jobj(vec![
            ("velocity", J::Num(CHORD_VELOCITY)),
            ("beta", J::Num(CHORD_BETA)),
            ("rosin_grip", J::Num(CHORD_GRIP)),
            ("body_damping", J::Num(CHORD_DAMPING)),
            ("strings", J::Num(self.strings_used as f64)),
        ]);
        jobj(vec![
            ("params", params),
            ("max_pa", jnum(self.max_pa, warnings, "max_pa")),
            ("peak_dbfs", jnum(self.peak_dbfs, warnings, "peak_dbfs")),
            ("output_scale", J::Num(OUTPUT_SCALE)),
            (
                "recommended_output_scale",
                jnum(self.recommended_output_scale, warnings, "recommended_output_scale"),
            ),
            ("target_dbfs", J::Num(TARGET_DBFS)),
        ])
    }
}

struct ReleaseTail {
    residual_peak_pa: [f64; 3],
    residual_rms_pa: [f64; 3],
    dbfs_peak: [f64; 3],
    dbfs_rms: [f64; 3],
}

impl ReleaseTail {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            ("damper", J::Num(RELEASE_DAMPER)),
            (
                "silence_s",
                J::Arr(RELEASE_SILENCE.iter().map(|v| J::Num(*v)).collect()),
            ),
            (
                "residual_peak_pa",
                jnums(&self.residual_peak_pa, warnings, "residual_peak_pa"),
            ),
            (
                "residual_rms_pa",
                jnums(&self.residual_rms_pa, warnings, "residual_rms_pa"),
            ),
            (
                "dbfs_peak",
                jnums(&self.dbfs_peak, warnings, "dbfs_peak"),
            ),
            ("dbfs_rms", jnums(&self.dbfs_rms, warnings, "dbfs_rms")),
        ])
    }
}

struct PhraseSuite {
    fast_detache: Option<FastDetache>,
    chord: Option<ChordHeadroom>,
    release: Option<ReleaseTail>,
}

impl PhraseSuite {
    fn to_json(&self, warnings: &mut Vec<String>) -> J {
        jobj(vec![
            (
                "fast_detache_140bpm",
                self.fast_detache
                    .as_ref()
                    .map_or(J::Null, |v| v.to_json(warnings)),
            ),
            (
                "chord_fortissimo_headroom",
                self.chord.as_ref().map_or(J::Null, |v| v.to_json(warnings)),
            ),
            (
                "release_tail",
                self.release.as_ref().map_or(J::Null, |v| v.to_json(warnings)),
            ),
        ])
    }
}

/// Семейство по самой низкой открытой струне.
///
/// Контракт говорит «< 100 Гц — контрабас», но виолончель C2 = 65.41 Гц тоже
/// ниже сотни, поэтому порог уточнён до 60 Гц: у контрабаса E1 = 41.2 Гц,
/// у виолончели ниже C2 струн нет. Регистры для фразы при этом берутся
/// буквально из контракта.
fn family_is_bass(img: &InstrumentImage) -> bool {
    let lowest = img
        .strings
        .iter()
        .map(|s| s.f0)
        .fold(f64::INFINITY, f64::min);
    lowest < 60.0
}

fn phrase_register(is_bass: bool) -> [f64; 2] {
    if is_bass {
        BASS_REGISTER
    } else {
        CELLO_REGISTER
    }
}

fn phrase_pitches(is_bass: bool) -> &'static [f64; 7] {
    if is_bass {
        &BASS_PITCHES
    } else {
        &CELLO_PITCHES
    }
}

/// Один изолированный арко-отклик: инструмент сбрасывается, струна выбирается
/// по правилу музыканта, лента волоса включена, смычок снимается к концу.
fn render_isolated_note(
    inst: &mut Instrument,
    img: &InstrumentImage,
    fs: f64,
    pitch: f64,
    dur_s: f64,
    bow_speed: f64,
    beta: f64,
    warnings: &mut Vec<String>,
) -> Vec<f64> {
    inst.reset();
    let open: Vec<f64> = img.strings.iter().map(|s| s.f0).collect();
    let fingering = choose_string(&open, pitch);
    let idx = fingering.string;
    isolate_string(inst, idx);
    if let Err(e) = inst.set_string_frequency(idx, fingering.pitch) {
        push_warning(warnings, format!("phrase_set_frequency_{idx}: {e}"));
    }
    inst.set_string_position(idx, beta);
    let z = inst.string_impedance(idx);
    let force = force_in_band(z, bow_speed, beta, 0.5);
    let mut ride = BowRide::new(fs, 0.03, 0.05);
    ride.start(force, bow_speed);
    let n = ((dur_s * fs).round() as usize).max(8);
    let hold = (n as f64 * 0.8) as usize;
    let n_strings = inst.n_strings();
    let mut gestures = vec![StringGesture::default(); n_strings];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if i == hold {
            ride.stop();
        }
        gestures[idx] = ride.tick();
        out.push(inst.tick(&gestures));
    }
    out
}

/// Опорная ДЛИННАЯ нота той же высоты: её стационар — знаменатель short_to_steady.
///
/// Нужна именно своя опора на каждую высоту: корпус инструмента красит разные
/// ноты по-разному (разброс 11 дБ по фразе), и сравнение короткой ноты G3 со
/// стационаром C4 мерило бы не атаку, а тембр корпуса.
fn render_sustained_reference(
    inst: &mut Instrument,
    img: &InstrumentImage,
    fs: f64,
    pitch: f64,
    bow_speed: f64,
    beta: f64,
    warnings: &mut Vec<String>,
) -> Vec<f64> {
    inst.reset();
    let open: Vec<f64> = img.strings.iter().map(|s| s.f0).collect();
    let fingering = choose_string(&open, pitch);
    let idx = fingering.string;
    isolate_string(inst, idx);
    if let Err(e) = inst.set_string_frequency(idx, fingering.pitch) {
        push_warning(warnings, format!("reference_set_frequency_{idx}: {e}"));
    }
    inst.set_string_position(idx, beta);
    let z = inst.string_impedance(idx);
    let force = force_in_band(z, bow_speed, beta, 0.5);
    let mut ride = BowRide::new(fs, 0.03, 0.05);
    ride.start(force, bow_speed);
    let n = (REFERENCE_NOTE_S * fs).round() as usize;
    let n_strings = inst.n_strings();
    let mut gestures = vec![StringGesture::default(); n_strings];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        gestures[idx] = ride.tick();
        out.push(inst.tick(&gestures));
    }
    out
}

fn steady_rms_of_tail(x: &[f64], fs: f64, tail_s: f64) -> f64 {
    let tail = ((tail_s * fs).round() as usize).min(x.len());
    if tail == 0 {
        return rms(x);
    }
    rms(&x[x.len() - tail..])
}

fn compute_fast_detache(
    img: &InstrumentImage,
    fs: f64,
    hair_width: f64,
    warnings: &mut Vec<String>,
) -> Result<FastDetache, String> {
    let is_bass = family_is_bass(img);
    let register = phrase_register(is_bass);
    let pitches = phrase_pitches(is_bass);
    let mut inst = Instrument::from_image_at_with_hair(img, fs, Rosin::default(), hair_width)
        .map_err(|e| e.to_string())?;

    // Опорные ДЛИННЫЕ ноты по каждой высоте фразы: их стационар — база и для
    // short_to_steady, и для attack_ms. Высота обязана совпадать: корпус
    // красит разные ноты по-разному (разброс steady RMS по фразе ~11 дБ), и
    // без своей опоры метрика мерила бы тембр корпуса, а не атаку.
    let mut reference_steady: Vec<(f64, f64)> = Vec::with_capacity(pitches.len());
    for &pitch in pitches.iter() {
        let buffer = render_sustained_reference(
            &mut inst,
            img,
            fs,
            pitch,
            BOW_SPEED,
            DEFAULT_BETA,
            warnings,
        );
        let steady = steady_rms_of_tail(&buffer, fs, STEADY_TAIL_S);
        reference_steady.push((pitch, steady));
    }
    let steady_for = |pitch: f64| -> f64 {
        reference_steady
            .iter()
            .find(|(p, _)| (*p - pitch).abs() < 1e-9)
            .map(|(_, s)| *s)
            .unwrap_or(f64::NAN)
    };

    let mut notes: Vec<NoteInfo> = Vec::with_capacity(DETACHE_SEQ.len());
    let mut short_rms: Vec<f64> = Vec::new();
    let mut short_reference: Vec<f64> = Vec::new();
    let mut short_attacks: Vec<f64> = Vec::new();
    for (index, &(pitch_index, is_short)) in DETACHE_SEQ.iter().enumerate() {
        let kind = if is_short { "sixteenth" } else { "eighth" };
        let duration = if is_short {
            DETACHE_SIXTEENTH_S
        } else {
            DETACHE_EIGHTH_S
        };
        let pitch = pitches[pitch_index];
        let buffer = render_isolated_note(
            &mut inst,
            img,
            fs,
            pitch,
            duration,
            BOW_SPEED,
            DEFAULT_BETA,
            warnings,
        );
        // RMS — по звучащей части: release-хвост (последние 20 %) не входит.
        let sounding_n = (((duration * 0.8) * fs).round() as usize).min(buffer.len());
        let note_rms = rms(&buffer[..sounding_n.max(1)]);
        let note_peak = peak_abs(&buffer);
        let reference = steady_for(pitch);
        // Атака — по огибающей давления относительно стационара опорной ноты.
        let attack = attack_time_ms(&buffer, fs, reference, 10.0);
        if is_short {
            short_rms.push(note_rms);
            short_reference.push(reference);
            if attack.is_finite() {
                short_attacks.push(attack);
            }
        }
        notes.push(NoteInfo {
            index,
            kind,
            hz: pitch,
            rms_pa: note_rms,
            peak_pa: note_peak,
            attack_ms: attack,
            steady_rms_pa: reference,
        });
    }

    // short_to_steady: средняя короткая нота к среднему стационару опорных нот
    // ТЕХ ЖЕ высот.
    let mean_short = if short_rms.is_empty() {
        f64::NAN
    } else {
        short_rms.iter().sum::<f64>() / short_rms.len() as f64
    };
    let rms_steady = if short_reference.is_empty() {
        f64::NAN
    } else {
        short_reference.iter().sum::<f64>() / short_reference.len() as f64
    };
    if !(rms_steady > 0.0) || !rms_steady.is_finite() {
        push_warning(warnings, "detache_reference_silent".to_string());
    }
    let short_to_steady_db = if mean_short > 0.0 && rms_steady > 0.0 {
        db_ratio(mean_short / rms_steady)
    } else {
        f64::NAN
    };
    // Разброс громкости — по стационарам опорных нот (равные длительности),
    // а не по смеси шестнадцатых и восьмых.
    let spread = {
        let max = reference_steady
            .iter()
            .map(|(_, s)| *s)
            .fold(f64::NEG_INFINITY, f64::max);
        let min = reference_steady
            .iter()
            .map(|(_, s)| *s)
            .fold(f64::INFINITY, f64::min);
        if max > 0.0 && min > 0.0 && max.is_finite() && min.is_finite() {
            db_ratio(max / min)
        } else {
            f64::NAN
        }
    };
    let attack_ms_short = if short_attacks.is_empty() {
        f64::NAN
    } else {
        short_attacks.iter().sum::<f64>() / short_attacks.len() as f64
    };
    if short_to_steady_db.is_nan() {
        push_warning(warnings, "short_to_steady_db_unavailable".to_string());
    }
    if attack_ms_short.is_nan() {
        push_warning(warnings, "attack_ms_short_unavailable".to_string());
    }

    Ok(FastDetache {
        register,
        notes,
        rms_steady_pa: rms_steady,
        short_to_steady_db,
        loudness_spread_db: spread,
        attack_ms_short,
    })
}

fn compute_chord(
    img: &InstrumentImage,
    fs: f64,
    hair_width: f64,
    warnings: &mut Vec<String>,
) -> Result<ChordHeadroom, String> {
    let base = Rosin::default();
    let rosin = Rosin {
        mu_s: base.mu_s * CHORD_GRIP,
        mu_d: base.mu_d * CHORD_GRIP,
        v0: base.v0,
    };
    let mut inst = Instrument::from_image_at_with_hair(img, fs, rosin, hair_width)
        .map_err(|e| e.to_string())?;
    inst.set_rosin(rosin);
    inst.set_body_damping(CHORD_DAMPING);

    let n_strings = inst.n_strings();
    let n_used = n_strings.min(4);
    if n_used < 4 {
        push_warning(
            warnings,
            format!("chord_expected_4_strings_got_{n_used}"),
        );
    }
    let mut rides: Vec<BowRide> = (0..n_used).map(|_| BowRide::new(fs, 0.05, 0.05)).collect();
    let mut gestures = vec![StringGesture::default(); n_strings];
    for i in 0..n_used {
        inst.set_string_position(i, CHORD_BETA);
        let z = inst.string_impedance(i);
        let force = force_in_band(z, CHORD_VELOCITY, CHORD_BETA, 0.6);
        rides[i].start(force, CHORD_VELOCITY);
    }
    let n = (CHORD_SECONDS * fs).round() as usize;
    let mut pressure = Vec::with_capacity(n);
    for _ in 0..n {
        for (slot, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
            *slot = ride.tick();
        }
        pressure.push(inst.tick(&gestures));
    }
    let max_pa = peak_abs(&pressure);
    let peak_dbfs = dbfs_pa(max_pa);
    let recommended_output_scale =
        OUTPUT_SCALE * 10f64.powf((TARGET_DBFS - peak_dbfs) / 20.0);
    if !recommended_output_scale.is_finite() {
        push_warning(
            warnings,
            "recommended_output_scale_unavailable".to_string(),
        );
    }
    Ok(ChordHeadroom {
        strings_used: n_used,
        max_pa,
        peak_dbfs,
        recommended_output_scale,
    })
}

fn compute_release_tail(
    img: &InstrumentImage,
    fs: f64,
    hair_width: f64,
    warnings: &mut Vec<String>,
) -> Result<ReleaseTail, String> {
    let is_bass = family_is_bass(img);
    let pitches = phrase_pitches(is_bass);
    let mut inst = Instrument::from_image_at_with_hair(img, fs, Rosin::default(), hair_width)
        .map_err(|e| e.to_string())?;
    let n_strings = inst.n_strings();
    let open: Vec<f64> = img.strings.iter().map(|s| s.f0).collect();
    let mut rides: Vec<BowRide> = (0..n_strings).map(|_| BowRide::new(fs, 0.03, 0.05)).collect();
    let mut gestures = vec![StringGesture::default(); n_strings];
    let mut buffer: Vec<f64> = Vec::new();
    let note_n = (RELEASE_NOTE_S * fs).round() as usize;
    let hold = (note_n as f64 * 0.8) as usize;

    for step in 0..8usize {
        let pitch = pitches[DETACHE_SEQ[step].0];
        let fingering = choose_string(&open, pitch);
        let idx = fingering.string;
        if let Err(e) = inst.set_string_frequency(idx, fingering.pitch) {
            push_warning(warnings, format!("release_set_frequency_{idx}: {e}"));
        }
        inst.set_string_position(idx, DEFAULT_BETA);
        let z = inst.string_impedance(idx);
        let force = force_in_band(z, BOW_SPEED, DEFAULT_BETA, 0.5);
        rides[idx].start(force, BOW_SPEED);
        for i in 0..note_n {
            if i == hold {
                rides[idx].stop();
            }
            for (slot, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
                *slot = ride.tick();
            }
            buffer.push(inst.tick(&gestures));
        }
    }

    // Снятие смычка и глушилка: сначала палец, потом лук — как в контракте.
    for i in 0..n_strings {
        inst.set_string_damper(i, RELEASE_DAMPER);
    }
    for ride in rides.iter_mut() {
        ride.stop();
    }
    let settle = ((0.12 * fs).round() as usize).max(1);
    for _ in 0..settle {
        for (slot, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
            *slot = ride.tick();
        }
        buffer.push(inst.tick(&gestures));
    }
    let release_at = buffer.len();

    let tail_n = ((RELEASE_SILENCE[2] + 0.2) * fs).round() as usize;
    for _ in 0..tail_n {
        for (slot, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
            *slot = ride.tick();
        }
        buffer.push(inst.tick(&gestures));
    }

    let half = ((0.025 * fs).round() as usize).max(1);
    let mut residual_peak_pa = [f64::NAN; 3];
    let mut residual_rms_pa = [f64::NAN; 3];
    let mut dbfs_peak = [f64::NAN; 3];
    let mut dbfs_rms = [f64::NAN; 3];
    for (m, mark) in RELEASE_SILENCE.iter().enumerate() {
        let center = release_at + (mark * fs).round() as usize;
        let lo = center.saturating_sub(half);
        let hi = (center + half).min(buffer.len());
        if hi > lo + 8 {
            let window = &buffer[lo..hi];
            let peak = peak_abs(window);
            let r = rms(window);
            residual_peak_pa[m] = peak;
            residual_rms_pa[m] = r;
            dbfs_peak[m] = dbfs_pa(peak);
            dbfs_rms[m] = dbfs_pa(r);
        } else {
            push_warning(
                warnings,
                format!("release_tail_window_truncated_at_{mark}s"),
            );
        }
    }

    Ok(ReleaseTail {
        residual_peak_pa,
        residual_rms_pa,
        dbfs_peak,
        dbfs_rms,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let mut opts = parse_args();
    let fs = opts.fs;
    let image_path = opts.image.clone();

    let img = InstrumentImage::from_file(&image_path)?;
    if !(img.fs > 0.0) || !img.fs.is_finite() {
        return Err(format!("в образе {image_path} некорректная fs").into());
    }

    let mut warnings = std::mem::take(&mut opts.warnings);
    let hair_width = opts.hair_width;
    let mode = opts.mode;

    // wav-файлы складываем сюда; список должен быть детерминированным.
    let wav_root = opts.wav_dir.clone();
    let mut wav_files: Vec<String> = Vec::new();
    let mut write_wav = |name: &str, samples: &[f64], warnings: &mut Vec<String>| {
        if let Some(dir) = wav_root.as_deref() {
            let path = Path::new(dir).join(name);
            match write_wav_f32(&path, fs, samples) {
                Ok(()) => wav_files.push(name.to_string()),
                Err(e) => push_warning(warnings, format!("wav_write_{name}: {e}")),
            }
        }
    };

    let mut body_audit: Option<BodyAudit> = None;
    if matches!(mode, Mode::All | Mode::Body) {
        let body = compute_body_audit(&img, fs, &mut warnings)?;
        if wav_root.is_some() {
            // Для WAV повторяем сигнал: отдельного кэша не держим, стоимость мала.
            let signal = body_impulse_signal(&img, fs, &mut warnings);
            write_wav("body_impulse.wav", &signal, &mut warnings);
        }
        body_audit = Some(body);
    }

    let mut string_audit: Option<Vec<StringAudit>> = None;
    if matches!(mode, Mode::All | Mode::Strings) {
        let audit = compute_string_audit(&img, fs, hair_width, &mut warnings)?;
        if wav_root.is_some() {
            let mut inst =
                Instrument::from_image_at_with_hair(&img, fs, Rosin::default(), hair_width)
                    .map_err(|e| e.to_string())?;
            for (i, s) in img.strings.iter().enumerate() {
                let beta = s.beta.clamp(0.01, 0.45);
                for shift in SHIFTS.iter() {
                    let target_hz = s.f0 * 2f64.powf(*shift as f64 / 12.0);
                    let arco = render_wav_note(
                        &mut inst,
                        &img,
                        fs,
                        i,
                        target_hz,
                        beta,
                        1.5,
                        &mut warnings,
                    );
                    write_wav(
                        &format!("string_{i}_shift{shift}_arco.wav"),
                        &arco,
                        &mut warnings,
                    );
                    inst.reset();
                    let _ = inst.set_string_frequency(i, target_hz);
                    inst.pluck(i, beta, 0.7);
                    let n = (2.0 * fs).round() as usize;
                    let gestures = vec![StringGesture::default(); inst.n_strings()];
                    let mut pizz = Vec::with_capacity(n);
                    for _ in 0..n {
                        pizz.push(inst.tick(&gestures));
                    }
                    write_wav(
                        &format!("string_{i}_shift{shift}_pizz.wav"),
                        &pizz,
                        &mut warnings,
                    );
                }
            }
        }
        string_audit = Some(audit);
    }

    let mut schelleng: Option<SchellengScan> = None;
    if matches!(mode, Mode::All | Mode::Schelleng) {
        schelleng = Some(compute_schelleng(&img, fs, hair_width, &mut warnings)?);
    }

    let mut phrases: Option<PhraseSuite> = None;
    if matches!(
        mode,
        Mode::All | Mode::Phrases | Mode::Loudness
    ) {
        let mut suite = PhraseSuite {
            fast_detache: None,
            chord: None,
            release: None,
        };
        if matches!(mode, Mode::All | Mode::Phrases) {
            suite.fast_detache =
                Some(compute_fast_detache(&img, fs, hair_width, &mut warnings)?);
            if wav_root.is_some() {
                let detache = render_detache_for_wav(&img, fs, hair_width, &mut warnings)?;
                write_wav("phrase_detache.wav", &detache, &mut warnings);
            }
        }
        suite.chord = Some(compute_chord(&img, fs, hair_width, &mut warnings)?);
        if wav_root.is_some() {
            let chord_wav = chord_for_wav(&img, fs, hair_width, &mut warnings)?;
            write_wav("chord_fortissimo.wav", &chord_wav, &mut warnings);
        }
        if matches!(mode, Mode::All | Mode::Phrases) {
            suite.release =
                Some(compute_release_tail(&img, fs, hair_width, &mut warnings)?);
            if wav_root.is_some() {
                let release_wav =
                    release_for_wav(&img, fs, hair_width, &mut warnings)?;
                write_wav("release_tail.wav", &release_wav, &mut warnings);
            }
        }
        phrases = Some(suite);
    }

    let elapsed_s = started.elapsed().as_secs_f64();

    // Сборка JSON: сначала все ветки (они пишут non_finite_* в warnings),
    // потом верхний объект — так поле warnings гарантированно полное.
    let body_json = body_audit
        .as_ref()
        .map_or(J::Null, |b| b.to_json(&mut warnings));
    let strings_json = match string_audit.as_ref() {
        Some(items) => J::Arr(items.iter().map(|s| s.to_json(&mut warnings)).collect()),
        None => J::Null,
    };
    let schelleng_json = schelleng
        .as_ref()
        .map_or(J::Null, |s| s.to_json(&mut warnings));
    let phrases_json = phrases
        .as_ref()
        .map_or(J::Null, |p| p.to_json(&mut warnings));

    let wav_dir_json = match wav_root.as_deref() {
        Some(dir) => jstr(dir),
        None => J::Null,
    };

    let mut fields: Vec<(String, J)> = Vec::new();
    fields.push(("schema".into(), jstr(SCHEMA)));
    fields.push(("image_path".into(), jstr(image_path.clone())));
    fields.push(("image_fs".into(), J::Num(img.fs)));
    fields.push(("fs".into(), J::Num(fs)));
    fields.push(("body_area".into(), J::Num(img.body_area)));
    fields.push(("hair_width_m".into(), J::Num(hair_width)));
    fields.push(("output_scale".into(), J::Num(OUTPUT_SCALE)));
    fields.push((
        "modes".into(),
        J::Arr(
            opts.section_names()
                .iter()
                .map(|s| jstr(*s))
                .collect(),
        ),
    ));
    fields.push(("n_strings".into(), J::Num(img.strings.len() as f64)));
    fields.push(("elapsed_s".into(), J::Num(elapsed_s)));
    // warnings вставляем после elapsed_s, а собираем уже сейчас — всё готово.
    let warnings_json = J::Arr(warnings.iter().map(|w| jstr(w.clone())).collect());
    fields.push(("warnings".into(), warnings_json));
    fields.push(("wav_dir".into(), wav_dir_json));
    fields.push((
        "wav_files".into(),
        J::Arr(wav_files.iter().map(|w| jstr(w.clone())).collect()),
    ));
    fields.push(("body_audit".into(), body_json));
    fields.push(("string_audit".into(), strings_json));
    fields.push(("schelleng_scan".into(), schelleng_json));
    fields.push(("phrase_suite".into(), phrases_json));

    let json = J::Obj(fields).to_pretty_string();

    if !opts.out.is_empty() {
        let path = Path::new(&opts.out);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, json.as_bytes())?;
        eprintln!(
            "orch_bench: {} → {} ({} байт, {:.2} с, предупреждений {})",
            image_path,
            opts.out,
            json.len(),
            elapsed_s,
            warnings.len()
        );
    } else {
        print!("{json}");
        eprintln!(
            "orch_bench: {image_path}, {elapsed_s:.2} с, предупреждений {}",
            warnings.len()
        );
    }
    for warning in warnings.iter() {
        eprintln!("orch_bench: предупреждение: {warning}");
    }
    Ok(())
}

/// Сигнал импульсного отклика корпуса для WAV (полное давление).
fn body_impulse_signal(
    img: &InstrumentImage,
    fs: f64,
    warnings: &mut Vec<String>,
) -> Vec<f64> {
    let body_img = img.body.below_nyquist(fs);
    let mut body = match ModalBody::new(&body_img, fs) {
        Ok(b) => b,
        Err(_) => {
            push_warning(warnings, "body_wav_modal_body_failed".to_string());
            return Vec::new();
        }
    };
    let mut rad = Radiation::new(fs, img.body_area);
    let mut out = vec![0.0f64; BODY_N];
    for (i, slot) in out.iter_mut().enumerate() {
        if i == 0 {
            body.drive(1.0);
        }
        body.advance();
        let vol = body.volume();
        let bv = body.bridge_velocity();
        *slot = rad.process(vol, bv);
    }
    out
}

/// Арко-нота для диагностического WAV.
fn render_wav_note(
    inst: &mut Instrument,
    img: &InstrumentImage,
    fs: f64,
    string_index: usize,
    target_hz: f64,
    beta: f64,
    dur_s: f64,
    warnings: &mut Vec<String>,
) -> Vec<f64> {
    inst.reset();
    if let Err(e) = inst.set_string_frequency(string_index, target_hz) {
        push_warning(warnings, format!("wav_arco_set_frequency: {e}"));
    }
    inst.set_string_position(string_index, beta);
    let _ = img;
    let z = inst.string_impedance(string_index);
    let force = force_in_band(z, BOW_SPEED, beta, 0.5);
    let mut ride = BowRide::new(fs, 0.02, 0.10);
    ride.start(force, BOW_SPEED);
    let n = (dur_s * fs).round() as usize;
    let n_strings = inst.n_strings();
    let mut gestures = vec![StringGesture::default(); n_strings];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        gestures[string_index] = ride.tick();
        out.push(inst.tick(&gestures));
    }
    out
}

fn render_detache_for_wav(
    img: &InstrumentImage,
    fs: f64,
    hair_width: f64,
    warnings: &mut Vec<String>,
) -> Result<Vec<f64>, String> {
    let is_bass = family_is_bass(img);
    let pitches = phrase_pitches(is_bass);
    let mut inst = Instrument::from_image_at_with_hair(img, fs, Rosin::default(), hair_width)
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for &(pitch_index, is_short) in DETACHE_SEQ.iter() {
        let duration = if is_short {
            DETACHE_SIXTEENTH_S
        } else {
            DETACHE_EIGHTH_S
        };
        let note = render_isolated_note(
            &mut inst,
            img,
            fs,
            pitches[pitch_index],
            duration,
            BOW_SPEED,
            DEFAULT_BETA,
            warnings,
        );
        out.extend(note);
    }
    Ok(out)
}

fn chord_for_wav(
    img: &InstrumentImage,
    fs: f64,
    hair_width: f64,
    warnings: &mut Vec<String>,
) -> Result<Vec<f64>, String> {
    let base = Rosin::default();
    let rosin = Rosin {
        mu_s: base.mu_s * CHORD_GRIP,
        mu_d: base.mu_d * CHORD_GRIP,
        v0: base.v0,
    };
    let mut inst = Instrument::from_image_at_with_hair(img, fs, rosin, hair_width)
        .map_err(|e| e.to_string())?;
    inst.set_rosin(rosin);
    inst.set_body_damping(CHORD_DAMPING);
    let n_strings = inst.n_strings();
    let n_used = n_strings.min(4);
    let mut rides: Vec<BowRide> = (0..n_used).map(|_| BowRide::new(fs, 0.05, 0.05)).collect();
    let mut gestures = vec![StringGesture::default(); n_strings];
    for i in 0..n_used {
        inst.set_string_position(i, CHORD_BETA);
        let z = inst.string_impedance(i);
        let force = force_in_band(z, CHORD_VELOCITY, CHORD_BETA, 0.6);
        rides[i].start(force, CHORD_VELOCITY);
    }
    let n = (CHORD_SECONDS * fs).round() as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        for (slot, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
            *slot = ride.tick();
        }
        out.push(inst.tick(&gestures));
    }
    let _ = warnings;
    Ok(out)
}

fn release_for_wav(
    img: &InstrumentImage,
    fs: f64,
    hair_width: f64,
    warnings: &mut Vec<String>,
) -> Result<Vec<f64>, String> {
    // Тот же прогон, что и в аудите, но возвращаем полный буфер.
    let is_bass = family_is_bass(img);
    let pitches = phrase_pitches(is_bass);
    let mut inst = Instrument::from_image_at_with_hair(img, fs, Rosin::default(), hair_width)
        .map_err(|e| e.to_string())?;
    let n_strings = inst.n_strings();
    let open: Vec<f64> = img.strings.iter().map(|s| s.f0).collect();
    let mut rides: Vec<BowRide> = (0..n_strings).map(|_| BowRide::new(fs, 0.03, 0.05)).collect();
    let mut gestures = vec![StringGesture::default(); n_strings];
    let mut buffer: Vec<f64> = Vec::new();
    let note_n = (RELEASE_NOTE_S * fs).round() as usize;
    let hold = (note_n as f64 * 0.8) as usize;
    for step in 0..8usize {
        let pitch = pitches[DETACHE_SEQ[step].0];
        let fingering = choose_string(&open, pitch);
        let idx = fingering.string;
        let _ = inst.set_string_frequency(idx, fingering.pitch);
        inst.set_string_position(idx, DEFAULT_BETA);
        let z = inst.string_impedance(idx);
        let force = force_in_band(z, BOW_SPEED, DEFAULT_BETA, 0.5);
        rides[idx].start(force, BOW_SPEED);
        for i in 0..note_n {
            if i == hold {
                rides[idx].stop();
            }
            for (slot, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
                *slot = ride.tick();
            }
            buffer.push(inst.tick(&gestures));
        }
    }
    for i in 0..n_strings {
        inst.set_string_damper(i, RELEASE_DAMPER);
    }
    for ride in rides.iter_mut() {
        ride.stop();
    }
    let settle = ((0.12 * fs).round() as usize).max(1);
    for _ in 0..settle {
        for (slot, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
            *slot = ride.tick();
        }
        buffer.push(inst.tick(&gestures));
    }
    let tail_n = ((RELEASE_SILENCE[2] + 0.2) * fs).round() as usize;
    for _ in 0..tail_n {
        for (slot, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
            *slot = ride.tick();
        }
        buffer.push(inst.tick(&gestures));
    }
    let _ = warnings;
    Ok(buffer)
}

// ─────────────────────────────────────────────────────────────────────────────
// Вспомогательные константы, зависящие от образа
// ─────────────────────────────────────────────────────────────────────────────

/// Позиция смычка по умолчанию для фраз, если у струны в образе beta = 0.
const DEFAULT_BETA: f64 = 0.09;
