//! Компилятор инструмента: физика → коэффициенты realtime-пути.
//!
//! Работает вне аудио-потока: при смене ноты, при загрузке паспорта, при
//! повороте ручки физики в плагине. Аллоцировать здесь можно, в `process` — нет.
//!
//! Пока компилируется только фильтр потерь волновода; модальный банк корпуса
//! приходит готовым из `lab` (там FEM и решатель пластин), и это нормально:
//! корпус пересчитывается редко, а струна — на каждой ноте.

use crate::physics;

/// Коэффициент затухания обертона, 1/с, с нижним порогом добротности.
///
/// Чистый закон f^2 роняет добротность как 1/f: на 5 кГц петлевое усиление
/// выходит 0.18, и под смычком верх умирает, не успев прозвучать. У реальных
/// струн так не бывает — см. `physics::alpha`.
pub fn alpha_with_floor(f: f64, damp_air: f64, damp_int: f64, q_floor: Option<f64>) -> f64 {
    let a = physics::alpha(f, damp_air, damp_int);
    match q_floor {
        Some(q) if q > 0.0 => a.min(std::f64::consts::PI * f.max(1.0) / q),
        _ => a,
    }
}

/// Модуль петлевого усиления за один обход волновода.
pub fn loop_gain(f: f64, f0: f64, damp_air: f64, damp_int: f64, q_floor: Option<f64>) -> f64 {
    (-alpha_with_floor(f, damp_air, damp_int, q_floor) / f0).exp()
}

/// Симметричное окно Хэмминга.
fn hamming(n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

/// Обратное вещественное ДПФ полуспектра длины `m` в сигнал длины `2(m-1)`.
///
/// Прямое суммирование, без БПФ: длина здесь порядка сотни, а считается это
/// один раз при компиляции ноты.
fn irfft(re: &[f64], im: &[f64]) -> Vec<f64> {
    let m = re.len();
    let n = 2 * (m - 1);
    let mut out = vec![0.0; n];
    for (t, slot) in out.iter_mut().enumerate() {
        let mut acc = re[0];
        for k in 1..m - 1 {
            let ang = 2.0 * std::f64::consts::PI * k as f64 * t as f64 / n as f64;
            acc += 2.0 * (re[k] * ang.cos() - im[k] * ang.sin());
        }
        acc += re[m - 1] * if t % 2 == 0 { 1.0 } else { -1.0 };
        *slot = acc / n as f64;
    }
    out
}

/// Линейная интерполяция `y(x)` по узлам `xp`, `fp` (узлы возрастают).
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[xp.len() - 1] {
        return fp[fp.len() - 1];
    }
    let i = xp.partition_point(|&v| v <= x) - 1;
    let t = (x - xp[i]) / (xp[i + 1] - xp[i]);
    fp[i] + t * (fp[i + 1] - fp[i])
}

/// Линейно-фазовый КИХ по заданной АЧХ — порт `scipy.signal.firwin2`.
///
/// `freq` в нормированных единицах (1.0 = Найквист), возрастает от 0 до 1.
pub fn firwin2(numtaps: usize, freq: &[f64], gain: &[f64]) -> Result<Vec<f64>, &'static str> {
    if numtaps < 3 || numtaps.is_multiple_of(2) {
        return Err("нужен нечётный порядок не меньше трёх");
    }
    if freq.len() != gain.len() || freq.len() < 2 {
        return Err("сетка частот и АЧХ должны совпадать по длине");
    }

    let mut pow2 = 1usize;
    while pow2 < numtaps {
        pow2 *= 2;
    }
    let nfreqs = pow2 + 1;

    let mut re = vec![0.0; nfreqs];
    let mut im = vec![0.0; nfreqs];
    let shift_scale = -((numtaps - 1) as f64 / 2.0) * std::f64::consts::PI;
    for k in 0..nfreqs {
        let x = k as f64 / (nfreqs - 1) as f64;
        let g = interp(x, freq, gain);
        let ang = shift_scale * x;
        re[k] = g * ang.cos();
        im[k] = g * ang.sin();
    }

    let full = irfft(&re, &im);
    let win = hamming(numtaps);
    Ok((0..numtaps).map(|i| full[i] * win[i]).collect())
}

/// Сколько отводов взять под фильтр потерь при данном периоде петли.
///
/// Компромисс. Мало отводов — фильтр не тянет крутую цель: при 65 отводах
/// усиление на основном тоне выходит 0.903 вместо 0.993, то есть струна теряет
/// вдесятеро больше положенного. Много — групповая задержка (N−1)/2 съедает
/// саму петлю, а у верхних струн период всего несколько сотен отсчётов.
///
/// Берём как можно больше, но не длиннее `max_share` от периода петли.
pub fn loss_taps_for(round_trip: f64, max_share: f64, cap: usize) -> usize {
    let budget = (max_share * round_trip).floor() as usize;
    let n = (2 * budget + 1).min(cap);
    if n < 33 {
        33
    } else if n.is_multiple_of(2) {
        n - 1
    } else {
        n
    }
}

/// Нулефазовый отклик симметричного КИХ нечётной длины на нормированной частоте `x` (`1.0` = Найквист).
fn zero_phase_response(taps: &[f64], x: f64) -> f64 {
    let c = (taps.len() - 1) / 2;
    let w = std::f64::consts::PI * x;
    let mut acc = taps[c];
    for m in 1..=c {
        acc += 2.0 * taps[c + m] * (w * m as f64).cos();
    }
    acc
}

/// Фильтр потерь петли волновода по физике струны.
///
/// Проектируется по ВСЕЙ полосе. Однополюсного здесь категорически не хватает:
/// у басовой струны усиление падает с 0.993 на основном тоне почти до нуля к
/// 20 кГц, и подогнанный по паре низких точек однополюсный оставляет верх
/// живым — движение Гельмгольца тогда не устанавливается (docs/DECISIONS.md #6).
///
/// Две итерации линейно-фазовой деконволюции Ван-Циттерта компенсируют размытие
/// главным лепестком окна Хэмминга на коротких фильтрах верхних струн (A3/D3),
/// возвращая точное петлевое затухание на основном тоне без роста порядка.
pub fn design_loop_loss(
    fs: f64,
    f0: f64,
    damp_air: f64,
    damp_int: f64,
    q_floor: Option<f64>,
    numtaps: usize,
) -> Result<Vec<f64>, &'static str> {
    const GRID: usize = 2048;
    let mut freq = Vec::with_capacity(GRID);
    let mut target = Vec::with_capacity(GRID);
    for i in 0..GRID {
        let f = i as f64 / (GRID - 1) as f64 * fs / 2.0;
        freq.push(f / (fs / 2.0));
        target.push(loop_gain(f, f0, damp_air, damp_int, q_floor).clamp(0.0, 0.9995));
    }
    // Ноль на Найквисте: иначе линейно-фазовый КИХ нечётного порядка не построить.
    let last = target.len() - 1;
    target[last] = 0.0;

    let mut corr = target.clone();
    let mut taps = firwin2(numtaps, &freq, &corr)?;
    for _ in 0..2 {
        for i in 0..last {
            let h = zero_phase_response(&taps, freq[i]);
            corr[i] = (corr[i] + (target[i] - h)).clamp(0.0, 0.9999);
        }
        corr[last] = 0.0;
        taps = firwin2(numtaps, &freq, &corr)?;
    }

    const CHECK_GRID: usize = 4096;
    let mut peak = 0.0f64;
    for k in 0..CHECK_GRID {
        let x = k as f64 / (CHECK_GRID - 1) as f64;
        peak = peak.max(zero_phase_response(&taps, x).abs());
    }
    if peak >= 0.9999 {
        let scale = 0.9995 / peak;
        for t in &mut taps {
            *t *= scale;
        }
    }

    Ok(taps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hamming_is_symmetric_and_peaks_at_one() {
        let w = hamming(65);
        assert!((w[32] - 1.0).abs() < 1e-12);
        for i in 0..33 {
            assert!((w[i] - w[64 - i]).abs() < 1e-15);
        }
    }

    #[test]
    fn interp_matches_the_nodes() {
        let xp = [0.0, 0.5, 1.0];
        let fp = [1.0, 0.5, 0.0];
        assert!((interp(0.0, &xp, &fp) - 1.0).abs() < 1e-15);
        assert!((interp(0.25, &xp, &fp) - 0.75).abs() < 1e-15);
        assert!((interp(2.0, &xp, &fp) - 0.0).abs() < 1e-15);
    }

    #[test]
    fn designed_filter_is_symmetric_and_passive() {
        let taps = design_loop_loss(48000.0, 41.2, 0.28, 1.6e-5, None, 257).unwrap();
        assert_eq!(taps.len(), 257);
        for i in 0..128 {
            assert!(
                (taps[i] - taps[256 - i]).abs() < 1e-12,
                "не симметричен на {i}"
            );
        }
        // Пассивность: сумма модулей ограничивает усиление сверху.
        let bound: f64 = taps.iter().map(|t| t.abs()).sum();
        assert!(bound < 1.5, "слишком большое усиление: {bound}");
    }

    #[test]
    fn filter_follows_the_damping_model() {
        let (fs, f0) = (48000.0, 41.2);
        let taps = design_loop_loss(fs, f0, 0.28, 1.6e-5, None, 257).unwrap();
        for f in [f0, 500.0, 2000.0] {
            let w = 2.0 * std::f64::consts::PI * f / fs;
            let (mut re, mut im) = (0.0, 0.0);
            for (n, t) in taps.iter().enumerate() {
                re += t * (w * n as f64).cos();
                im -= t * (w * n as f64).sin();
            }
            let mag = (re * re + im * im).sqrt();
            let want = loop_gain(f, f0, 0.28, 1.6e-5, None);
            assert!((mag - want).abs() < 0.02, "на {f} Гц: {mag} против {want}");
        }
    }

    #[test]
    fn tap_count_fits_inside_the_loop() {
        // E1: период 1165 отсчётов — фильтр может быть длинным.
        let long = loss_taps_for(1165.0, 0.22, 513);
        assert!((257..=513).contains(&long));
        assert!((long - 1) as f64 / 2.0 <= 0.22 * 1165.0);
        // G2: период 490 — тот же лимит даёт заметно короче.
        let short = loss_taps_for(490.0, 0.22, 513);
        assert!(short < long);
        assert!((short - 1) as f64 / 2.0 <= 0.22 * 490.0);
        assert!(!short.is_multiple_of(2) && !long.is_multiple_of(2));
    }

    #[test]
    fn higher_order_follows_the_model_better() {
        let (fs, f0) = (48000.0, 41.2);
        let err = |n: usize| {
            let taps = design_loop_loss(fs, f0, 0.28, 1.6e-5, None, n).unwrap();
            let w = 2.0 * std::f64::consts::PI * f0 / fs;
            let (mut re, mut im) = (0.0, 0.0);
            for (k, t) in taps.iter().enumerate() {
                re += t * (w * k as f64).cos();
                im -= t * (w * k as f64).sin();
            }
            ((re * re + im * im).sqrt() - loop_gain(f0, f0, 0.28, 1.6e-5, None)).abs()
        };
        assert!(err(257) < err(65) / 5.0, "порядок не помогает");
        assert!(err(257) < 0.02);
    }

    #[test]
    fn q_floor_keeps_the_top_alive() {
        let fs = 48000.0;
        let f0 = 41.2;
        let plain = loop_gain(5000.0, f0, 0.28, 1.6e-5, None);
        let floored = loop_gain(5000.0, f0, 0.28, 1.6e-5, Some(500.0));
        assert!(floored > plain);
        assert!(design_loop_loss(fs, f0, 0.28, 1.6e-5, Some(500.0), 65).is_ok());
    }
}
