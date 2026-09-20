//! Физика струны. Порт `lab/orch/physics.py` — формулы обязаны совпадать
//! бит в бит, это проверяется сверкой рендеров (см. `tests/xcheck.rs`).

use core::f64::consts::PI;

/// Частота идеальной (гибкой) струны, Гц.
pub fn f0_ideal(tension: f64, mu: f64, length: f64) -> f64 {
    (tension / mu).sqrt() / (2.0 * length)
}

/// Натяжение, дающее заданный строй, Н.
pub fn tension_for(f0: f64, mu: f64, length: f64) -> f64 {
    4.0 * length * length * f0 * f0 * mu
}

/// Погонная масса, дающая заданный строй, кг/м.
pub fn mu_for(f0: f64, tension: f64, length: f64) -> f64 {
    tension / (4.0 * length * length * f0 * f0)
}

/// Коэффициент инармоничности `B = pi^2 EI / (T L^2)`.
pub fn inharmonicity(ei: f64, tension: f64, length: f64) -> f64 {
    PI * PI * ei / (tension * length * length)
}

/// Частота обертона жёсткой струны: `f_n = n f0 sqrt(1 + B n^2)`.
pub fn partial_freq(f0: f64, b: f64, n: f64) -> f64 {
    n * f0 * (1.0 + b * n * n).sqrt()
}

/// Сколько обертонов укладывается ниже `f_max`.
pub fn n_partials_below(f0: f64, b: f64, f_max: f64) -> usize {
    let mut n = 1usize;
    while partial_freq(f0, b, (n + 1) as f64) < f_max && n < 4096 {
        n += 1;
    }
    n
}

/// Скорость затухания обертона, 1/с: воздух плюс внутренние потери ~ f^2.
pub fn alpha(f: f64, damp_air: f64, damp_int: f64) -> f64 {
    damp_air + damp_int * f * f
}

/// Время спада на 60 дБ, с.
pub fn t60(f: f64, damp_air: f64, damp_int: f64) -> f64 {
    1000f64.ln() / alpha(f, damp_air, damp_int)
}

/// Амплитуда моды `n` при щипке в точке `beta` пальцем шириной `width`
/// (в долях длины). `nail` от 0 (мякоть) до 1 (ноготь).
pub fn pluck_modal_amplitude(n: f64, beta: f64, width: f64, nail: f64) -> f64 {
    let denom = PI * PI * beta * (1.0 - beta);
    let mut amp = 2.0 * (n * PI * beta).sin() / (denom * n * n);
    let w_eff = width * (1.0 - 0.85 * nail);
    if w_eff > 0.0 {
        let k = n * PI * w_eff;
        amp *= (-0.5 * k * k).exp();
    }
    amp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuning_relations_close_the_loop() {
        let (l, f0, mu) = (1.05, 41.2, 0.04);
        let t = tension_for(f0, mu, l);
        assert!((f0_ideal(t, mu, l) - f0).abs() < 1e-9);
        assert!((mu_for(f0, t, l) - mu).abs() < 1e-12);
    }

    #[test]
    fn stiffness_makes_partials_sharp() {
        let f = partial_freq(50.0, 1e-4, 10.0);
        assert!(f > 10.0 * 50.0);
    }

    #[test]
    fn damping_grows_with_frequency() {
        assert!(t60(50.0, 0.3, 2.8e-5) > t60(500.0, 0.3, 2.8e-5));
    }

    #[test]
    fn pluck_at_one_fifth_kills_fifth_mode() {
        let a = pluck_modal_amplitude(5.0, 0.2, 0.0, 0.0);
        let b = pluck_modal_amplitude(4.0, 0.2, 0.0, 0.0);
        assert!(a.abs() < 1e-12 * b.abs().max(1.0));
    }
}
