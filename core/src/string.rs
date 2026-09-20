//! Струна как набор мод жёсткой закреплённой струны.
//!
//! Моды: `f_n = n f0 sqrt(1 + B n^2)`, форма `phi_n(x) = sin(n pi x / L)`.
//! Затухание берётся из физической модели потерь, а не подгоняется.
//!
//! Порт `lab/orch/string.py`; расхождение с эталоном проверяется в `tests/xcheck.rs`.

use core::f64::consts::PI;

use crate::physics;
use crate::resonator::ModalBank;

/// Физический паспорт одной струны.
#[derive(Clone, Copy, Debug)]
pub struct StringSpec {
    pub tuning_hz: f64,
    pub mu: f64,
    pub tension: f64,
    pub ei: f64,
    pub damp_air: f64,
    pub damp_int: f64,
    pub length: f64,
}

impl StringSpec {
    pub fn f0(&self) -> f64 {
        physics::f0_ideal(self.tension, self.mu, self.length)
    }

    pub fn b(&self) -> f64 {
        physics::inharmonicity(self.ei, self.tension, self.length)
    }
}

pub struct ModalString {
    spec: StringSpec,
    fs: f64,
    n: Vec<f64>,
    bank: ModalBank,
    bridge_weights: Vec<f64>,
    modal_mass: f64,
    /// Рабочие буферы — чтобы в realtime-пути не было аллокаций.
    scratch_f: Vec<f64>,
    scratch_a: Vec<f64>,
    scratch_phi: Vec<f64>,
}

impl ModalString {
    pub fn new(
        spec: StringSpec,
        fs: f64,
        f_max: f64,
        max_modes: usize,
    ) -> Result<Self, &'static str> {
        let f0 = spec.f0();
        let b = spec.b();
        let limit = f_max.min(0.45 * fs);
        let n_modes = physics::n_partials_below(f0, b, limit).min(max_modes);
        if n_modes == 0 {
            return Err("ни одна мода не помещается ниже предела полосы");
        }

        let n: Vec<f64> = (1..=n_modes).map(|i| i as f64).collect();
        let freqs: Vec<f64> = n.iter().map(|k| physics::partial_freq(f0, b, *k)).collect();
        let alphas: Vec<f64> = freqs
            .iter()
            .map(|f| physics::alpha(*f, spec.damp_air, spec.damp_int))
            .collect();
        let bank = ModalBank::new(&freqs, &alphas, fs)?;

        // Веса съёма: поперечная сила на подставке F = T dy/dx |_{x=L}.
        // Знакочередование и множитель n дают спектр силы ~1/n при щипковых
        // амплитудах ~1/n^2 — как на реальной струне.
        let raw: Vec<f64> = n
            .iter()
            .map(|k| {
                let sign = if (*k as i64) % 2 == 0 { -1.0 } else { 1.0 };
                sign * k * PI * spec.tension / spec.length
            })
            .collect();
        let norm = raw.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let bridge_weights: Vec<f64> = raw.iter().map(|v| v / norm).collect();

        Ok(Self {
            spec,
            fs,
            bank,
            bridge_weights,
            modal_mass: spec.mu * spec.length / 2.0,
            scratch_f: vec![0.0; n_modes],
            scratch_a: vec![0.0; n_modes],
            scratch_phi: vec![0.0; n_modes],
            n,
        })
    }

    pub fn n_modes(&self) -> usize {
        self.n.len()
    }

    pub fn bank(&self) -> &ModalBank {
        &self.bank
    }

    pub fn bridge_weights(&self) -> &[f64] {
        &self.bridge_weights
    }

    pub fn f0_current(&self) -> f64 {
        self.bank.freqs()[0] / (1.0 + self.spec.b()).sqrt()
    }

    /// Перестроить струну (глиссандо, смена прижима).
    ///
    /// Приближение медленно меняющихся параметров: амплитуды мод сохраняются,
    /// частоты и декременты пересчитываются.
    pub fn set_frequency(&mut self, f0: f64) {
        let b = self.spec.b();
        let nyq = 0.49 * self.fs;
        for i in 0..self.n.len() {
            let f = physics::partial_freq(f0, b, self.n[i]);
            if f < nyq {
                self.scratch_f[i] = f;
                self.scratch_a[i] = physics::alpha(f, self.spec.damp_air, self.spec.damp_int);
            } else {
                // Ушедшие за Найквист моды не выкидываем, а глушим: число мод
                // постоянно, значит нет ни аллокаций, ни скачка состояния.
                self.scratch_f[i] = nyq;
                self.scratch_a[i] = 1e5;
            }
        }
        self.bank.retune(&self.scratch_f, Some(&self.scratch_a));
    }

    /// `phi_n(beta)` — смещение моды n в точке beta (доля длины от гайки).
    pub fn shape_into(&self, beta: f64, out: &mut [f64]) {
        shape_fill(&self.n, beta, out);
    }

    /// Форма мод, усреднённая по пятну контакта ширины `width` (доли длины).
    /// Это и есть смычок конечной ширины: широкий контакт не может возбудить
    /// моды с длиной волны меньше пятна.
    pub fn shape_window_into(&self, beta: f64, width: f64, out: &mut [f64]) {
        shape_window_fill(&self.n, beta, width, out);
    }

    /// Щипок: треугольное начальное смещение с вершиной в `beta`.
    pub fn pluck(&mut self, beta: f64, width_m: f64, nail: f64, amp: f64) {
        let w_rel = width_m / self.spec.length;
        for i in 0..self.n.len() {
            self.scratch_a[i] = physics::pluck_modal_amplitude(self.n[i], beta, w_rel, nail) * amp;
        }
        self.bank.excite_displacement(&self.scratch_a);
    }

    /// Сила в точке `beta`, разложенная по модам — вход смычка в M3.
    pub fn inject_at(&mut self, beta: f64, force: f64, width_m: f64) {
        let w = if width_m > 0.0 {
            width_m / self.spec.length
        } else {
            0.0
        };
        shape_window_fill(&self.n, beta, w, &mut self.scratch_phi);
        let fs = self.fs;
        let m = self.modal_mass;
        for i in 0..self.n.len() {
            let omega = 2.0 * PI * self.bank.freqs()[i];
            self.scratch_a[i] = self.scratch_phi[i] * force / (m * omega * fs);
        }
        self.bank.add_drive(&self.scratch_a);
    }

    /// Поперечная скорость струны в точке контакта — вход решателя трения.
    pub fn velocity_at(&mut self, beta: f64, width_m: f64) -> f64 {
        let w = if width_m > 0.0 {
            width_m / self.spec.length
        } else {
            0.0
        };
        shape_window_fill(&self.n, beta, w, &mut self.scratch_phi);
        let mut acc = 0.0;
        for i in 0..self.n.len() {
            let omega = 2.0 * PI * self.bank.freqs()[i];
            acc += self.bank.state()[i].re * omega * self.scratch_phi[i];
        }
        acc
    }

    /// Свободный прогон: сила на подставке.
    pub fn render_into(&mut self, out: &mut [f64]) {
        let w = &self.bridge_weights;
        for slot in out.iter_mut() {
            *slot = self.bank.output(w);
            self.bank.step();
        }
    }

    /// Прогон с глиссандо. Перестройка блоками по `block` отсчётов; у комплексного
    /// полюса смена не рвёт амплитуду, поэтому щелчков это не даёт.
    pub fn render_glide_into(&mut self, out: &mut [f64], glide_to: f64, block: usize) {
        let n_samples = out.len();
        if n_samples == 0 {
            return;
        }
        let f_start = self.f0_current();
        let ratio = (glide_to / f_start).ln();
        let denom = (n_samples - 1).max(1) as f64;

        let mut done = 0usize;
        while done < n_samples {
            let k = block.min(n_samples - done);
            // Частота блока берётся по его концу, чтобы последний блок пришёл
            // ровно в цель, а не остановился на шаг раньше.
            let t = (done + k - 1) as f64 / denom;
            self.set_frequency(f_start * (ratio * t).exp());
            let w = &self.bridge_weights;
            for slot in out[done..done + k].iter_mut() {
                *slot = self.bank.output(w);
                self.bank.step();
            }
            done += k;
        }
    }
}

fn shape_fill(n: &[f64], beta: f64, out: &mut [f64]) {
    for (o, k) in out.iter_mut().zip(n) {
        *o = (k * PI * beta).sin();
    }
}

fn shape_window_fill(n: &[f64], beta: f64, width: f64, out: &mut [f64]) {
    if width <= 0.0 {
        return shape_fill(n, beta, out);
    }
    for (o, k) in out.iter_mut().zip(n) {
        let kk = k * PI;
        let x = kk * width / (2.0 * PI);
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        };
        *o = (kk * beta).sin() * sinc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e1() -> StringSpec {
        StringSpec {
            tuning_hz: 41.2,
            mu: 0.0401,
            tension: 300.0,
            ei: 1.9e-3,
            damp_air: 0.28,
            damp_int: 2.8e-5,
            length: 1.05,
        }
    }

    #[test]
    fn builds_enough_modes_for_bowing() {
        let s = ModalString::new(e1(), 48000.0, 10000.0, 256).unwrap();
        assert!(
            s.n_modes() > 30,
            "мод {} — мало для смычка в M3",
            s.n_modes()
        );
        assert!(s.bank().freqs().iter().all(|f| *f < 24000.0));
    }

    #[test]
    fn pluck_decays_and_stays_finite() {
        let mut s = ModalString::new(e1(), 48000.0, 10000.0, 256).unwrap();
        s.pluck(0.12, 0.018, 0.0, 1.0);
        let mut buf = vec![0.0; 48000 * 3];
        s.render_into(&mut buf);
        assert!(buf.iter().all(|v| v.is_finite()));
        let head = buf[..4800].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let tail = buf[buf.len() - 4800..]
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(tail < head);
    }

    #[test]
    fn glissando_lands_exactly_on_target() {
        let mut s = ModalString::new(e1(), 48000.0, 4000.0, 256).unwrap();
        s.pluck(0.12, 0.018, 0.0, 1.0);
        let target = s.f0_current() * 2.0;
        let mut buf = vec![0.0; 48000];
        s.render_glide_into(&mut buf, target, 8);
        assert!((s.f0_current() / target - 1.0).abs() < 1e-12);
    }

    #[test]
    fn all_poles_are_inside_unit_circle() {
        let s = ModalString::new(e1(), 48000.0, 10000.0, 256).unwrap();
        assert!(s.bank().poles().iter().all(|p| p.abs() < 1.0));
    }
}
