//! Банк модальных резонаторов — общий решатель для струн (M1) и корпуса (M2).
//!
//! Мода — комплексный полюс `p = exp((-alpha + i 2 pi f)/fs)`, состояние `z`.
//! Шаг: `z <- p z`. Смещение моды — `Im(z)`.
//!
//! Почему так, а не биквад в прямой форме — см. docs/DECISIONS.md #1.
//!
//! В `step`/`render` нет ни одной аллокации: все буферы заводятся при сборке.

/// Комплексное число. Своё, чтобы у ядра не было зависимостей.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cplx {
    pub re: f64,
    pub im: f64,
}

impl Cplx {
    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

impl core::ops::Mul for Cplx {
    type Output = Self;

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

pub struct ModalBank {
    fs: f64,
    freqs: Vec<f64>,
    alphas: Vec<f64>,
    poles: Vec<Cplx>,
    state: Vec<Cplx>,
}

impl ModalBank {
    pub fn new(freqs: &[f64], alphas: &[f64], fs: f64) -> Result<Self, &'static str> {
        if freqs.len() != alphas.len() {
            return Err("число частот и декрементов не совпадает");
        }
        if freqs.iter().any(|f| *f >= fs / 2.0) {
            return Err("мода выше Найквиста — обрежьте набор мод при компиляции");
        }
        let n = freqs.len();
        let mut bank = Self {
            fs,
            freqs: freqs.to_vec(),
            alphas: alphas.to_vec(),
            poles: vec![Cplx::default(); n],
            state: vec![Cplx::default(); n],
        };
        bank.update_poles();
        Ok(bank)
    }

    fn update_poles(&mut self) {
        for i in 0..self.poles.len() {
            let r = (-self.alphas[i] / self.fs).exp();
            let th = 2.0 * core::f64::consts::PI * self.freqs[i] / self.fs;
            self.poles[i] = Cplx::new(r * th.cos(), r * th.sin());
        }
    }

    pub fn len(&self) -> usize {
        self.state.len()
    }

    pub fn is_empty(&self) -> bool {
        self.state.is_empty()
    }

    pub fn freqs(&self) -> &[f64] {
        &self.freqs
    }

    pub fn poles(&self) -> &[Cplx] {
        &self.poles
    }

    pub fn state(&self) -> &[Cplx] {
        &self.state
    }

    /// Перестроить моды, сохранив энергию (глиссандо, смена прижима).
    pub fn retune(&mut self, freqs: &[f64], alphas: Option<&[f64]>) {
        self.freqs.copy_from_slice(freqs);
        if let Some(a) = alphas {
            self.alphas.copy_from_slice(a);
        }
        self.update_poles();
    }

    pub fn reset(&mut self) {
        self.state.fill(Cplx::default());
    }

    /// Начальное смещение без начальной скорости (щипок, удар).
    pub fn excite_displacement(&mut self, amplitudes: &[f64]) {
        for (z, a) in self.state.iter_mut().zip(amplitudes) {
            *z = Cplx::new(0.0, *a);
        }
    }

    /// Импульс силы в модальных координатах (вход смычка в M3).
    ///
    /// Сила идёт в ВЕЩЕСТВЕННУЮ часть: тогда отклик `Im(p^k)` начинается с нуля
    /// и идёт как синус — это импульсная характеристика моды, возбуждённой
    /// силой, а не заданным смещением.
    pub fn add_drive(&mut self, drive: &[f64]) {
        for (z, d) in self.state.iter_mut().zip(drive) {
            z.re += *d;
        }
    }

    #[inline]
    pub fn output(&self, weights: &[f64]) -> f64 {
        let mut acc = 0.0;
        for (z, w) in self.state.iter().zip(weights) {
            acc += z.im * w;
        }
        acc
    }

    #[inline]
    pub fn step(&mut self) {
        for (z, p) in self.state.iter_mut().zip(self.poles.iter()) {
            *z = *z * *p;
        }
    }

    /// Свободный прогон в готовый буфер. Аллокаций нет.
    pub fn render_into(&mut self, out: &mut [f64], weights: &[f64]) {
        for slot in out.iter_mut() {
            *slot = self.output(weights);
            self.step();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pole_placement_is_exact() {
        let fs = 48000.0;
        let bank = ModalBank::new(&[440.0], &[2.0], fs).unwrap();
        let p = bank.poles()[0];
        let r = (-2.0f64 / fs).exp();
        assert!((p.abs() - r).abs() < 1e-15);
        let th = p.im.atan2(p.re);
        assert!((th * fs / (2.0 * core::f64::consts::PI) - 440.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_modes_above_nyquist() {
        assert!(ModalBank::new(&[30000.0], &[1.0], 48000.0).is_err());
    }

    #[test]
    fn free_decay_is_bounded_and_decaying() {
        let fs = 48000.0;
        let mut bank = ModalBank::new(&[110.0, 220.0], &[1.0, 4.0], fs).unwrap();
        bank.excite_displacement(&[1.0, 0.5]);
        let w = [1.0, 1.0];
        let mut buf = vec![0.0; 48000];
        bank.render_into(&mut buf, &w);
        assert!(buf.iter().all(|v| v.is_finite()));
        let head = buf[..4800].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let tail = buf[43200..].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(tail < head);
    }

    #[test]
    fn retune_preserves_amplitude() {
        let fs = 48000.0;
        let mut bank = ModalBank::new(&[110.0], &[0.0], fs).unwrap();
        bank.excite_displacement(&[1.0]);
        let mut buf = vec![0.0; 1000];
        bank.render_into(&mut buf, &[1.0]);
        let before = bank.state()[0].abs();
        bank.retune(&[220.0], None);
        let after = bank.state()[0].abs();
        assert!(
            (before - after).abs() < 1e-15,
            "перестройка не должна трогать состояние"
        );
    }
}
