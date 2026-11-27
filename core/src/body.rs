//! Корпус в realtime: модальный банк на подставке и модель излучения.
//!
//! Компилируется он в `lab` (там FEM, решатель ортотропных пластин и воздушная
//! полость), а сюда приходит готовым списком мод. Корпус пересчитывается редко,
//! струна — на каждой ноте, поэтому такое разделение и выбрано.
//!
//! Порт `lab/orch/waveguide.py::ModalBodyTermination` и `lab/orch/body.py::Radiation`.

use crate::image::BodyImage;
use crate::resonator::Cplx;

/// Модальный банк корпуса, нагружающий подставку.
///
/// Дискретизация с УДЕРЖАНИЕМ силы на отсчёте (zero-order hold), как и в
/// контакте смычка: тогда мгновенная проводимость самосогласована с обновлением
/// состояния. Импульсная дискретизация здесь даёт вдвое завышенную проводимость
/// (docs/DECISIONS.md #6).
pub struct ModalBody {
    poles: Vec<Cplx>,
    /// Частоты и декременты как есть — чтобы пересобрать полюса при правке.
    freqs: Vec<f64>,
    alphas: Vec<f64>,
    fs: f64,
    damping_scale: f64,
    state: Vec<Cplx>,
    psi_omega: Vec<f64>,
    drive_re: Vec<f64>,
    drive_im: Vec<f64>,
    volume_weight: Vec<f64>,
    admittance: f64,
}

impl ModalBody {
    pub fn new(img: &BodyImage, fs: f64) -> Result<Self, &'static str> {
        let n = img.freqs.len();
        if img.alphas.len() != n || img.bridge_amp.len() != n || img.volume_weight.len() != n {
            return Err("массивы мод корпуса разной длины");
        }
        if img.freqs.iter().any(|f| *f <= 0.0 || *f >= fs / 2.0) {
            return Err("мода корпуса вне (0, Найквист)");
        }

        let mut poles = Vec::with_capacity(n);
        let mut psi_omega = Vec::with_capacity(n);
        let mut drive_re = Vec::with_capacity(n);
        let mut drive_im = Vec::with_capacity(n);

        for i in 0..n {
            let omega = 2.0 * std::f64::consts::PI * img.freqs[i];
            let theta = omega / fs;
            let r = (-img.alphas[i] / fs).exp();
            poles.push(Cplx::new(r * theta.cos(), r * theta.sin()));
            psi_omega.push(img.bridge_amp[i] * omega);
            drive_re.push(img.bridge_amp[i] * theta.sin() / (omega * omega));
            drive_im.push(img.bridge_amp[i] * (1.0 - theta.cos()) / (omega * omega));
        }

        let admittance = psi_omega
            .iter()
            .zip(&drive_re)
            .map(|(a, b)| a * b)
            .sum::<f64>();

        Ok(Self {
            poles,
            freqs: img.freqs.clone(),
            alphas: img.alphas.clone(),
            fs,
            damping_scale: 1.0,
            state: vec![Cplx::default(); n],
            psi_omega,
            drive_re,
            drive_im,
            volume_weight: img.volume_weight.clone(),
            admittance,
        })
    }

    /// Множитель к затуханию всех мод корпуса.
    ///
    /// Физически это про потери в дереве и лаке: сухой старый корпус звенит
    /// дольше, залитый лаком — глуше. Частоты не трогаются, только декременты,
    /// поэтому строй не едет.
    ///
    /// Пересобирает полюса на месте, без единой аллокации: звать из аудио-потока
    /// можно, но не каждый отсчёт — это работа на число мод.
    pub fn set_damping_scale(&mut self, scale: f64) {
        let scale = scale.clamp(0.1, 10.0);
        if (scale - self.damping_scale).abs() < 1e-9 {
            return;
        }
        self.damping_scale = scale;
        for i in 0..self.poles.len() {
            let theta = 2.0 * std::f64::consts::PI * self.freqs[i] / self.fs;
            let r = (-self.alphas[i] * scale / self.fs).exp();
            self.poles[i] = Cplx::new(r * theta.cos(), r * theta.sin());
        }
    }

    /// Мгновенная проводимость в точке опоры струн, м/с на Н.
    ///
    /// На масштабе одного отсчёта отзывается только локальная масса подставки,
    /// поэтому от числа мод дек эта величина почти не зависит.
    pub fn admittance(&self) -> f64 {
        self.admittance
    }

    pub fn len(&self) -> usize {
        self.state.len()
    }

    pub fn is_empty(&self) -> bool {
        self.state.is_empty()
    }

    pub fn reset(&mut self) {
        self.state.fill(Cplx::default());
    }

    /// Свободный ход на отсчёт. Возвращает скорость подставки без приложенной силы.
    #[inline]
    pub fn advance(&mut self) -> f64 {
        let mut v = 0.0;
        for (z, p) in self.state.iter_mut().zip(&self.poles) {
            *z = *z * *p;
        }
        for (z, w) in self.state.iter().zip(&self.psi_omega) {
            v += z.re * w;
        }
        v
    }

    /// Сила струн на подставку.
    #[inline]
    pub fn drive(&mut self, force: f64) {
        for i in 0..self.state.len() {
            self.state[i].re += self.drive_re[i] * force;
            self.state[i].im += self.drive_im[i] * force;
        }
    }

    /// Объёмное смещение корпуса — монопольная составляющая излучения.
    #[inline]
    pub fn volume(&self) -> f64 {
        self.state
            .iter()
            .zip(&self.volume_weight)
            .map(|(z, w)| z.im * w)
            .sum()
    }

    /// Скорость подставки — прямое излучение дек выше ka = 1.
    #[inline]
    pub fn bridge_velocity(&self) -> f64 {
        self.state
            .iter()
            .zip(&self.psi_omega)
            .map(|(z, w)| z.re * w)
            .sum()
    }
}

/// Излучение корпуса в дальнее поле — две полосы с переходом на ka = 1.
///
/// Ниже перехода корпус компактен и работает монополем: давление пропорционально
/// объёмному ускорению. Выше — источник перестаёт быть компактным, деки излучают
/// напрямую локальной скоростью, а объёмная компенсация (у высоких мод форма
/// знакопеременная и объёма почти не смещает) больше не действует.
///
/// Эффективная доля излучающей площади деки выше перехода `ka = 1`.
pub const RADIATION_EFFECTIVE_AREA: f64 = 0.55;

/// Учитывать только монополь — та самая ошибка, из-за которой модель звучала
/// глухо: энергия выше 1 кГц падала в ноль при любом числе мод корпуса
/// (docs/DECISIONS.md #7).
pub struct Radiation {
    fs: f64,
    a: f64,
    lo: f64,
    hi: f64,
    hi_in: f64,
    scale: f64,
    /// Частота перехода, Гц. Задана геометрией корпуса, а не подобрана.
    pub cutoff: f64,
    v1: f64,
    v2: f64,
}

impl Radiation {
    pub fn new(fs: f64, body_area: f64) -> Self {
        let a_eff = (body_area / std::f64::consts::PI).sqrt();
        let cutoff = 343.0 / (2.0 * std::f64::consts::PI * a_eff.max(1e-6));
        Self {
            fs,
            a: (-2.0 * std::f64::consts::PI * cutoff / fs).exp(),
            lo: 0.0,
            hi: 0.0,
            hi_in: 0.0,
            // Приведение верхней ветви к нижней. Размерность тут и решает:
            // нижняя ветвь — объёмное ускорение, м³/с², верхняя — скорость,
            // м/с. Переводит одно в другое ПЛОЩАДЬ, умноженная на частоту:
            // Q = A·v, значит Q̇ = A·ω·v, и на стыке ω = ω_c.
            //
            // Площади тут не было, и верхняя ветвь шла вдвое горячее нижней.
            // Ветви складываются с разной фазой, поэтому лишний вес верхней не
            // просто задирал верх — он ГАСИЛ основной тон на стыке, и звук
            // выходил жестяным (docs/DECISIONS.md #18).
            // Выше ka = 1 дека разбивается на дипольные узловые зоны вокруг подставки/душки,
            // поэтому эффективная излучающая площадь верхней ветви меньше геометрической.
            scale: 2.0 * std::f64::consts::PI * cutoff * body_area * RADIATION_EFFECTIVE_AREA,
            cutoff,
            v1: 0.0,
            v2: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.lo = 0.0;
        self.hi = 0.0;
        self.hi_in = 0.0;
        self.v1 = 0.0;
        self.v2 = 0.0;
    }

    /// Объёмное смещение и скорость подставки → давление.
    #[inline]
    pub fn process(&mut self, volume: f64, bridge_velocity: f64) -> f64 {
        // Вторая производная объёма конечными разностями.
        let accel = (volume - 2.0 * self.v1 + self.v2) * self.fs * self.fs;
        self.v2 = self.v1;
        self.v1 = volume;

        self.lo = (1.0 - self.a) * accel + self.a * self.lo;

        let v = bridge_velocity * self.scale;
        self.hi = self.a * (self.hi + v - self.hi_in);
        self.hi_in = v;

        self.lo + self.hi
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img() -> BodyImage {
        BodyImage {
            freqs: vec![47.7, 110.0, 250.0],
            alphas: vec![1.0, 3.0, 8.0],
            bridge_amp: vec![0.4, 0.7, 0.5],
            volume_weight: vec![0.3, 0.05, 0.01],
        }
    }

    #[test]
    fn admittance_is_positive_and_small() {
        let b = ModalBody::new(&img(), 48000.0).unwrap();
        // Подставка почти жёсткая: Y * Z струны много меньше единицы.
        assert!(b.admittance() > 0.0);
        assert!(b.admittance() * 3.47 < 0.05);
    }

    #[test]
    fn rejects_inconsistent_mode_arrays() {
        let mut bad = img();
        bad.alphas.pop();
        assert!(ModalBody::new(&bad, 48000.0).is_err());
    }

    #[test]
    fn free_body_decays() {
        let mut b = ModalBody::new(&img(), 48000.0).unwrap();
        b.drive(1.0);
        let mut peak_early: f64 = 0.0;
        let mut peak_late: f64 = 0.0;
        for i in 0..48000 {
            let v = b.advance();
            if i < 4800 {
                peak_early = peak_early.max(v.abs());
            }
            if i > 43200 {
                peak_late = peak_late.max(v.abs());
            }
        }
        assert!(peak_early > 0.0);
        assert!(peak_late < peak_early);
    }

    #[test]
    fn radiation_crossover_follows_body_size() {
        let big = Radiation::new(48000.0, 0.525);
        let small = Radiation::new(48000.0, 0.045);
        assert!(small.cutoff > big.cutoff);
        assert!((100.0..200.0).contains(&big.cutoff));
    }

    #[test]
    fn radiation_is_quiet_on_silence() {
        let mut r = Radiation::new(48000.0, 0.525);
        for _ in 0..1000 {
            assert_eq!(r.process(0.0, 0.0), 0.0);
        }
    }
}
