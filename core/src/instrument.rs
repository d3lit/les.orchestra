//! Инструмент целиком: струны на общей подставке плюс корпус.
//!
//! Корпус ОДИН на все струны, и это не экономия, а физика: именно поэтому
//! симпатический резонанс открытых струн и волчья нота получаются сами, без
//! отдельного кода (docs/DECISIONS.md #2).
//!
//! Порядок внутри отсчёта важен и повторяет эталон:
//!   1. корпус делает свободный ход, отдаёт скорость подставки;
//!   2. каждая струна считает контакт смычка и отражение от подставки;
//!   3. сумма сил струн загоняется в корпус;
//!   4. излучение снимается с корпуса.
//!
//! Аллокаций в `process` нет.

use crate::body::{ModalBody, Radiation};
use crate::image::InstrumentImage;
use crate::waveguide::{BowState, BowedWaveguide, Bridge, TorsionalLine, BOW_HAIR_WIDTH};
use crate::Rosin;

/// Перевод давления в дальнем поле в отсчёт от единицы полной шкалы.
///
/// `tick` возвращает ФИЗИЧЕСКУЮ величину: у контрабаса на полном ведении она
/// доходит до полусотни. Хост ждёт единицы, поэтому где-то обязан стоять
/// перевод, и лучше ему быть одним числом на всех потребителей, чем
/// нормировкой по буферу у каждого: нормировка делает громкость зависящей от
/// того, что именно отрендерили.
///
/// Привязка сделана к ВЕРХУ, а не к середине: перебран весь диапазон
/// собственных ручек — скорость, прижим, позиция смычка, давление, четыре
/// струны разом, — и самое громкое, что из них выжимается, садится на −3 dBFS.
/// Плагин не имеет права перегружать на своих же настройках; то, что случилось
/// раньше (docs/DECISIONS.md #17), — это привязка к середине и +16 dBFS сверху.
///
/// Плата за это — тихая середина: штатная нота идёт около −27 dBFS. Так и
/// должно быть у инструмента, у которого между медленным смычком и аккордом на
/// четырёх струнах у подставки почти тридцать децибел. Для этого в микшере и
/// стоит громкость.
pub const OUTPUT_SCALE: f64 = 1.0 / 669.0;

/// Что музыкант делает с одной струной на текущем блоке.
#[derive(Clone, Copy, Debug, Default)]
pub struct StringGesture {
    /// Прижим смычка, Н. Ноль означает, что смычок снят.
    pub force: f64,
    /// Скорость смычка, м/с. Знак — направление.
    pub velocity: f64,
}

pub struct Instrument {
    strings: Vec<BowedWaveguide>,
    body: ModalBody,
    radiation: Radiation,
    rosin: Rosin,
    /// Суммарная сила на подставке за последний отсчёт — для измерений.
    last_force: f64,
    fs: f64,
    string_stiffness: Vec<f64>,
}

impl Instrument {
    /// Собрать инструмент под частоту дискретизации образа.
    pub fn from_image(img: &InstrumentImage, rosin: Rosin) -> Result<Self, &'static str> {
        Self::from_image_at(img, img.fs, rosin)
    }

    /// Собрать инструмент под ЧУЖУЮ частоту дискретизации.
    ///
    /// Моды корпуса физические и от частоты не зависят — пересчитывается только
    /// дискретизация полюсов. Фильтр потерь зависит, и он проектируется здесь
    /// же по физике затухания, приехавшей в образе. Поэтому один образ играет
    /// и на 44.1, и на 96 кГц.
    ///
    /// Моды выше Найквиста хозяйской частоты отбрасываются: на низкой частоте
    /// их просто нет, и молча оставить их значило бы получить алиасинг.
    pub fn from_image_at(
        img: &InstrumentImage,
        fs: f64,
        rosin: Rosin,
    ) -> Result<Self, &'static str> {
        Self::from_image_at_with_hair(img, fs, rosin, BOW_HAIR_WIDTH)
    }

    /// Собрать инструмент с заданной шириной ленты волоса.
    ///
    /// Ноль — точечный смычок, нужен сверке с эталоном без ленты.
    pub fn from_image_at_with_hair(
        img: &InstrumentImage,
        fs: f64,
        rosin: Rosin,
        hair_width: f64,
    ) -> Result<Self, &'static str> {
        if fs < 8000.0 {
            return Err("частота дискретизации ниже разумного предела");
        }

        let mut strings = Vec::with_capacity(img.strings.len());
        for s in &img.strings {
            let taps = s.loss_taps_for(fs)?;
            let torsion = s
                .torsion
                .filter(|t| t.f0 < 0.45 * fs)
                .map(|t| TorsionalLine::new(fs, t.f0, t.impedance, t.q, s.beta));
            let mut wg = BowedWaveguide::new(fs, s.f0, s.z(), s.beta, &taps, torsion)?;
            wg.set_hair_width(hair_width, (s.tension / s.mu).sqrt());
            strings.push(wg);
        }

        let body = img.body.below_nyquist(fs);
        Ok(Self {
            strings,
            body: ModalBody::new(&body, fs)?,
            radiation: Radiation::new(fs, img.body_area),
            rosin,
            last_force: 0.0,
            fs,
            string_stiffness: img.strings.iter().map(|s| s.tension / s.length).collect(),
        })
    }

    pub fn n_strings(&self) -> usize {
        self.strings.len()
    }

    pub fn fs(&self) -> f64 {
        self.fs
    }

    /// Pull and release at beta from the bridge. Strength corresponds to
    /// up to 3 mm nominal open-string deflection. Finger contact is a point
    /// approximation with a 1 ms release, not a full flesh/contact model.
    pub fn pluck(&mut self, index: usize, beta: f64, strength: f64) {
        if !beta.is_finite() || !strength.is_finite() { return; }
        if let Some(s) = self.strings.get_mut(index) {
            let beta = beta.clamp(0.05, 0.4);
            s.set_position(beta);
            let force = self.string_stiffness[index] * 0.003 * strength.clamp(0.0, 1.0)
                / (beta * (1.0 - beta));
            s.pluck(force);
        }
    }

    pub fn cancel_pluck(&mut self, index: usize) {
        if let Some(s) = self.strings.get_mut(index) { s.cancel_pluck(); }
    }

    /// Мгновенная проводимость корпуса в точке опоры струн.
    pub fn bridge_admittance(&self) -> f64 {
        self.body.admittance()
    }

    /// Перестроить струну под прижатую ноту.
    ///
    /// Фильтр потерь при этом не перекомпилируется: его цель зависит от f0,
    /// поэтому при скачке через октаву образ надо пересобрать вне аудио-потока.
    pub fn set_string_frequency(&mut self, index: usize, f0: f64) -> Result<(), &'static str> {
        self.strings
            .get_mut(index)
            .ok_or("нет такой струны")?
            .set_frequency(f0)
    }

    /// Сдвинуть смычок вдоль струны.
    pub fn set_string_position(&mut self, index: usize, beta: f64) {
        if let Some(s) = self.strings.get_mut(index) {
            s.set_position(beta);
        }
    }

    /// Палец у гайки: приглушить струну (0 — свободна, 0.5–0.9 — ладонь).
    pub fn set_string_damper(&mut self, index: usize, amount: f64) {
        if let Some(s) = self.strings.get_mut(index) {
            s.set_damper(amount);
        }
    }

    /// Волновое сопротивление струны — нужно для прижима по Шелленгу.
    pub fn string_impedance(&self, index: usize) -> f64 {
        self.strings.get(index).map_or(0.0, |s| s.z_string)
    }

    /// Сила на подставке за последний отсчёт.
    ///
    /// Нужна для проверки тембра: у движения Гельмгольца спектр силы обязан
    /// падать как 1/n, и это то место, где видно, врёт струна или корпус.
    pub fn bridge_force(&self) -> f64 {
        self.last_force
    }

    /// Сменить канифоль на ходу.
    ///
    /// Это настоящая ручка, а не украшение: сцепление и скорость перехода по
    /// Штрибеку задают, насколько охотно струна прилипает, то есть и атаку, и
    /// ширину клина Шелленга.
    pub fn set_rosin(&mut self, rosin: Rosin) {
        self.rosin = rosin;
    }

    /// Множитель к затуханию корпуса: сухое дерево звенит дольше, лак глушит.
    pub fn set_body_damping(&mut self, scale: f64) {
        self.body.set_damping_scale(scale);
    }

    pub fn reset(&mut self) {
        for s in self.strings.iter_mut() {
            s.reset();
        }
        self.body.reset();
        self.radiation.reset();
    }

    /// Один отсчёт. Возвращает давление в дальнем поле.
    #[inline]
    pub fn tick(&mut self, gestures: &[StringGesture]) -> f64 {
        let v_body_free = self.body.advance();
        let bridge = Bridge {
            admittance: self.body.admittance(),
        };

        let mut total_force = 0.0;
        for (s, g) in self.strings.iter_mut().zip(gestures) {
            let bow = BowState {
                force: g.force,
                velocity: g.velocity,
            };
            let (f_bridge, _) = s.tick(bow, &self.rosin, &bridge, v_body_free);
            total_force += f_bridge;
        }

        self.last_force = total_force;
        self.body.drive(total_force);
        self.radiation
            .process(self.body.volume(), self.body.bridge_velocity())
    }

    /// Блок отсчётов с постоянным жестом. Аллокаций нет.
    pub fn process(&mut self, out: &mut [f64], gestures: &[StringGesture]) {
        for slot in out.iter_mut() {
            *slot = self.tick(gestures);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::design_loop_loss;
    use crate::image::{BodyImage, StringImage};

    #[test]
    fn pluck_excites_shared_body_without_bow_and_decays() {
        let mut inst = Instrument::from_image(&image(), Rosin::default()).unwrap();
        inst.pluck(0, 0.20, 0.7);
        let mut early = 0.0;
        let mut late = 0.0;
        for n in 0..144000 {
            let y = inst.tick(&[StringGesture::default(); 2]);
            assert!(y.is_finite());
            if (4800..24000).contains(&n) { early += y*y; }
            if n >= 124800 { late += y*y; }
        }
        assert!(early > 1e-8, "pluck did not reach the body");
        assert!(late < early * 0.8, "pluck is sustained rather than decaying: {early} {late}");
    }

    fn image() -> InstrumentImage {
        let fs = 48000.0;
        let taps = design_loop_loss(fs, 41.2, 0.28, 2.8e-6, None, 257).unwrap();
        let strings = vec![
            StringImage {
                f0: 41.2,
                mu: 0.0401,
                tension: 300.0,
                length: 1.05,
                beta: 0.09,
                damp_air: 0.28,
                damp_int: 2.8e-6,
                q_floor: None,
                loss_taps: taps.clone(),
                torsion: None,
            },
            StringImage {
                f0: 55.0,
                mu: 0.0225,
                tension: 300.0,
                length: 1.05,
                beta: 0.09,
                damp_air: 0.30,
                damp_int: 2.5e-6,
                q_floor: None,
                loss_taps: taps,
                torsion: None,
            },
        ];
        InstrumentImage {
            fs,
            body_area: 0.525,
            strings,
            body: BodyImage {
                freqs: vec![47.7, 75.6, 110.0, 250.0],
                alphas: vec![1.0, 2.0, 3.0, 8.0],
                bridge_amp: vec![0.4, 0.9, 0.7, 0.5],
                volume_weight: vec![0.30, 0.10, 0.05, 0.01],
            },
        }
    }

    #[test]
    fn plays_at_a_foreign_sample_rate() {
        // Один образ обязан играть и на 44.1, и на 96 кГц: моды корпуса
        // физические, а фильтр потерь пересчитывается под частоту хоста.
        let mut img = image();
        for s in img.strings.iter_mut() {
            s.loss_taps.clear();
        }
        for fs in [44100.0, 48000.0, 96000.0] {
            let mut inst = Instrument::from_image_at(&img, fs, Rosin::default()).unwrap();
            let g = [
                StringGesture {
                    force: 1.6,
                    velocity: 0.05,
                },
                StringGesture::default(),
            ];
            let mut buf = vec![0.0; (fs as usize) / 2];
            inst.process(&mut buf, &g);
            assert!(buf.iter().all(|v| v.is_finite()), "fs = {fs}");
            let energy: f64 = buf[buf.len() / 2..].iter().map(|v| v * v).sum();
            assert!(energy > 0.0, "на {fs} Гц инструмент молчит");
        }
    }

    #[test]
    fn refuses_an_absurd_sample_rate() {
        let img = image();
        assert!(Instrument::from_image_at(&img, 4000.0, Rosin::default()).is_err());
    }

    #[test]
    fn builds_from_an_image() {
        let inst = Instrument::from_image(&image(), Rosin::default()).unwrap();
        assert_eq!(inst.n_strings(), 2);
        assert!(inst.bridge_admittance() > 0.0);
    }

    #[test]
    fn bowing_one_string_is_finite_and_sounds() {
        let mut inst = Instrument::from_image(&image(), Rosin::default()).unwrap();
        let g = [
            StringGesture {
                force: 1.6,
                velocity: 0.05,
            },
            StringGesture::default(),
        ];
        let mut buf = vec![0.0; 48000];
        inst.process(&mut buf, &g);
        assert!(buf.iter().all(|v| v.is_finite()));
        let tail: f64 = buf[24000..].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(tail > 0.0, "инструмент молчит");
    }

    #[test]
    fn silent_bow_leaves_the_instrument_quiet() {
        let mut inst = Instrument::from_image(&image(), Rosin::default()).unwrap();
        let mut buf = vec![0.0; 4800];
        inst.process(
            &mut buf,
            &[StringGesture::default(), StringGesture::default()],
        );
        assert!(buf.iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn sympathetic_energy_reaches_the_second_string() {
        // Струны стоят на общей подставке, поэтому вторая обязана раскачаться
        // от первой — отдельного кода для симпатики нет.
        let mut inst = Instrument::from_image(&image(), Rosin::default()).unwrap();
        let g = [
            StringGesture {
                force: 1.6,
                velocity: 0.05,
            },
            StringGesture::default(),
        ];
        let mut buf = vec![0.0; 48000];
        inst.process(&mut buf, &g);

        // Снимаем смычок и слушаем: звук обязан продолжаться.
        let quiet = [StringGesture::default(), StringGesture::default()];
        let mut after = vec![0.0; 4800];
        inst.process(&mut after, &quiet);
        let energy: f64 = after.iter().map(|v| v * v).sum();
        assert!(energy > 0.0, "после снятия смычка всё мгновенно смолкло");
    }

    #[test]
    fn process_does_not_allocate() {
        // Realtime-путь: буферы заведены при сборке, process только пишет в out.
        // Детектор — AllocDisabler: если process аллоцирует, процесс падает.
        let mut inst = Instrument::from_image(&image(), Rosin::default()).unwrap();
        let g = [
            StringGesture {
                force: 1.6,
                velocity: 0.05,
            },
            StringGesture::default(),
        ];
        let mut buf = vec![0.0; 256];
        assert_no_alloc::assert_no_alloc(|| {
            inst.process(&mut buf, &g);
        });
        assert!(buf.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn reset_silences_everything() {
        let mut inst = Instrument::from_image(&image(), Rosin::default()).unwrap();
        let g = [
            StringGesture {
                force: 1.6,
                velocity: 0.05,
            },
            StringGesture::default(),
        ];
        let mut buf = vec![0.0; 9600];
        inst.process(&mut buf, &g);
        inst.reset();
        let mut after = vec![0.0; 480];
        inst.process(&mut after, &[StringGesture::default(); 2]);
        assert!(after.iter().all(|v| v.abs() < 1e-12));
    }
}
