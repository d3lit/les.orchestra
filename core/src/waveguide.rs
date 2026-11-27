//! Волноводная струна под смычком — realtime-путь arco.
//!
//! Почему волновод, а не модальный банк: в петле стоит ЧИСТАЯ ЗАДЕРЖКА, и угол
//! Гельмгольца, отражаясь от подставки, возвращается ровно через период — его
//! приход и запускает следующий срыв. Модальная сумма содержит эту задержку
//! неявно, но при усечении ряда край банка звенит (docs/DECISIONS.md #4–#6).
//!
//! Схема:
//!
//! ```text
//!  гайка |<-- участок A, (1-beta)L -->| смычок |<-- участок B, beta L -->| подставка
//! ```
//!
//! `beta` отсчитывается ОТ ПОДСТАВКИ.
//!
//! Порт `lab/orch/waveguide.py`; сверяется с эталоном отсчёт в отсчёт.
//! Аллокаций в `process` нет: все буферы заводятся при сборке.

use crate::friction::{self, Rosin};

/// Линия задержки с дробным считыванием (интерполяция Лагранжа 3-го порядка).
///
/// Лагранж, а не всепропускающий: при плавном изменении длины (глиссандо,
/// смена позиции смычка) всепропускающий даёт переходные выбросы.
pub struct DelayLine {
    buf: Vec<f64>,
    w: usize,
}

impl DelayLine {
    pub fn new(max_delay: f64) -> Self {
        let n = max_delay.ceil() as usize + 8;
        Self {
            buf: vec![0.0; n],
            w: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, x: f64) {
        self.w += 1;
        if self.w >= self.buf.len() {
            self.w = 0;
        }
        self.buf[self.w] = x;
    }

    #[inline]
    pub fn read(&self, delay: f64) -> f64 {
        let base = delay.floor() as i64 - 1;
        let d = delay - base as f64;
        let h0 = -(d - 1.0) * (d - 2.0) * (d - 3.0) / 6.0;
        let h1 = d * (d - 2.0) * (d - 3.0) / 2.0;
        let h2 = -d * (d - 1.0) * (d - 3.0) / 2.0;
        let h3 = d * (d - 1.0) * (d - 2.0) / 6.0;
        let n = self.buf.len() as i64;
        let w = self.w as i64;
        let at = |age: i64| self.buf[(((w - age) % n + n) % n) as usize];
        h0 * at(base) + h1 * at(base + 1) + h2 * at(base + 2) + h3 * at(base + 3)
    }

    pub 
    fn reset(&mut self) {
        self.buf.iter_mut().for_each(|v| *v = 0.0);
    }
}

/// Потери за один обход петли — линейно-фазовый КИХ по всей полосе.
///
/// Однополюсного фильтра здесь категорически не хватает, и это стоило вехи:
/// у басовой струны петлевое усиление падает с 0.993 на основном тоне до 0.33
/// на 4 кГц и почти до нуля на 20 кГц. Подогнанный по паре низких точек
/// однополюсный даёт на Найквисте 0.98, верх в петле не умирает, и единая фаза
/// скольжения рассыпается на десятки микросрывов (docs/DECISIONS.md #6).
///
/// Коэффициенты считает компилятор инструмента; ядро их только применяет.
pub struct LoopLoss {
    taps: Vec<f64>,
    hist: Vec<f64>,
    p: usize,
    /// Групповая задержка, сэмплы. Вычитается из длины линии, иначе уедет строй.
    pub delay: f64,
}

impl LoopLoss {
    pub fn from_taps(taps: &[f64]) -> Result<Self, &'static str> {
        if taps.len() < 3 || taps.len().is_multiple_of(2) {
            return Err("фильтр потерь: нужен нечётный порядок не меньше трёх");
        }
        let n = taps.len();
        Ok(Self {
            taps: taps.to_vec(),
            hist: vec![0.0; 2 * n],
            p: n - 1,
            delay: (n - 1) as f64 / 2.0,
        })
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let n = self.taps.len();
        self.p = if self.p == 0 { n - 1 } else { self.p - 1 };
        self.hist[self.p] = x;
        self.hist[self.p + n] = x;
        let mut acc = 0.0;
        for (t, h) in self.taps.iter().zip(&self.hist[self.p..self.p + n]) {
            acc += t * h;
        }
        acc
    }

    pub fn reset(&mut self) {
        self.hist.iter_mut().for_each(|v| *v = 0.0);
    }
}

/// Торсионная волна струны — демпфер прямо в точке контакта.
///
/// Сила трения не только тянет струну вбок, но и крутит её. Кручение бежит в
/// разы быстрее поперечной волны и быстро гаснет, поэтому работает как
/// демпфер: без него захват движения Гельмгольца занимает десятки периодов,
/// с ним — единицы (docs/DECISIONS.md #9).
///
/// Терминации ЗАЩЕМЛЁННЫЕ (отражение со знаком минус): у гайки струна намотана
/// на колок, у подставки прижата. Со свободными концами она бесконечно
/// закручивается и вообще перестаёт срываться.
pub struct TorsionalLine {
    a_right: DelayLine,
    a_left: DelayLine,
    b_right: DelayLine,
    b_left: DelayLine,
    len_a: f64,
    len_b: f64,
    loop_gain: f64,
    pub admittance: f64,
    t_a: f64,
    t_b: f64,
}

impl TorsionalLine {
    pub fn new(fs: f64, f0_torsion: f64, impedance: f64, q: f64, beta: f64) -> Self {
        let half = fs / f0_torsion / 2.0;
        let len_b = (beta * half).max(2.0);
        let len_a = (half - len_b).max(2.0);
        Self {
            a_right: DelayLine::new(half),
            a_left: DelayLine::new(half),
            b_right: DelayLine::new(half),
            b_left: DelayLine::new(half),
            len_a,
            len_b,
            loop_gain: (-std::f64::consts::PI / q.max(1.0)).exp(),
            admittance: 1.0 / (2.0 * impedance),
            t_a: 0.0,
            t_b: 0.0,
        }
    }

    #[inline]
    fn free_velocity(&mut self) -> f64 {
        self.t_a = self.a_right.read(self.len_a);
        self.t_b = self.b_left.read(self.len_b);
        self.t_a + self.t_b
    }

    #[inline]
    fn step(&mut self, force: f64) {
        let half = force * self.admittance;
        self.b_right.push(self.t_a + half);
        self.a_left.push(self.t_b + half);
        self.b_left
            .push(-self.loop_gain * self.b_right.read(self.len_b));
        self.a_right
            .push(-self.loop_gain * self.a_left.read(self.len_a));
    }

    pub fn reset(&mut self) {
        for line in [
            &mut self.a_right,
            &mut self.a_left,
            &mut self.b_right,
            &mut self.b_left,
        ] {
            line.reset();
        }
        self.t_a = 0.0;
        self.t_b = 0.0;
    }
}

/// Ширина ленты волоса контрабасового смычка, м. Типичные 10–16 мм.
pub const BOW_HAIR_WIDTH: f64 = 0.014;

/// Жёсткость ленты как одной пружины, Н/м.
///
/// Обратный Эйлер даёт добавку `Y_h = 1/(k Δt) ≈ 0.019` при 48 кГц. Мягче —
/// Гельмгольц не держится; жёстче — пружина вырождается в точечный контакт.
pub const HAIR_STIFFNESS: f64 = 2.5e6;

#[inline]
fn hair_load(v_bow: f64, v_free: f64, z: f64, k: f64, dt: f64, y: f64) -> (f64, f64) {
    if k <= 0.0 {
        (v_bow - v_free, y)
    } else {
        (v_bow - v_free + z / dt, y + 1.0 / (k * dt))
    }
}

/// Сколько контактных точек занимает пятно ширины `width_m` на струне.
pub fn hair_points(width_m: f64, wave_speed: f64, fs: f64) -> usize {
    if width_m <= 0.0 || wave_speed <= 0.0 || fs <= 0.0 {
        1
    } else {
        ((width_m / wave_speed * fs).round() as i64).max(1) as usize
    }
}

/// Взаимное (пассивное) распределённое пятно смычка конечной ширины.
///
/// Пятно занимает `N = w/c·fs` отсчётов бегущей волны с колоколообразным
/// профилем давления волоса `w_i ~ sin(pi(i+1)/(N+1))`, `sum w_i = 1`.
/// Скорость струны под пятном считывается сопряжённым оператором `J^T v`,
/// единый решатель Штрибека с релаксацией сдвига пучка волоса считает полную
/// силу трения `F`, а впрыск `J F` распределяет её по тем же весам `w_i`.
/// Сопряжённость чтения и впрыска гарантирует строгую пассивность и исключает
/// каскадный микросрыв крайних волосков на приходе крутой ступеньки от подставки.
struct WideBow {
    y: f64,
    push_gain: f64,
    k: f64,
    dt: f64,
    w: Vec<f64>,
    r: Vec<f64>,
    l: Vec<f64>,
    p_hist: Vec<f64>,
    v_rel: Vec<f64>,
    force: Vec<f64>,
    z: f64,
}

impl WideBow {
    fn contact(&self, total_force: f64) -> friction::Contact {
        let v_rel = self.v_rel.iter().sum::<f64>() / self.v_rel.len() as f64;
        friction::Contact {
            force: total_force,
            v_rel,
            sticking: v_rel.abs() < 1e-12,
        }
    }
    fn new(n: usize, y: f64, push_gain: f64, k: f64, dt: f64) -> Self {
        let n = n.max(1);
        let mut w = Vec::with_capacity(n);
        let mut w_sum = 0.0;
        for i in 0..n {
            let wi = (std::f64::consts::PI * (i + 1) as f64 / (n + 1) as f64).sin();
            w.push(wi);
            w_sum += wi;
        }
        for wi in &mut w {
            *wi /= w_sum;
        }
        Self {
            y,
            push_gain,
            k,
            dt,
            w,
            r: vec![0.0; n],
            l: vec![0.0; n],
            p_hist: vec![0.0; n],
            v_rel: vec![0.0; n],
            force: vec![0.0; n],
            z: 0.0,
        }
    }

    fn n(&self) -> usize {
        self.r.len()
    }

    fn reset(&mut self) {
        self.r.fill(0.0);
        self.l.fill(0.0);
        self.p_hist.fill(0.0);
        self.v_rel.fill(0.0);
        self.force.fill(0.0);
        self.z = 0.0;
    }

    fn step(
        &mut self,
        v_from_nut: f64,
        v_from_bridge: f64,
        v_bow: f64,
        force_n: f64,
        rosin: &Rosin,
    ) -> (f64, f64, f64) {
        let n = self.r.len();
        if n > 1 {
            self.r.copy_within(..n - 1, 1);
            self.l.copy_within(1.., 0);
            self.p_hist.copy_within(..n - 1, 1);
        }
        self.r[0] = v_from_nut;
        self.l[n - 1] = v_from_bridge;

        let mut v_free = 0.0;
        for i in 0..n {
            v_free += self.w[i] * (self.r[i] + self.l[i]);
        }

        let (dv, y_eff) = if self.k <= 0.0 {
            (v_bow - v_free, self.y)
        } else {
            (
                v_bow - v_free + self.z / self.dt,
                self.y + 1.0 / (self.k * self.dt),
            )
        };

        let c = friction::solve(dv, force_n, y_eff, rosin, self.v_rel[0]);
        self.v_rel.fill(c.v_rel);
        if self.k > 0.0 {
            self.z = c.force / self.k;
        }

        for i in 0..n {
            self.force[i] = c.force * self.w[i];
        }
        self.p_hist[0] = c.force * self.push_gain;
        let mut push_smooth = 0.0;
        for i in 0..n {
            push_smooth += self.w[i] * self.p_hist[i];
        }

        let to_bridge = self.r[n - 1] + push_smooth;
        let to_nut = self.l[0] + push_smooth;
        (to_bridge, to_nut, c.force)
    }
}

/// Стык струны с корпусом.
///
/// Непрерывность скорости: `v = v_in + v_out`; сила струны на корпус
/// `f = Z (v_in − v_out)`; корпус: `v = v_free + Y f`. При `Y = 0` подставка
/// жёсткая и `v_out = −v_in`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bridge {
    pub admittance: f64,
}

impl Bridge {
    #[inline]
    pub fn reflect(&self, v_in: f64, z_string: f64, v_body_free: f64) -> f64 {
        let yz = self.admittance * z_string;
        (v_body_free + v_in * (yz - 1.0)) / (1.0 + yz)
    }
}

/// Жест смычка на текущем отсчёте.
#[derive(Clone, Copy, Debug)]
pub struct BowState {
    pub force: f64,
    pub velocity: f64,
}

/// Струна между гайкой и подставкой со смычком в точке `beta` от подставки.
pub struct BowedWaveguide {
    a_right: DelayLine,
    a_left: DelayLine,
    b_right: DelayLine,
    b_left: DelayLine,
    loss: LoopLoss,
    torsion: Option<TorsionalLine>,
    pub z_string: f64,
    /// Поперечная проводимость — ровно 1/(2Z), без усечения и поправок.
    pub admittance: f64,
    /// Проводимость, которую видит решатель трения: поверхность струны движется
    /// и поперечно, и от кручения.
    pub contact_admittance: f64,
    round_trip: f64,
    beta: f64,
    len_a: f64,
    len_b: f64,
    prev_v_rel: f64,
    fs: f64,
    /// Наибольшая задержка, под которую заведены буферы: ниже этого строя не уйти.
    max_delay: f64,
    hair: WideBow,
    hair_width: f64,
    hair_k: f64,
    hair_z: f64,
    /// Глушилка у гайки: доля поглощения за оборот, 0 — струна свободна.
    damper: f64,
    /// Finger loading force, applied at the contact port before release.
    pluck_force: f64,
    pluck_age: usize,
    pluck_load: usize,
    pluck_release: usize,
}

impl BowedWaveguide {
    pub fn new(
        fs: f64,
        f0: f64,
        z_string: f64,
        beta: f64,
        loss_taps: &[f64],
        torsion: Option<TorsionalLine>,
    ) -> Result<Self, &'static str> {
        let loss = LoopLoss::from_taps(loss_taps)?;
        let round_trip = fs / f0;
        let beta = beta.clamp(0.01, 0.45);
        // Задержка фильтра вычитается ТОЛЬКО из участка у гайки, где фильтр и
        // стоит. Путь смычок→подставка физический, и делить по beta уже
        // укороченную полупетлю нельзя: эффективная позиция смычка тогда
        // становится beta*(1 − задержка/период), а с ней уезжает и длительность
        // фазы скольжения, то есть доля прилипания.
        let len_b = (beta * round_trip / 2.0).max(2.0);
        let len_a = ((round_trip - loss.delay) / 2.0 - len_b).max(2.0);

        let admittance = 1.0 / (2.0 * z_string);
        let contact_admittance = admittance + torsion.as_ref().map_or(0.0, |t| t.admittance);
        // Запас по буферам: струну можно приспустить на кварту ниже номинала.
        let buf = round_trip / 2.0 * 1.35;

        Ok(Self {
            a_right: DelayLine::new(buf),
            a_left: DelayLine::new(buf),
            b_right: DelayLine::new(buf),
            b_left: DelayLine::new(buf),
            loss,
            torsion,
            z_string,
            admittance,
            contact_admittance,
            round_trip,
            beta,
            len_a,
            len_b,
            prev_v_rel: 0.0,
            fs,
            max_delay: buf,
            hair: WideBow::new(1, contact_admittance, admittance, HAIR_STIFFNESS, 1.0 / fs),
            hair_width: 0.0,
            hair_k: HAIR_STIFFNESS,
            hair_z: 0.0,
            damper: 0.0,
            pluck_force: 0.0,
            pluck_age: 0,
            pluck_load: 1,
            pluck_release: 1,
        })
    }

    /// Палец у гайки: доля энергии, снимаемой за оборот. 0 — струна свободна,
    /// 0.5–0.9 — ладонь приглушает. Басист глушит струну, когда снимает смычок
    /// или перехватывает её новой нотой; без этого звенящая струна тащит
    /// корпус за собой и инструмент «не спадает» после конца фразы.
    pub fn set_damper(&mut self, amount: f64) {
        self.damper = amount.clamp(0.0, 0.95);
    }

    /// Включить ленту волоса конечной ширины. Ноль — точечный смычок.
    ///
    /// Пятно занимает `N = w/c·fs` отсчётов пути; их вычитают поровну из
    /// обоих участков, иначе строй уедет. Буферы пятна заводятся здесь,
    /// в `tick` аллокаций нет.
    pub fn set_hair_width(&mut self, width_m: f64, wave_speed: f64) {
        self.hair_width = width_m.max(0.0);
        let n = if self.hair_width <= 0.0 {
            1
        } else {
            hair_points(self.hair_width, wave_speed, self.fs)
        };
        self.hair = WideBow::new(
            n,
            self.contact_admittance,
            self.admittance,
            self.hair_k,
            1.0 / self.fs,
        );
        self.apply_lengths();
    }

    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Finite finger pull followed by release, in newtons. The force enters
    /// both travelling waves, so radiation and sympathetic coupling remain
    /// the same as for arco. Loading lasts two periods; no sample is replayed.
    pub fn pluck(&mut self, force: f64) {
        self.pluck_force = if force.is_finite() { force.clamp(0.0, 12.0) } else { 0.0 };
        self.pluck_age = 0;
        self.pluck_load = (2.0 * self.round_trip).round().max(1.0) as usize;
        self.pluck_release = (0.001 * self.fs).round().max(1.0) as usize;
    }

    pub fn cancel_pluck(&mut self) { self.pluck_force = 0.0; }

    fn finger_force(&mut self) -> f64 {
        if self.pluck_force == 0.0 { return 0.0; }
        let age = self.pluck_age;
        self.pluck_age += 1;
        if age < self.pluck_load {
            let t = (2.0 * age as f64 / self.pluck_load as f64).min(1.0);
            self.pluck_force * 0.5 * (1.0 - (std::f64::consts::PI * t).cos())
        } else if age < self.pluck_load + self.pluck_release {
            let t = (age - self.pluck_load) as f64 / self.pluck_release as f64;
            self.pluck_force * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())
        } else {
            self.pluck_force = 0.0;
            0.0
        }
    }

    pub fn len_a(&self) -> f64 {
        self.len_a
    }

    pub fn len_b(&self) -> f64 {
        self.len_b
    }

    pub fn round_trip(&self) -> f64 {
        self.round_trip
    }

    /// Перестроить струну: прижим пальца, глиссандо, смена строя.
    ///
    /// Меняются только длины линий; фильтр потерь остаётся прежним. Это
    /// приближение: цель фильтра зависит от `f0`. Для прижима в пределах позиции
    /// расхождение мало, для скачка через октаву — заметно, и тогда фильтр надо
    /// перекомпилировать вне аудио-потока.
    pub fn set_frequency(&mut self, f0: f64) -> Result<(), &'static str> {
        if f0 <= 0.0 {
            return Err("частота должна быть положительной");
        }
        let round_trip = self.fs / f0;
        let len_b = (self.beta * round_trip / 2.0).max(2.0);
        let len_a = ((round_trip - self.loss.delay) / 2.0 - len_b).max(2.0);
        if len_a + len_b + 8.0 > self.max_delay {
            return Err("строй ниже того, под который заведены буферы");
        }
        self.round_trip = round_trip;
        self.apply_lengths();
        Ok(())
    }

    /// Сдвинуть смычок вдоль струны, не меняя строя.
    pub fn set_position(&mut self, beta: f64) {
        self.beta = beta.clamp(0.01, 0.45);
        self.apply_lengths();
    }

    fn apply_lengths(&mut self) {
        let shrink = if self.hair_width > 0.0 && self.hair.n() > 1 {
            self.hair.n() as f64 / 2.0
        } else {
            0.0
        };
        self.len_b = (self.beta * self.round_trip / 2.0 - shrink).max(2.0);
        self.len_a = ((self.round_trip - self.loss.delay) / 2.0 - 2.0 * shrink - self.len_b).max(2.0);
    }

    pub fn reset(&mut self) {
        for line in [
            &mut self.a_right,
            &mut self.a_left,
            &mut self.b_right,
            &mut self.b_left,
        ] {
            line.reset();
        }
        self.loss.reset();
        if let Some(t) = self.torsion.as_mut() {
            t.reset();
        }
        self.hair.reset();
        self.prev_v_rel = 0.0;
        self.hair_z = 0.0;
        self.cancel_pluck();
    }

    /// Один отсчёт. Возвращает (сила на подставке, состояние контакта).
    #[inline]
    pub fn tick(
        &mut self,
        bow: BowState,
        rosin: &Rosin,
        bridge: &Bridge,
        v_body_free: f64,
    ) -> (f64, friction::Contact) {
        let v_a = self.a_right.read(self.len_a);
        let v_b = self.b_left.read(self.len_b);
        let v_t = self.torsion.as_mut().map_or(0.0, |t| t.free_velocity());

        let (contact, inj_bridge, inj_nut) = if self.hair_width > 0.0 {
            let (to_bridge, to_nut, total) =
                self.hair
                    .step(v_a, v_b + v_t, bow.velocity, bow.force, rosin);
            (
                self.hair.contact(total),
                to_bridge - v_t,
                to_nut,
            )
        } else {
            let dt = 1.0 / self.fs;
            let (dv, y_eff) = hair_load(
                bow.velocity,
                v_a + v_b + v_t,
                self.hair_z,
                self.hair_k,
                dt,
                self.contact_admittance,
            );
            let contact = friction::solve(dv, bow.force, y_eff, rosin, self.prev_v_rel);
            self.prev_v_rel = contact.v_rel;
            if self.hair_k > 0.0 {
                self.hair_z = contact.force / self.hair_k;
            }
            let half = contact.force * self.admittance;
            (contact, v_a + half, v_b + half)
        };

        let finger = self.finger_force() * self.admittance;
        self.b_right.push(inj_bridge + finger);
        self.a_left.push(inj_nut + finger);
        if let Some(t) = self.torsion.as_mut() {
            t.step(contact.force);
        }

        let v_in = self.b_right.read(self.len_b);
        let v_out = bridge.reflect(v_in, self.z_string, v_body_free);
        self.b_left.push(v_out);

        let nut_in = self.a_left.read(self.len_a);
        let reflected = -self.loss.process(nut_in) * (1.0 - self.damper);
        self.a_right.push(reflected);

        (self.z_string * (v_in - v_out), contact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_taps() -> Vec<f64> {
        let mut t = vec![0.0; 65];
        t[32] = 0.999;
        t
    }

    #[test]
    fn delay_line_reproduces_integer_delays() {
        let mut d = DelayLine::new(64.0);
        for i in 0..200 {
            d.push(if i == 0 { 1.0 } else { 0.0 });
            if i == 20 {
                assert!((d.read(20.0) - 1.0).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn fractional_delay_interpolates_between_samples() {
        let mut d = DelayLine::new(64.0);
        for i in 0..100 {
            d.push(i as f64);
        }
        let exact = d.read(10.0);
        let half = d.read(10.5);
        assert!(half < exact && half > d.read(11.0));
    }

    #[test]
    fn loop_length_matches_the_pitch() {
        let wg = BowedWaveguide::new(48000.0, 41.2, 3.47, 0.0909, &flat_taps(), None).unwrap();
        let total = 2.0 * (wg.len_a() + wg.len_b()) + 32.0;
        assert!((total - 48000.0 / 41.2).abs() < 1e-9);
    }

    #[test]
    fn bow_position_is_measured_on_the_physical_string() {
        // Именно 2*len_b / период, а не доля от полупетли: фаза скольжения
        // длится ровно обход угла до подставки и обратно.
        let round_trip = 48000.0 / 41.2;
        for beta in [0.05, 0.12, 0.25] {
            let wg = BowedWaveguide::new(48000.0, 41.2, 3.47, beta, &flat_taps(), None).unwrap();
            let got = 2.0 * wg.len_b() / round_trip;
            assert!((got - beta).abs() < 1e-9, "beta = {beta}");
        }
    }

    #[test]
    fn admittance_is_exactly_the_wave_value() {
        let wg = BowedWaveguide::new(48000.0, 41.2, 3.47, 0.0909, &flat_taps(), None).unwrap();
        assert!((wg.admittance - 1.0 / (2.0 * 3.47)).abs() < 1e-15);
    }

    #[test]
    fn torsion_only_adds_to_the_contact_admittance() {
        let t = TorsionalLine::new(48000.0, 200.0, 8.0, 100.0, 0.0909);
        let y_t = t.admittance;
        let wg = BowedWaveguide::new(48000.0, 41.2, 3.47, 0.0909, &flat_taps(), Some(t)).unwrap();
        assert!((wg.contact_admittance - wg.admittance - y_t).abs() < 1e-15);
        assert!(wg.contact_admittance > wg.admittance);
    }

    #[test]
    fn retuning_keeps_the_bow_position() {
        let mut wg = BowedWaveguide::new(48000.0, 41.2, 3.47, 0.09, &flat_taps(), None).unwrap();
        wg.set_frequency(55.0).unwrap();
        let round_trip = 48000.0 / 55.0;
        assert!((2.0 * wg.len_b() / round_trip - 0.09).abs() < 1e-9);
        assert!((2.0 * (wg.len_a() + wg.len_b()) + 32.0 - round_trip).abs() < 1e-9);
    }

    #[test]
    fn retuning_too_low_is_refused_instead_of_corrupting_the_buffer() {
        let mut wg = BowedWaveguide::new(48000.0, 41.2, 3.47, 0.09, &flat_taps(), None).unwrap();
        assert!(wg.set_frequency(20.0).is_err());
        assert!(wg.set_frequency(0.0).is_err());
        // Отказ не должен испортить состояние: прежний строй на месте.
        assert!((wg.round_trip() - 48000.0 / 41.2).abs() < 1e-9);
    }

    #[test]
    fn moving_the_bow_keeps_the_loop_length() {
        let mut wg = BowedWaveguide::new(48000.0, 41.2, 3.47, 0.09, &flat_taps(), None).unwrap();
        let before = 2.0 * (wg.len_a() + wg.len_b()) + 32.0;
        wg.set_position(0.20);
        let after = 2.0 * (wg.len_a() + wg.len_b()) + 32.0;
        assert!((before - after).abs() < 1e-9);
        assert!((2.0 * wg.len_b() / wg.round_trip() - 0.20).abs() < 1e-9);
    }

    #[test]
    fn rigid_bridge_inverts_the_wave() {
        let b = Bridge::default();
        assert!((b.reflect(0.7, 3.47, 0.0) + 0.7).abs() < 1e-15);
    }

    #[test]
    fn compliant_bridge_absorbs() {
        let rigid = Bridge { admittance: 0.0 }.reflect(1.0, 3.47, 0.0);
        let soft = Bridge { admittance: 0.02 }.reflect(1.0, 3.47, 0.0);
        assert!(soft.abs() < rigid.abs());
    }

    #[test]
    fn bowing_stays_finite_and_bounded() {
        let mut wg = BowedWaveguide::new(48000.0, 41.2, 3.47, 0.0909, &flat_taps(), None).unwrap();
        let rosin = Rosin::default();
        let bridge = Bridge::default();
        let mut peak: f64 = 0.0;
        for _ in 0..48000 {
            let (f_bridge, c) = wg.tick(
                BowState {
                    force: 4.0,
                    velocity: 0.05,
                },
                &rosin,
                &bridge,
                0.0,
            );
            assert!(f_bridge.is_finite() && c.force.is_finite());
            assert!(c.force.abs() <= 0.85 * 4.0 * 1.0001);
            peak = peak.max(f_bridge.abs());
        }
        assert!(peak > 0.0);
    }

    #[test]
    fn hair_point_count_is_width_over_sample_of_the_wave() {
        // N = round(w / c * fs). У E1 c ≈ 86.5 м/с, 14 мм на 48 кГц — 8 точек.
        let c = (300.0 / 0.0401_f64).sqrt();
        assert_eq!(hair_points(0.014, c, 48000.0), 8);
        assert_eq!(hair_points(0.0, c, 48000.0), 1);
        assert_eq!(hair_points(-1.0, c, 48000.0), 1);
    }

    #[test]
    fn one_hair_point_injects_like_a_point_contact() {
        let y_contact = 0.144;
        let y_trans = 0.144;
        let rosin = Rosin::default();
        let mut hair = WideBow::new(1, y_contact, y_trans, 0.0, 1.0 / 48000.0);
        let v_a = 0.10;
        let v_b = 0.20;
        let v_bow = 0.05;
        let force_n = 4.0;
        let (to_bridge, to_nut, total) = hair.step(v_a, v_b, v_bow, force_n, &rosin);
        let c = friction::solve(v_bow - (v_a + v_b), force_n, y_contact, &rosin, 0.0);
        assert!((total - c.force).abs() < 1e-15);
        assert!((to_bridge - (v_a + c.force * y_trans)).abs() < 1e-15);
        assert!((to_nut - (v_b + c.force * y_trans)).abs() < 1e-15);
    }

    #[test]
    fn hair_spring_follows_the_compliant_load_line() {
        let y = 0.144;
        let k = HAIR_STIFFNESS;
        let dt = 1.0 / 48000.0;
        let rosin = Rosin::default();
        let mut hair = WideBow::new(1, y, y, k, dt);
        let v_free = 0.30;
        let v_bow = 0.05;
        let (_, _, total) = hair.step(0.10, 0.20, v_bow, 4.0, &rosin);
        // z starts at 0, so dv = v_bow - v_free, Y = y + 1/(k dt)
        let (dv, y_eff) = hair_load(v_bow, v_free, 0.0, k, dt, y);
        let c = friction::solve(dv, 4.0, y_eff, &rosin, 0.0);
        assert!((total - c.force).abs() < 1e-12);
        assert!((hair.z - total / k).abs() < 1e-15);
    }

    #[test]
    fn a_wide_spot_shrinks_both_delay_sections() {
        let mut wg = BowedWaveguide::new(48000.0, 41.2, 3.47, 0.0909, &flat_taps(), None).unwrap();
        let len_a = wg.len_a();
        let len_b = wg.len_b();
        wg.set_hair_width(0.014, (300.0 / 0.0401_f64).sqrt());
        let n = hair_points(0.014, (300.0 / 0.0401_f64).sqrt(), 48000.0) as f64;
        assert!((wg.len_a() - (len_a - n / 2.0)).abs() < 1e-12);
        assert!((wg.len_b() - (len_b - n / 2.0)).abs() < 1e-12);
    }
}
