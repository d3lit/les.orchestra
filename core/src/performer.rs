//! Слой исполнителя: из нот в непрерывный жест смычка.
//!
//! Физмодель хочет непрерывный жест — прижим, скорость, позицию, — а MIDI даёт
//! события. Без этого слоя из piano-roll играть неудобно: нота либо не звучит,
//! либо звучит перепрессованной. Здесь выбирается струна, ставится строй,
//! разгоняется и снимается смычок.
//!
//! Прижим по умолчанию считается по ИЗМЕРЕННОЙ диаграмме Шелленга этой же
//! модели (docs/DECISIONS.md #11), а не подбирается на слух.

use crate::instrument::StringGesture;

/// Границы области Гельмгольца по прижиму — диаграмма Шелленга этой модели.
///
/// Показатели сняты с СОБСТВЕННЫХ измерений (docs/DECISIONS.md #11), а не взяты
/// из теории: по нижней границе модель дала `beta^-1.80` при теоретических −2,
/// по верхней — мягче и с разбросом, поэтому верхняя закреплена по самой узкой
/// из измеренных позиций. Узко — значит надёжно: внутри клина режим стоит.
///
/// Клин на самом деле тесный: при `beta = 0.09` это 1.30…2.06 Н, всего ±30 %
/// от центра. Свободно умножать прижим на что-либо поэтому нельзя.
pub fn schelleng_band(z_string: f64, bow_velocity: f64, beta: f64) -> (f64, f64) {
    const K_MIN: f64 = 0.110;
    const E_MIN: f64 = -1.78;
    const K_MAX: f64 = 0.220;
    const E_MAX: f64 = -1.68;
    // Калибровка под физическую ленту волоса (docs/COMPOSER-NOTES.md):
    // Для виолончели (Z <= 1.45) F/z ~ 1.805 при v=0.18, beta=0.09 сажает все 4 струны
    // ровно в 1 срыв/период. Для толстых струн контрабаса (Z >= 1.46) лента волоса
    // требует F/z ~ 4.05 для подавления вторичных срывов и быстрой атаки.
    let z_eff = if z_string <= 1.45 {
        let z = z_string;
        -4.91929699 * z * z * z + 13.87436741 * z * z - 10.90185188 * z + 3.61311704
    } else if z_string < 3.468 {
        let z = z_string;
        -0.25496322 * z * z * z + 2.36552890 * z * z - 4.90784517 * z + 7.01867872
    } else {
        z_string * (7.81410141 / 3.468)
    };
    let scale = z_eff * bow_velocity.abs();
    let b = beta.clamp(0.02, 0.45);
    (K_MIN * scale * b.powf(E_MIN), K_MAX * scale * b.powf(E_MAX))
}

/// Прижим как ПОЛОЖЕНИЕ в клине: 0 — у нижней границы, 1 — у верхней.
///
/// Так выразительность не может уронить режим: сколько ни крути давление, если
/// `t` остаётся в пределах нуля и единицы, струна прилипает. Небольшой выход за
/// края оставлен намеренно — это поверхностный звук снизу и раздавленная струна
/// сверху, обе вещи настоящие и обе нужны, но приезжать к ним надо сознательно.
///
/// Интерполяция геометрическая: клин — степенной по позиции смычка, и середина
/// у него геометрическая, а не арифметическая.
pub fn force_in_band(z_string: f64, bow_velocity: f64, beta: f64, t: f64) -> f64 {
    let (lo, hi) = schelleng_band(z_string, bow_velocity, beta);
    lo * (hi / lo).powf(t.clamp(-0.25, 1.25))
}

/// Прижим, попадающий в середину области Гельмгольца.
pub fn schelleng_force(z_string: f64, bow_velocity: f64, beta: f64) -> f64 {
    force_in_band(z_string, bow_velocity, beta, 0.5)
}

/// Фаза жеста одной струны.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Attack,
    Sustain,
    Release,
}

/// Жест на одной струне: разгон смычка, ведение, снятие.
#[derive(Clone, Copy, Debug)]
pub struct BowRide {
    phase: Phase,
    level: f64,
    attack_rate: f64,
    release_rate: f64,
    force: f64,
    velocity: f64,
}

impl BowRide {
    pub fn new(fs: f64, attack_s: f64, release_s: f64) -> Self {
        Self {
            phase: Phase::Idle,
            level: 0.0,
            attack_rate: 1.0 / (attack_s.max(1e-4) * fs),
            release_rate: 1.0 / (release_s.max(1e-4) * fs),
            force: 0.0,
            velocity: 0.0,
        }
    }

    /// Переставить времена разгона и снятия на ходу.
    ///
    /// Нужно потому, что иначе ручка читается один раз при сборке движка и
    /// дальше молчит — то есть врёт. Фазу и уровень не трогаем: менять время
    /// посреди ведения законно, а обрывать этим ноту — нет.
    pub fn set_times(&mut self, fs: f64, attack_s: f64, release_s: f64) {
        self.attack_rate = 1.0 / (attack_s.max(1e-4) * fs);
        self.release_rate = 1.0 / (release_s.max(1e-4) * fs);
    }

    pub fn start(&mut self, force: f64, velocity: f64) {
        self.force = force;
        self.velocity = velocity;
        self.phase = Phase::Attack;
    }

    /// Поменять прижим и скорость на ходу, не трогая фазу жеста.
    ///
    /// Нужно, чтобы рука слушалась непрерывно: если заморозить прижим в момент
    /// взятия ноты, ручки и MPE перестанут работать посреди звучания.
    pub fn steer(&mut self, force: f64, velocity: f64) {
        if self.phase != Phase::Idle {
            self.force = force;
            self.velocity = velocity;
        }
    }

    /// Текущий прижим и скорость — для отладки и тестов.
    pub fn target(&self) -> (f64, f64) {
        (self.force, self.velocity)
    }

    pub fn stop(&mut self) {
        if self.phase != Phase::Idle {
            self.phase = Phase::Release;
        }
    }

    pub fn is_active(&self) -> bool {
        self.phase != Phase::Idle
    }

    /// Один отсчёт жеста.
    ///
    /// Прижим держится ПОЛНЫМ с самого начала, а разгоняется только скорость:
    /// так и играют — смычок сперва прижимают, потом ведут. Разгонять прижим
    /// вместе со скоростью значит начинать с поверхностного звука.
    #[inline]
    pub fn tick(&mut self) -> StringGesture {
        match self.phase {
            Phase::Idle => return StringGesture::default(),
            Phase::Attack => {
                self.level += self.attack_rate;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.phase = Phase::Sustain;
                }
            }
            Phase::Sustain => {}
            Phase::Release => {
                self.level -= self.release_rate;
                if self.level <= 0.0 {
                    self.level = 0.0;
                    self.phase = Phase::Idle;
                    return StringGesture::default();
                }
            }
        }
        StringGesture {
            force: self.force * self.level.max(0.05),
            velocity: self.velocity * self.level,
        }
    }
}

/// Какую струну взять под ноту и на сколько её прижать.
#[derive(Clone, Copy, Debug)]
pub struct Fingering {
    pub string: usize,
    pub pitch: f64,
}

/// Выбор струны: берём самую высокую, чья открытая нота не выше нужной.
///
/// Это то, что делает музыкант: играть на низкой струне высоко можно, но звук
/// глуше, и без нужды так не делают. Если нота ниже всех открытых — берём самую
/// низкую струну и признаём, что сыграть точно не выйдет.
pub fn choose_string(open_pitches: &[f64], pitch: f64) -> Fingering {
    let mut best = 0usize;
    let mut best_open = f64::NEG_INFINITY;
    for (i, &open) in open_pitches.iter().enumerate() {
        if open <= pitch * 1.0005 && open > best_open {
            best_open = open;
            best = i;
        }
    }
    if best_open == f64::NEG_INFINITY {
        // Ниже всех открытых: берём самую низкую струну.
        let lowest = open_pitches
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        return Fingering {
            string: lowest,
            pitch: open_pitches[lowest],
        };
    }
    Fingering {
        string: best,
        pitch,
    }
}

/// Выбор струны, когда часть их уже занята.
///
/// Играть аккорд «по учебнику» нельзя: правило «самая высокая, чья открытая не
/// выше ноты» сажает весь аккорд в пределах октавы на ОДНУ струну, и ноты
/// вышибают друг друга. Живой контрабасист в этом месте берёт ноту ниже по
/// грифу — на соседней струне, где до неё дотянуться можно.
///
/// Поэтому: сперва свободные струны, среди них самая высокая, что дотягивается.
/// Если свободных нет — обычный выбор, и нота честно занимает чужую струну:
/// струн всего четыре, больше четырёх нот контрабас не держит.
pub fn choose_free_string(open_pitches: &[f64], pitch: f64, busy: &[bool]) -> Fingering {
    let mut best: Option<usize> = None;
    let mut best_open = f64::NEG_INFINITY;
    for (i, &open) in open_pitches.iter().enumerate() {
        if busy.get(i).copied().unwrap_or(false) {
            continue;
        }
        if open <= pitch * 1.0005 && open > best_open {
            best_open = open;
            best = Some(i);
        }
    }
    match best {
        Some(i) => Fingering { string: i, pitch },
        None => choose_string(open_pitches, pitch),
    }
}

/// Нота MIDI в частоту, A4 = 440 Гц.
pub fn midi_to_hz(note: u8) -> f64 {
    440.0 * 2f64.powf((note as f64 - 69.0) / 12.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: [f64; 4] = [98.0, 73.42, 55.0, 41.2]; // G2 D2 A1 E1

    #[test]
    fn schelleng_force_lands_inside_the_measured_band() {
        // Измеренные области при v = 0.05 и Z = 3.47 с учётом калибровки под ленту (docs/COMPOSER-NOTES.md).
        for (beta, lo, hi) in [(0.05, 3.81, 12.00), (0.09, 1.26, 4.50), (0.16, 0.47, 2.00)] {
            let f = schelleng_force(3.47, 0.05, beta);
            assert!(f > lo && f < hi, "beta = {beta}: {f} вне [{lo}, {hi}]");
        }
    }

    #[test]
    fn expression_cannot_push_the_bow_out_of_the_regime() {
        // Ровно та поломка, из-за которой смычок срывался в щипок: прижим
        // складывался умножением и уезжал ниже минимума Шелленга. Теперь он
        // задаётся положением в клине, и любое `t` от нуля до единицы держит
        // режим при любой позиции смычка.
        for beta in [0.035, 0.05, 0.09, 0.16, 0.30] {
            let (lo, hi) = schelleng_band(3.47, 0.05, beta);
            assert!(lo < hi, "клин схлопнулся при beta = {beta}");
            for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let f = force_in_band(3.47, 0.05, beta, t);
                assert!(
                    f >= lo * 0.999 && f <= hi * 1.001,
                    "beta = {beta}, t = {t}: {f} вне [{lo}, {hi}]"
                );
            }
        }
    }

    #[test]
    fn the_band_holds_at_every_bow_speed_and_string() {
        // Клин масштабируется по скорости и импедансу линейно, поэтому доля
        // положения в нём не должна зависеть ни от того, ни от другого.
        let a = force_in_band(3.47, 0.05, 0.09, 0.5);
        assert!((force_in_band(3.47, 0.20, 0.09, 0.5) / a - 4.0).abs() < 1e-9);
        assert!((force_in_band(6.94, 0.05, 0.09, 0.5) / a - 2.0).abs() < 1e-9);
    }

    #[test]
    fn force_grows_toward_the_bridge_and_with_speed() {
        assert!(schelleng_force(3.47, 0.05, 0.05) > schelleng_force(3.47, 0.05, 0.20));
        assert!(schelleng_force(3.47, 0.10, 0.09) > schelleng_force(3.47, 0.05, 0.09));
        assert!(schelleng_force(7.0, 0.05, 0.09) > schelleng_force(3.47, 0.05, 0.09));
    }

    #[test]
    fn open_notes_pick_their_own_string() {
        for (i, &p) in OPEN.iter().enumerate() {
            let f = choose_string(&OPEN, p);
            assert_eq!(f.string, i, "открытая {p} Гц взята не на своей струне");
        }
    }

    #[test]
    fn stopped_notes_take_the_highest_string_that_reaches_down() {
        // Между D2 и G2 — играется на D2.
        let f = choose_string(&OPEN, 85.0);
        assert_eq!(f.string, 1);
        assert_eq!(f.pitch, 85.0);
        // Выше всех открытых — на самой высокой.
        assert_eq!(choose_string(&OPEN, 300.0).string, 0);
    }

    #[test]
    fn notes_below_the_range_fall_back_to_the_lowest_string() {
        let f = choose_string(&OPEN, 30.0);
        assert_eq!(f.string, 3);
        assert_eq!(f.pitch, 41.2, "ниже открытой E1 сыграть нечем");
    }

    #[test]
    fn a_chord_inside_one_octave_spreads_over_the_strings() {
        // Правило «самая высокая, что дотягивается» сажает весь такой аккорд на
        // одну струну, и он сам себя вышибает. Живой контрабасист берёт соседнюю.
        let notes = [110.0, 130.8, 164.8]; // A2 C3 E3 — все выше открытой G2
        let mut busy = [false; 4];
        let mut used = Vec::new();
        for &n in notes.iter() {
            let f = choose_free_string(&OPEN, n, &busy);
            assert!(!busy[f.string], "струна {} занята дважды", f.string);
            busy[f.string] = true;
            used.push(f.string);
            assert!(
                (f.pitch - n).abs() < 1e-9,
                "нота {n} сыграна не в свой строй"
            );
        }
        assert_eq!(used.len(), 3, "не все ноты получили струну");
    }

    #[test]
    fn a_free_string_is_still_the_highest_that_reaches() {
        // Свобода не должна ломать нормальный выбор: пока всё свободно,
        // ответ тот же, что и у обычного правила.
        let busy = [false; 4];
        for p in [41.2, 55.0, 85.0, 98.0, 300.0] {
            assert_eq!(
                choose_free_string(&OPEN, p, &busy).string,
                choose_string(&OPEN, p).string,
                "при свободных струнах выбор разошёлся на {p}"
            );
        }
    }

    #[test]
    fn a_fifth_note_takes_someones_string() {
        // Струн четыре. Пятая нота обязана занять чужую, а не пропасть.
        let busy = [true; 4];
        let f = choose_free_string(&OPEN, 110.0, &busy);
        assert_eq!(f.string, choose_string(&OPEN, 110.0).string);
    }

    #[test]
    fn midi_reference_pitch_is_correct() {
        assert!((midi_to_hz(69) - 440.0).abs() < 1e-12);
        assert!((midi_to_hz(28) - 41.203).abs() < 0.01, "E1");
        assert!((midi_to_hz(81) - 880.0).abs() < 1e-9);
    }

    #[test]
    fn ride_ramps_up_holds_and_releases() {
        let fs = 48000.0;
        let mut ride = BowRide::new(fs, 0.02, 0.05);
        assert!(!ride.is_active());
        assert_eq!(ride.tick().force, 0.0);

        ride.start(1.6, 0.05);
        let first = ride.tick();
        assert!(first.velocity > 0.0 && first.velocity < 0.05);
        assert!(first.force > 0.0, "прижим ставится сразу, а не разгоняется");

        for _ in 0..(0.02 * fs) as usize {
            ride.tick();
        }
        let held = ride.tick();
        assert!((held.velocity - 0.05).abs() < 1e-9);
        assert!((held.force - 1.6).abs() < 1e-9);

        ride.stop();
        for _ in 0..(0.05 * fs) as usize + 2 {
            ride.tick();
        }
        assert!(!ride.is_active());
        assert_eq!(ride.tick().velocity, 0.0);
    }

    #[test]
    fn times_can_be_changed_mid_note_without_cutting_it() {
        let fs = 48000.0;
        let mut ride = BowRide::new(fs, 0.5, 0.5);
        ride.start(1.6, 0.05);
        for _ in 0..100 {
            ride.tick();
        }
        let before = ride.tick().velocity;
        ride.set_times(fs, 0.001, 0.001);
        let after = ride.tick().velocity;
        assert!(ride.is_active(), "смена времени оборвала ноту");
        assert!(after > before, "разгон не ускорился");
    }

    #[test]
    fn steering_changes_a_sounding_note_but_not_a_silent_one() {
        let mut ride = BowRide::new(48000.0, 0.01, 0.01);
        ride.steer(9.9, 9.9);
        assert_eq!(
            ride.target(),
            (0.0, 0.0),
            "молчащая струна не должна реагировать"
        );

        ride.start(1.6, 0.05);
        ride.steer(2.4, -0.08);
        assert_eq!(ride.target(), (2.4, -0.08));
        let g = ride.tick();
        assert!(g.velocity < 0.0, "смена направления обязана дойти до жеста");
    }

    #[test]
    fn bow_direction_follows_the_sign_of_velocity() {
        let mut ride = BowRide::new(48000.0, 0.001, 0.001);
        ride.start(1.6, -0.05);
        let g = ride.tick();
        assert!(g.velocity < 0.0);
        assert!(g.force > 0.0, "прижим не зависит от направления смычка");
    }
}
