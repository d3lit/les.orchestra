//! les.orchestra как CLAP и VST3.
//!
//! Плагин — тонкая обёртка: вся физика в `orch-core`, здесь только приём нот,
//! параметры и вывод. Образ инструмента вшит в бинарь, чтобы плагин играл сразу
//! после установки; путь к своему образу задаётся переменной `ORCH_IMAGE`.
//!
//! Голосоведение простое и честное: у контрабаса четыре струны, значит
//! одновременно звучат не больше четырёх нот, и каждая занимает свою струну.
//! Это не ограничение движка, а устройство инструмента.

use std::sync::Arc;

use nih_plug::prelude::*;
use nih_plug_egui::EguiState;
#[cfg(test)]
use orch_core::performer::schelleng_band;
use orch_core::performer::{choose_free_string, force_in_band, midi_to_hz, BowRide};
use orch_core::human_voice::{HumanVoice, VoiceParams};
use orch_core::{Instrument, InstrumentImage, Rosin, StringGesture, OUTPUT_SCALE};

pub mod editor;
pub mod voice_controls;
use voice_controls::VoiceControls;

/// Образ по умолчанию: контрабас 3/4, скомпилированный лабораторией.
const DEFAULT_IMAGE: &[u8] = include_bytes!("../../instruments/contrabass.orchimg");
/// Образ виолончели 4/4, скомпилированный лабораторией.
const CELLO_IMAGE: &[u8] = include_bytes!("../../instruments/cello.orchimg");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Enum)]
pub enum InstrumentKind {
    #[name = "Contrabass"]
    Contrabass,
    #[name = "Cello"]
    Cello,
    #[name = "Human Voice"]
    HumanVoice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Enum)]
pub enum Technique {
    #[name = "Arco"]
    Arco,
    #[name = "Sul Tasto"]
    SulTasto,
    #[name = "Sul Ponticello"]
    SulPonticello,
    #[name = "Pizzicato"]
    Pizzicato,
}

const STEREO_BUF_LEN: usize = 4096;
const STEREO_BUF_MASK: usize = STEREO_BUF_LEN - 1;

#[derive(Clone, Debug)]
pub struct StereoBodyStage {
    delay_buf: [f32; STEREO_BUF_LEN],
    delay_idx: usize,
    taps: [usize; 6],
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
    lp_mid: f32,
    lp_mid_alpha: f32,
    lp_low: f32,
    lp_low_alpha: f32,
    lp_air: f32,
    lp_air_alpha: f32,
}

impl StereoBodyStage {
    pub fn new(fs: f64) -> Self {
        let tap_secs = [0.00032, 0.00115, 0.0193, 0.0317, 0.0471, 0.0643];
        let mut taps = [1usize; 6];
        for (i, &dt_sec) in tap_secs.iter().enumerate() {
            taps[i] = ((dt_sec * fs).round() as usize).clamp(1, STEREO_BUF_MASK);
        }

        let w0 = 2.0 * std::f64::consts::PI * 340.0 / fs;
        let alpha = w0.sin() / (2.0 * 0.85);
        let a0 = (1.0 + alpha) as f32;
        let b0 = (alpha as f32) / a0;
        let b2 = (-alpha as f32) / a0;
        let a1 = (-2.0 * w0.cos()) as f32 / a0;
        let a2 = (1.0 - alpha) as f32 / a0;

        let lp_coeff = |fc: f64| -> f32 {
            let dt = 1.0 / fs;
            let rc = 1.0 / (2.0 * std::f64::consts::PI * fc.min(0.42 * fs));
            (dt / (rc + dt)) as f32
        };

        Self {
            delay_buf: [0.0; STEREO_BUF_LEN],
            delay_idx: 0,
            taps,
            b0,
            b2,
            a1,
            a2,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
            lp_mid: 0.0,
            lp_mid_alpha: lp_coeff(4200.0),
            lp_low: 0.0,
            lp_low_alpha: lp_coeff(240.0),
            lp_air: 0.0,
            lp_air_alpha: lp_coeff(5800.0),
        }
    }

    pub fn reset(&mut self) {
        self.delay_buf = [0.0; STEREO_BUF_LEN];
        self.delay_idx = 0;
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
        self.lp_mid = 0.0;
        self.lp_low = 0.0;
        self.lp_air = 0.0;
    }

    #[inline]
    fn read_tap(&self, delay: usize) -> f32 {
        self.delay_buf[(self.delay_idx + STEREO_BUF_LEN - delay) & STEREO_BUF_MASK]
    }

    #[inline]
    pub fn process(&mut self, mid: f32, width: f32) -> (f32, f32) {
        self.delay_buf[self.delay_idx] = mid;
        let near0 = self.read_tap(self.taps[0]);
        let near1 = self.read_tap(self.taps[1]);
        let er0 = self.read_tap(self.taps[2]);
        let er1 = self.read_tap(self.taps[3]);
        let er2 = self.read_tap(self.taps[4]);
        let er3 = self.read_tap(self.taps[5]);
        self.delay_idx = (self.delay_idx + 1) & STEREO_BUF_MASK;

        // Body dipole bandpass around 340 Hz fed by near-field plate delay.
        let bp = self.b0 * near0 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = near0;
        self.y2 = self.y1;
        self.y1 = bp;
        self.lp_mid += self.lp_mid_alpha * (bp - self.lp_mid);

        // Low-band dipole decorrelation (0.32 ms vs 1.15 ms) + prime room early reflections.
        let low_diff = near0 - near1;
        self.lp_low += self.lp_low_alpha * (low_diff - self.lp_low);

        let early_raw = 0.42 * er0 - 0.34 * er1 + 0.28 * er2 - 0.22 * er3;
        self.lp_air += self.lp_air_alpha * (early_raw - self.lp_air);

        let side = (self.lp_mid * 0.34 + self.lp_low * 0.28 + self.lp_air * 0.38) * width;

        (mid + side, mid - side)
    }
}

struct OrchPlugin {
    params: Arc<OrchParams>,
    engine: Option<Engine>,
}

struct Engine {
    current_kind: InstrumentKind,
    contrabass: Instrument,
    cello: Instrument,
    voice: HumanVoice,
    voice_params: VoiceParams,
    stereo: StereoBodyStage,
    rides: Vec<BowRide>,
    gestures: Vec<StringGesture>,
    /// Какая нота держит струну; None — струна свободна.
    held: Vec<Option<u8>>,
    open_pitches: Vec<f64>,
    contrabass_pitches: Vec<f64>,
    cello_pitches: Vec<f64>,
    /// Выразительность по нотам: MPE или общие контроллеры.
    voices: Vec<Voice>,
    /// Пальцы у гаек: глушат струну после снятия смычка и на перехвате.
    dampers: Vec<Damper>,
    /// Общий подстрой в полутонах — колесо высоты тона.
    bend_semitones: f64,
    /// Общий подстрой в центах — ручка. Отдельно от колеса: разные вещи.
    master_cents: f64,
    /// Что накручено с контроллера поверх параметров.
    controls: Controls,
    fs: f64,
}

/// Палец у гайки. Живёт в противофазе к смычку: ложится, когда смычок снят,
/// убирается, когда смычок встаёт. Без него снятая струна звенит секундами
/// и тащит за собой корпус — инструмент «не спадает» после конца фразы.
#[derive(Clone, Copy, Debug)]
struct Damper {
    level: f64,
    target: f64,
    /// Секунды на убрать палец (как атака смычка).
    attack: f64,
    /// Секунды на положить палец (как снятие смычка).
    release: f64,
}

/// Полное приглушение: 0.85 за оборот на E1 — это T60 около полусекунды,
/// как ладонь на струне, а не как рубильник.
const DAMP_FULL: f64 = 0.85;

impl Damper {
    fn new(attack: f64, release: f64) -> Self {
        Self { level: 0.0, target: 0.0, attack, release }
    }

    fn set_times(&mut self, attack: f64, release: f64) {
        self.attack = attack.max(1e-3);
        self.release = release.max(1e-3);
    }

    /// Ноту сняли — палец ложится.
    fn press(&mut self) {
        self.target = DAMP_FULL;
    }

    /// Ноту взяли — палец убирается.
    fn lift(&mut self) {
        self.target = 0.0;
    }

    /// Струну перехватили на лету — сначала мгновенно приглушить звенящую,
    /// потом обычный подъём: так щелчок перестройки не вылетает наружу.
    fn slap(&mut self) {
        self.level = DAMP_FULL;
    }

    #[inline]
    fn tick(&mut self, fs: f64) -> f64 {
        let span = if self.target > self.level { self.release } else { self.attack };
        let step = DAMP_FULL / (span * fs);
        if self.level < self.target {
            self.level = (self.level + step).min(self.target);
        } else if self.level > self.target {
            self.level = (self.level - step).max(self.target);
        }
        self.level
    }
}

/// Состояние одной звучащей ноты сверх самого жеста.
#[derive(Clone, Copy, Debug)]
struct Voice {
    /// Скорость нажатия — плотность взятия.
    velocity: f32,
    /// Давление после нажатия: 0 — как взяли, 1 — вдавили. Идёт в прижим.
    pressure: f32,
    /// Ось Y (slide / CC74): sul tasto против sul ponticello.
    brightness: f32,
    /// Подстрой ноты в полутонах — скольжение пальца по грифу.
    tuning: f64,
    /// Куда ведётся смычок: +1 вниз, минус единица вверх.
    direction: f64,
    note: u8,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            velocity: 0.8,
            pressure: 0.5,
            brightness: 0.5,
            tuning: 0.0,
            direction: 1.0,
            note: 0,
        }
    }
}

#[derive(Params)]
pub struct OrchParams {
    #[id = "kind"]
    pub kind: EnumParam<InstrumentKind>,

    #[id = "technique"]
    pub technique: EnumParam<Technique>,

    #[id = "pluck_pos"]
    pub pluck_position: FloatParam,

    #[id = "pluck_str"]
    pub pluck_strength: FloatParam,

    #[id = "width"]
    pub stereo_width: FloatParam,
    /// Позиция смычка: доля длины от подставки.
    ///
    /// 0.04 — sul ponticello, 0.20 — sul tasto. Прижим по умолчанию следует за
    /// этой величиной по измеренной диаграмме Шелленга, поэтому менять её можно
    /// свободно: инструмент не вывалится из режима.
    #[id = "beta"]
    pub bow_position: FloatParam,

    /// Скорость ведения смычка, м/с.
    #[id = "speed"]
    pub bow_speed: FloatParam,

    /// Прижим как положение в клине Шелленга: 0 — нижний край, 1 — верхний.
    ///
    /// Не множитель: клин узкий (при beta = 0.09 всего ±30 % от центра), и
    /// свободное умножение роняло режим — смычок срывался в щипок и замолкал.
    /// Выразительность двигает эту величину, а не сам прижим.
    #[id = "press"]
    pub force_scale: FloatParam,

    /// Время разгона смычка, с.
    #[id = "attack"]
    pub attack: FloatParam,

    /// Время снятия смычка, с.
    #[id = "release"]
    pub release: FloatParam,

    /// Канифоль: коэффициент покоя. Насколько охотно волос держит струну.
    ///
    /// Свежая канифоль цепкая, затёртая скользит. Отсюда и атака, и ширина
    /// клина Шелленга: держать нечем — режим не встанет.
    #[id = "mus"]
    pub rosin_grip: FloatParam,

    /// Канифоль: коэффициент скольжения на большой скорости.
    ///
    /// Разница между ним и сцеплением — это и есть то, чем струна «заводится».
    /// Сведи их — получишь вязкое трение и никакого Гельмгольца.
    #[id = "mud"]
    pub rosin_slip: FloatParam,

    /// Канифоль: характерная скорость перехода по Штрибеку, м/с.
    ///
    /// Узкая — резкий срыв и жёсткий тембр, широкая — мягкий и тусклый.
    #[id = "v0"]
    pub rosin_knee: FloatParam,

    /// Затухание корпуса. Единица — как в паспорте.
    ///
    /// Про потери в дереве и лаке: сухой старый корпус звенит дольше, залитый
    /// лаком глуше. Строй не едет — трогаются только декременты.
    #[id = "bodyq"]
    pub body_damping: FloatParam,

    /// Общий подстрой, центы.
    #[id = "tune"]
    pub master_tune: FloatParam,

    #[id = "gain"]
    pub gain: FloatParam,

    #[nested(group = "human")]
    pub human: VoiceControls,

    #[persist = "editor-state"]
    pub editor_state: Arc<EguiState>,
}

impl Default for OrchParams {
    fn default() -> Self {
        Self {
            kind: EnumParam::new("Инструмент", InstrumentKind::Contrabass),
            technique: EnumParam::new("Техника", Technique::Arco),
            pluck_position: FloatParam::new(
                "Позиция щипка",
                0.12,
                FloatRange::Skewed {
                    min: 0.05,
                    max: 0.35,
                    factor: FloatRange::skew_factor(-1.0),
                },
            )
            .with_unit(" x/L"),
            pluck_strength: FloatParam::new("Сила щипка", 0.7, FloatRange::Linear { min: 0.1, max: 1.0 })
                .with_unit(" x"),
            stereo_width: FloatParam::new(
                "Объёмность",
                0.35,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_unit(" x"),
            bow_position: FloatParam::new(
                "Позиция смычка",
                0.09,
                FloatRange::Skewed {
                    min: 0.035,
                    max: 0.22,
                    factor: FloatRange::skew_factor(-1.0),
                },
            )
            .with_unit(" x/L"),
            bow_speed: FloatParam::new(
                "Скорость смычка",
                0.18,
                FloatRange::Skewed {
                    min: 0.01,
                    max: 0.4,
                    factor: FloatRange::skew_factor(-1.0),
                },
            )
            .with_unit(" м/с"),
            force_scale: FloatParam::new("Прижим", 0.5, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_unit(" x"),
            attack: FloatParam::new(
                "Разгон",
                0.03,
                FloatRange::Skewed {
                    min: 0.002,
                    max: 0.5,
                    factor: FloatRange::skew_factor(-1.5),
                },
            )
            .with_unit(" с"),
            release: FloatParam::new(
                "Снятие",
                0.08,
                FloatRange::Skewed {
                    min: 0.005,
                    max: 1.0,
                    factor: FloatRange::skew_factor(-1.5),
                },
            )
            .with_unit(" с"),
            rosin_grip: FloatParam::new(
                "Канифоль: сцепление",
                0.85,
                // Края по настоящей канифоли: отношение покоя к скольжению у
                // неё два-четыре, а не двадцать. Шире — уже не канифоль.
                FloatRange::Linear {
                    min: 0.55,
                    max: 1.15,
                },
            ),
            rosin_slip: FloatParam::new(
                "Канифоль: скольжение",
                0.28,
                FloatRange::Linear {
                    min: 0.05,
                    max: 0.6,
                },
            ),
            rosin_knee: FloatParam::new(
                "Канифоль: срыв",
                0.02,
                FloatRange::Skewed {
                    min: 0.008,
                    max: 0.06,
                    factor: FloatRange::skew_factor(-1.0),
                },
            )
            .with_unit(" м/с"),
            body_damping: FloatParam::new(
                "Затухание корпуса",
                1.0,
                FloatRange::Skewed {
                    min: 0.45,
                    max: 3.0,
                    factor: FloatRange::skew_factor(-1.0),
                },
            )
            .with_unit(" x"),
            master_tune: FloatParam::new(
                "Подстрой",
                0.0,
                FloatRange::Linear {
                    min: -100.0,
                    max: 100.0,
                },
            )
            .with_unit(" ц"),
            gain: FloatParam::new(
                "Громкость",
                util::db_to_gain(0.0),
                FloatRange::Skewed {
                    min: util::db_to_gain(-60.0),
                    max: util::db_to_gain(12.0),
                    factor: FloatRange::gain_skew_factor(-60.0, 12.0),
                },
            )
            .with_unit(" дБ")
            .with_value_to_string(formatters::v2s_f32_gain_to_db(1))
            .with_string_to_value(formatters::s2v_f32_gain_to_db()),
            human: VoiceControls::default(),
            editor_state: editor::default_state(),
        }
    }
}

impl Default for OrchPlugin {
    fn default() -> Self {
        Self {
            params: Arc::new(OrchParams::default()),
            engine: None,
        }
    }
}

/// Прочитать образ: свой из `ORCH_IMAGE`, иначе вшитый.
fn load_image() -> Result<InstrumentImage, String> {
    match std::env::var("ORCH_IMAGE") {
        Ok(path) if !path.is_empty() => InstrumentImage::from_file(&path),
        _ => InstrumentImage::from_bytes(DEFAULT_IMAGE).map_err(|e| e.to_string()),
    }
}

impl Engine {
    fn new(img: &InstrumentImage, fs: f64, attack: f32, release: f32) -> Result<Self, String> {
        let contrabass = Instrument::from_image_at(img, fs, Rosin::default())?;
        let cello_img = InstrumentImage::from_bytes(CELLO_IMAGE).map_err(|e| e.to_string())?;
        let cello = Instrument::from_image_at(&cello_img, fs, Rosin::default())?;
        let voice = HumanVoice::new(fs);
        let stereo = StereoBodyStage::new(fs);
        let n = contrabass.n_strings();
        let contrabass_pitches: Vec<f64> = img.strings.iter().map(|s| s.f0).collect();
        let cello_pitches: Vec<f64> = cello_img.strings.iter().map(|s| s.f0).collect();
        Ok(Self {
            current_kind: InstrumentKind::Contrabass,
            contrabass,
            cello,
            voice,
            voice_params: VoiceParams::default(),
            stereo,
            rides: vec![BowRide::new(fs, attack as f64, release as f64); n],
            gestures: vec![StringGesture::default(); n],
            held: vec![None; n],
            open_pitches: contrabass_pitches.clone(),
            contrabass_pitches,
            cello_pitches,
            voices: vec![Voice::default(); n],
            dampers: vec![Damper::new(attack as f64, release as f64); n],
            bend_semitones: 0.0,
            master_cents: 0.0,
            controls: Controls::default(),
            fs,
        })
    }

    fn set_instrument_kind(&mut self, kind: InstrumentKind) {
        if self.current_kind == kind {
            return;
        }
        self.all_off();
        self.current_kind = kind;
        match kind {
            InstrumentKind::Cello => {
                self.open_pitches = self.cello_pitches.clone();
            }
            _ => {
                self.open_pitches = self.contrabass_pitches.clone();
            }
        }
    }

    fn apply_physics(&mut self, params: &OrchParams) {
        let c = &self.controls;
        let grip = c.get(Knob::RosinGrip, params.rosin_grip.value() as f64);
        let rosin = Rosin {
            mu_s: grip,
            mu_d: c
                .get(Knob::RosinSlip, params.rosin_slip.value() as f64)
                .min(grip * 0.95),
            v0: c.get(Knob::RosinKnee, params.rosin_knee.value() as f64),
        };
        let body = c.get(Knob::BodyDamping, params.body_damping.value() as f64);
        let tune = c.get(Knob::Tune, params.master_tune.value() as f64);
        let attack = c.get(Knob::Attack, params.attack.value() as f64);
        let release = c.get(Knob::Release, params.release.value() as f64);
        let fs = self.fs;
        for ride in self.rides.iter_mut() {
            ride.set_times(fs, attack, release);
        }
        for damper in self.dampers.iter_mut() {
            damper.set_times(attack, release);
        }
        self.contrabass.set_rosin(rosin);
        self.contrabass.set_body_damping(body);
        self.cello.set_rosin(rosin);
        self.cello.set_body_damping(body);

        if (tune - self.master_cents).abs() > 1e-6 {
            self.master_cents = tune;
            for i in 0..self.rides.len() {
                self.apply_tuning(i);
            }
        }
    }

    fn steer_all(&mut self, params: &OrchParams) {
        let requested_kind = params.kind.value();
        if self.current_kind != requested_kind {
            self.set_instrument_kind(requested_kind);
        }

        let c = &self.controls;
        let base_beta = c.get(Knob::BowPosition, params.bow_position.value() as f64);
        let base_speed = c.get(Knob::BowSpeed, params.bow_speed.value() as f64);
        let scale = c.get(Knob::BowForce, params.force_scale.value() as f64);

        self.apply_physics(params);

        if self.current_kind == InstrumentKind::HumanVoice {
            self.voice_params = params.human.read(params.attack.value() as f64, params.release.value() as f64);
            return;
        }

        let tech = params.technique.value();
        if tech == Technique::Pizzicato {
            return;
        }

        for i in 0..self.rides.len() {
            if self.held[i].is_none() {
                continue;
            }
            let v = self.voices[i];
            let mut beta =
                (base_beta * (2.0f64).powf(1.2 * (0.5 - v.brightness as f64))).clamp(0.035, 0.30);
            match tech {
                Technique::SulTasto => beta = (beta * 1.55).clamp(0.035, 0.30),
                Technique::SulPonticello => beta = (beta * 0.55).clamp(0.035, 0.30),
                _ => {}
            }
            let inst = match self.current_kind {
                InstrumentKind::Cello => &mut self.cello,
                _ => &mut self.contrabass,
            };
            inst.set_string_position(i, beta);

            let z = inst.string_impedance(i);
            let force = force_in_band(z, base_speed, beta, bow_depth(scale, &v));
            self.rides[i].steer(force, base_speed * v.direction);
        }
    }

    fn apply_tuning(&mut self, string: usize) {
        if self.held[string].is_none() {
            return;
        }
        let v = self.voices[string];
        let semis = v.tuning + self.bend_semitones + self.master_cents / 100.0;
        let pitch = midi_to_hz(v.note) * (2.0f64).powf(semis / 12.0);
        let inst = match self.current_kind {
            InstrumentKind::Cello => &mut self.cello,
            _ => &mut self.contrabass,
        };
        let _ = inst.set_string_frequency(string, pitch);
    }

    fn set_pressure(&mut self, note: u8, value: f32) {
        if let Some(i) = self.string_of(note) {
            self.voices[i].pressure = value.clamp(0.0, 1.0);
        }
    }

    fn set_brightness(&mut self, note: u8, value: f32) {
        if let Some(i) = self.string_of(note) {
            self.voices[i].brightness = value.clamp(0.0, 1.0);
        }
    }

    fn set_note_tuning(&mut self, note: u8, semitones: f32) {
        if let Some(i) = self.string_of(note) {
            self.voices[i].tuning = semitones as f64;
            self.apply_tuning(i);
        }
    }

    fn set_bend(&mut self, normalized: f32) {
        self.bend_semitones = (normalized as f64 - 0.5) * 4.0;
        for i in 0..self.rides.len() {
            self.apply_tuning(i);
        }
    }

    fn set_pressure_all(&mut self, value: f32) {
        for v in self.voices.iter_mut() {
            v.pressure = value.clamp(0.0, 1.0);
        }
    }

    fn set_brightness_all(&mut self, value: f32) {
        for v in self.voices.iter_mut() {
            v.brightness = value.clamp(0.0, 1.0);
        }
    }

    fn string_of(&self, note: u8) -> Option<usize> {
        self.held.iter().position(|h| *h == Some(note))
    }

    fn note_on(&mut self, note: u8, velocity: f32, params: &OrchParams) {
        if self.current_kind == InstrumentKind::HumanVoice {
            self.voice.note_on(midi_to_hz(note), velocity as f64);
            return;
        }

        let pitch = midi_to_hz(note) * (2.0f64).powf(self.master_cents / 1200.0);
        let busy: Vec<bool> = self.held.iter().map(|h| h.is_some()).collect();
        let fingering = choose_free_string(&self.open_pitches, pitch, &busy);
        let i = fingering.string;

        if self.held[i].is_some() {
            self.dampers[i].slap();
        }

        let inst = match self.current_kind {
            InstrumentKind::Cello => &mut self.cello,
            _ => &mut self.contrabass,
        };

        if inst.set_string_frequency(i, fingering.pitch).is_err() {
            return;
        }
        self.dampers[i].lift();

        match params.technique.value() {
            Technique::Pizzicato => {
                let pluck_pos = params.pluck_position.value() as f64;
                let pluck_str = params.pluck_strength.value() as f64;
                inst.pluck(i, pluck_pos, velocity as f64 * pluck_str);
                self.held[i] = Some(note);
            }
            tech => {
                let mut beta = params.bow_position.value() as f64;
                match tech {
                    Technique::SulTasto => beta = (beta * 1.55).clamp(0.035, 0.30),
                    Technique::SulPonticello => beta = (beta * 0.55).clamp(0.035, 0.30),
                    _ => {}
                }
                inst.set_string_position(i, beta);

                let speed = params.bow_speed.value() as f64;
                let z = inst.string_impedance(i);

                let direction = -self.voices[i].direction;
                let voice = Voice {
                    velocity,
                    direction,
                    note,
                    ..Voice::default()
                };
                self.voices[i] = voice;
                self.held[i] = Some(note);
                let force = force_in_band(
                    z,
                    speed,
                    beta,
                    bow_depth(params.force_scale.value() as f64, &voice),
                );
                self.rides[i].start(force, speed * direction);
            }
        }
    }

    fn note_off(&mut self, note: u8) {
        if self.current_kind == InstrumentKind::HumanVoice {
            self.voice.note_off();
            return;
        }

        let inst = match self.current_kind {
            InstrumentKind::Cello => &mut self.cello,
            _ => &mut self.contrabass,
        };

        for (i, held) in self.held.iter_mut().enumerate() {
            if *held == Some(note) {
                *held = None;
                self.rides[i].stop();
                self.dampers[i].press();
                inst.cancel_pluck(i);
            }
        }
    }

    fn all_off(&mut self) {
        self.voice.note_off();
        for i in 0..self.held.len() {
            self.held[i] = None;
            self.rides[i].stop();
            self.dampers[i].press();
            self.contrabass.cancel_pluck(i);
            self.cello.cancel_pluck(i);
        }
    }

    #[inline]
    fn tick(&mut self) -> f64 {
        if self.current_kind == InstrumentKind::HumanVoice {
            return self.voice.tick(&self.voice_params);
        }

        for (g, ride) in self.gestures.iter_mut().zip(self.rides.iter_mut()) {
            *g = ride.tick();
        }
        let inst = match self.current_kind {
            InstrumentKind::Cello => &mut self.cello,
            _ => &mut self.contrabass,
        };
        let fs = self.fs;
        for (i, damper) in self.dampers.iter_mut().enumerate() {
            let level = damper.tick(fs);
            inst.set_string_damper(i, level);
        }
        inst.tick(&self.gestures)
    }
}

/// Насколько глубоко ведём смычок в клине Шелленга: 0 — нижний край, 1 — верхний.
///
/// Выразительность СДВИГАЕТ положение, а не умножает прижим. Сдвиги нарочно
/// малы: клин узкий, и большой размах вывалил бы из режима — ровно то, из-за
/// чего смычок срывался в щипок, когда хост присылал нулевое послекасание.
///
/// Нулевое послекасание при этом безопасно: оно даёт −0.15, а не половину
/// прижима, как было. Уехать за край можно только самой ручкой.
fn bow_depth(knob: f64, v: &Voice) -> f64 {
    let expr = 0.30 * (v.pressure as f64 - 0.5) + 0.20 * (v.velocity as f64 - 0.5);
    (knob + expr).clamp(-0.2, 1.2)
}

/// Куда приходит крутилка контроллера.
///
/// Это те же величины, что и параметры плагина, просто адресуемые по номеру
/// контроллера. Держим их отдельным перечислением, чтобы раскладку можно было
/// переназначить одной таблицей, а не переписывая разбор событий.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Knob {
    BowPosition,
    BowForce,
    BowSpeed,
    RosinGrip,
    RosinSlip,
    RosinKnee,
    BodyDamping,
    Tune,
    Gain,
    Attack,
    Release,
}

impl Knob {
    const COUNT: usize = 11;

    fn index(self) -> usize {
        self as usize
    }

    /// Границы величины. Крутилка ходит по ним от нуля до единицы.
    ///
    /// Диапазоны те же, что у параметров плагина, и это намеренно: одна и та же
    /// величина не должна значить разное в зависимости от того, чем её крутят.
    fn range(self) -> (f64, f64) {
        match self {
            Knob::BowPosition => (0.035, 0.22),
            Knob::BowForce => (0.0, 1.0),
            Knob::BowSpeed => (0.01, 0.4),
            Knob::RosinGrip => (0.55, 1.15),
            Knob::RosinSlip => (0.12, 0.5),
            Knob::RosinKnee => (0.008, 0.06),
            Knob::BodyDamping => (0.45, 3.0),
            Knob::Tune => (-100.0, 100.0),
            Knob::Gain => (0.0, 2.0),
            Knob::Attack => (0.003, 0.30),
            Knob::Release => (0.01, 0.60),
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "beta" | "position" => Knob::BowPosition,
            "press" | "force" => Knob::BowForce,
            "speed" => Knob::BowSpeed,
            "grip" | "mus" => Knob::RosinGrip,
            "slip" | "mud" => Knob::RosinSlip,
            "knee" | "v0" => Knob::RosinKnee,
            "body" | "bodyq" => Knob::BodyDamping,
            "tune" => Knob::Tune,
            "gain" => Knob::Gain,
            "attack" => Knob::Attack,
            "release" => Knob::Release,
            _ => return None,
        })
    }
}

/// Заводская раскладка Arturia KeyLab Essential mkII.
///
/// Девять энкодеров идут по номерам 74, 71, 76, 77, 93, 18, 19, 16, 17 — это
/// набор, который Arturia ставит по умолчанию в пользовательском режиме. Два
/// фейдера взяты под времена смычка: 73 и 72 исторически атака и спад.
///
/// Порядок выбран по тому, как этим играют: под левой рукой то, что крутят
/// посреди ноты (позиция, прижим, скорость), дальше — то, чем настраивают
/// инструмент и к чему возвращаются реже (канифоль, корпус, строй).
const FACTORY_CC_MAP: [(u8, Knob); 11] = [
    (74, Knob::BowPosition),
    (71, Knob::BowForce),
    (76, Knob::BowSpeed),
    (77, Knob::RosinGrip),
    (93, Knob::RosinSlip),
    (18, Knob::RosinKnee),
    (19, Knob::BodyDamping),
    (16, Knob::Tune),
    (17, Knob::Gain),
    (73, Knob::Attack),
    (72, Knob::Release),
];

/// Что крутилки навертели поверх параметров.
///
/// Контроллер не может двигать сами параметры плагина: их значения принадлежат
/// хосту, а из аудио-потока в них не пишут. Поэтому крутилка кладёт значение
/// сюда, а движок читает его вместо параметра. Пока крутилку не тронули, стоит
/// `None` и работает параметр — то есть автоматизация хоста не ломается сама по
/// себе, а уступает ровно той величине, которую взяли в руку.
struct Controls {
    map: Vec<(u8, Knob)>,
    values: [Option<f64>; Knob::COUNT],
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            map: parse_cc_map().unwrap_or_else(|| FACTORY_CC_MAP.to_vec()),
            values: [None; Knob::COUNT],
        }
    }
}

impl Controls {
    /// Принять контроллер. Возвращает, узнали ли мы его.
    fn accept(&mut self, cc: u8, value: f32) -> bool {
        let Some(&(_, knob)) = self.map.iter().find(|(n, _)| *n == cc) else {
            return false;
        };
        let (lo, hi) = knob.range();
        self.values[knob.index()] = Some(lo + (hi - lo) * value.clamp(0.0, 1.0) as f64);
        true
    }

    /// Значение величины: крутилка, если её трогали, иначе параметр плагина.
    fn get(&self, knob: Knob, from_param: f64) -> f64 {
        self.values[knob.index()].unwrap_or(from_param)
    }

    /// Забыть всё накрученное — снова слушаться хоста.
    fn clear(&mut self) {
        self.values = [None; Knob::COUNT];
    }
}

/// Своя раскладка из переменной `ORCH_CC_MAP`, вида `74=beta,71=press,16=tune`.
///
/// Нужна потому, что у Arturia раскладка зависит от режима и от того, что в
/// блок залили через MIDI Control Center. Заводская стоит по умолчанию, но
/// упереться в неё было бы глупо: номера контроллеров — не физика.
fn parse_cc_map() -> Option<Vec<(u8, Knob)>> {
    let raw = std::env::var("ORCH_CC_MAP").ok()?;
    let mut map = Vec::new();
    for item in raw.split(',') {
        let Some((cc, name)) = item.split_once('=') else {
            continue;
        };
        let (Ok(cc), Some(knob)) = (
            cc.trim().parse::<u8>(),
            Knob::from_name(name.trim().to_ascii_lowercase().as_str()),
        ) else {
            nih_error!("не разобрать пару раскладки: {item}");
            continue;
        };
        map.push((cc, knob));
    }
    if map.is_empty() {
        None
    } else {
        Some(map)
    }
}

impl Plugin for OrchPlugin {
    const NAME: &'static str = "les.orchestra";
    const VENDOR: &'static str = "les.media";
    const URL: &'static str = "https://github.com/les-media/les.orchestra";
    const EMAIL: &'static str = "-";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: None,
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn initialize(
        &mut self,
        _layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl InitContext<Self>,
    ) -> bool {
        let img = match load_image() {
            Ok(img) => img,
            Err(e) => {
                nih_error!("не загрузить образ инструмента: {e}");
                return false;
            }
        };

        let host_fs = buffer_config.sample_rate as f64;
        match Engine::new(
            &img,
            host_fs,
            self.params.attack.value(),
            self.params.release.value(),
        ) {
            Ok(engine) => {
                self.engine = Some(engine);
                let _ = context;
                true
            }
            Err(e) => {
                nih_error!("не собрать инструмент: {e}");
                false
            }
        }
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        editor::create(self.params.clone())
    }

    fn reset(&mut self) {
        if let Some(engine) = self.engine.as_mut() {
            engine.contrabass.reset();
            engine.cello.reset();
            engine.all_off();
            engine.controls.clear();
            engine.stereo.reset();
        }
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let Some(engine) = self.engine.as_mut() else {
            return ProcessStatus::Error("инструмент не собран");
        };

        engine.steer_all(&self.params);

        let mut next_event = context.next_event();
        for (sample_id, channels) in buffer.iter_samples().enumerate() {
            while let Some(event) = next_event {
                if event.timing() as usize != sample_id {
                    break;
                }
                match event {
                    NoteEvent::NoteOn { note, velocity, .. } => {
                        engine.note_on(note, velocity, &self.params)
                    }
                    NoteEvent::NoteOff { note, .. } => engine.note_off(note),
                    NoteEvent::Choke { note, .. } => engine.note_off(note),
                    NoteEvent::PolyPressure { note, pressure, .. } => {
                        engine.set_pressure(note, pressure)
                    }
                    NoteEvent::PolyBrightness {
                        note, brightness, ..
                    } => engine.set_brightness(note, brightness),
                    NoteEvent::PolyTuning { note, tuning, .. } => {
                        engine.set_note_tuning(note, tuning)
                    }
                    NoteEvent::MidiPitchBend { value, .. } => engine.set_bend(value),
                    NoteEvent::MidiChannelPressure { pressure, .. } => {
                        engine.set_pressure_all(pressure)
                    }
                    NoteEvent::MidiCC { cc, value, .. } => {
                        let taken = engine.controls.accept(cc, value);
                        if !taken && cc == 74 {
                            engine.set_brightness_all(value);
                        }
                    }
                    _ => {}
                }
                next_event = context.next_event();
            }

            let gain = match engine.controls.values[Knob::Gain.index()] {
                Some(v) => v as f32,
                None => self.params.gain.smoothed.next(),
            };
            let kind_gain = match engine.current_kind {
                InstrumentKind::Cello => 2.2f32,
                _ => 1.0f32,
            };
            let raw = (engine.tick() * OUTPUT_SCALE) as f32 * gain * kind_gain;
            let mid = if raw.abs() > 0.70 {
                raw.signum() * (0.70 + 0.18 * ((raw.abs() - 0.70) / 0.18).tanh())
            } else {
                raw
            };
            let (l, r) = engine.stereo.process(mid, self.params.stereo_width.value());
            let mut iter = channels.into_iter();
            if let Some(ch0) = iter.next() {
                *ch0 = l;
            }
            if let Some(ch1) = iter.next() {
                *ch1 = r;
            }
            for rest in iter {
                *rest = mid;
            }
        }

        ProcessStatus::Normal
    }
}

impl ClapPlugin for OrchPlugin {
    const CLAP_ID: &'static str = "media.les.orchestra";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Физически моделируемый контрабас: волновод струны, модальный корпус, смычок");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::Instrument,
        ClapFeature::Stereo,
        ClapFeature::Synthesizer,
    ];
}

impl Vst3Plugin for OrchPlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"lesOrchestraBass";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Instrument, Vst3SubCategory::Synth];
}

nih_export_clap!(OrchPlugin);
nih_export_vst3!(OrchPlugin);

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> InstrumentImage {
        InstrumentImage::from_bytes(DEFAULT_IMAGE).expect("вшитый образ обязан читаться")
    }

    #[test]
    fn plugin_engine_works_at_host_sample_rates() {
        // Прежде плагин отказывался работать, если частота хоста отличалась от
        // образной. Теперь один образ играет на любой разумной частоте.
        let img = image();
        let params = OrchParams::default();
        for fs in [44100.0, 48000.0, 96000.0] {
            let mut engine = Engine::new(&img, fs, 0.01, 0.02).unwrap();
            engine.note_on(33, 0.8, &params);
            let mut peak: f64 = 0.0;
            for _ in 0..(fs as usize / 4) {
                peak = peak.max(engine.tick().abs());
            }
            assert!(peak > 0.0 && peak.is_finite(), "на {fs} Гц не играет");
        }
    }

    #[test]
    fn a_normal_note_lands_in_the_full_scale_with_headroom() {
        // Ядро отдаёт ДАВЛЕНИЕ: одна нота доходит до полусотни. Раньше это шло
        // в хост как есть, и звук рвало постоянно. Перевод закреплён здесь,
        // чтобы не съехал молча: на ручках по умолчанию громкая нота должна
        // сидеть заметно ниже единицы, но и не шептать.
        let img = image();
        let params = OrchParams::default();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();

        engine.note_on(28, 1.0, &params); // E1 в полную силу
        let mut peak: f64 = 0.0;
        for _ in 0..(img.fs as usize * 2) {
            peak = peak.max((engine.tick() * OUTPUT_SCALE).abs());
        }
        assert!(peak < 0.7, "рвёт: пик {peak} полной шкалы");
        assert!(peak > 0.02, "шепчет: пик {peak} полной шкалы");
    }

    #[test]
    fn the_bow_keeps_sounding_under_any_expression() {
        // Та самая поломка: хост прислал нулевое послекасание, прижим упал ниже
        // минимума Шелленга, струна перестала прилипать — сперва звук как от
        // щипка, потом тишина. Проверяем не громкость в начале, а то, что нота
        // ЖИВА через три секунды: свободное затухание к этому времени уже ушло.
        let img = image();
        let params = OrchParams::default();

        for (name, pressure, brightness, velocity) in [
            ("послекасание в нуле", 0.0, 0.5, 0.3),
            ("послекасание в единице", 1.0, 0.5, 1.0),
            ("sul ponticello", 0.0, 1.0, 0.2),
            ("sul tasto", 0.0, 0.0, 0.2),
            ("всё в нуле", 0.0, 0.0, 0.0),
        ] {
            let mut engine = Engine::new(&img, img.fs, 0.05, 0.05).unwrap();
            engine.note_on(28, velocity, &params);
            engine.set_pressure_all(pressure);
            engine.set_brightness_all(brightness);

            let fs = img.fs as usize;
            for _ in 0..fs * 3 {
                engine.steer_all(&params);
                engine.tick();
            }
            let mut rms = 0.0;
            for _ in 0..fs / 2 {
                engine.steer_all(&params);
                let x = engine.tick();
                rms += x * x;
            }
            rms = (rms / (fs / 2) as f64).sqrt();

            // Порог не абсолютный: он бы привязал тест к громкости, а её мы
            // меняем. Сравниваем с той же нотой, у которой смычок сняли сразу,
            // — то есть с чистым затуханием. Смычок обязан быть громче него.
            let mut control = Engine::new(&img, img.fs, 0.05, 0.05).unwrap();
            control.note_on(28, velocity, &params);
            control.set_pressure_all(pressure);
            control.set_brightness_all(brightness);
            for _ in 0..fs / 20 {
                control.steer_all(&params);
                control.tick();
            }
            control.note_off(28);
            for _ in 0..fs * 3 {
                control.steer_all(&params);
                control.tick();
            }
            let mut decayed = 0.0;
            for _ in 0..fs / 2 {
                control.steer_all(&params);
                let x = control.tick();
                decayed += x * x;
            }
            decayed = (decayed / (fs / 2) as f64).sqrt();

            assert!(
                rms > decayed * 5.0,
                "{name}: смычок сорвался — через три секунды {rms}, а свободное затухание {decayed}"
            );
        }
    }

    #[test]
    fn the_new_knobs_actually_change_the_sound() {
        // Ручка, которая ничего не меняет, хуже отсутствующей: она врёт.
        // Поэтому каждая проверяется по звуку, а не по тому, что её приняли.
        let img = image();
        let fs = img.fs as usize;

        let render = |tweak: &dyn Fn(&mut OrchParams)| -> Vec<f64> {
            let mut params = OrchParams::default();
            tweak(&mut params);
            let mut engine = Engine::new(&img, img.fs, 0.02, 0.05).unwrap();
            engine.note_on(28, 0.8, &params);
            let mut out = Vec::with_capacity(fs);
            for _ in 0..fs {
                engine.steer_all(&params);
                out.push(engine.tick());
            }
            out
        };
        let diff = |a: &[f64], b: &[f64]| -> f64 {
            let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            let den: f64 = a.iter().map(|x| x * x).sum::<f64>().max(1e-30);
            (num / den).sqrt()
        };

        let base = render(&|_| {});

        let lin = |lo: f32, hi: f32| FloatRange::Linear { min: lo, max: hi };

        let grip = render(&|p| p.rosin_grip = FloatParam::new("g", 1.15, lin(0.55, 1.15)));
        assert!(diff(&base, &grip) > 0.05, "сцепление канифоли не слышно");

        let slip = render(&|p| p.rosin_slip = FloatParam::new("s", 0.5, lin(0.12, 0.5)));
        assert!(diff(&base, &slip) > 0.05, "скольжение канифоли не слышно");

        let knee = render(&|p| p.rosin_knee = FloatParam::new("k", 0.06, lin(0.008, 0.06)));
        assert!(diff(&base, &knee) > 0.05, "срыв канифоли не слышен");

        let body = render(&|p| p.body_damping = FloatParam::new("b", 3.0, lin(0.45, 3.0)));
        assert!(diff(&base, &body) > 0.02, "затухание корпуса не слышно");

        let tune = render(&|p| p.master_tune = FloatParam::new("t", 50.0, lin(-100.0, 100.0)));
        assert!(diff(&base, &tune) > 0.05, "подстрой не слышен");
    }

    #[test]
    fn every_factory_cc_is_distinct_and_covers_every_knob() {
        // Два энкодера на одну величину — молча неработающий энкодер.
        let mut ccs: Vec<u8> = FACTORY_CC_MAP.iter().map(|(c, _)| *c).collect();
        ccs.sort_unstable();
        let before = ccs.len();
        ccs.dedup();
        assert_eq!(before, ccs.len(), "номер контроллера занят дважды");

        let mut seen: Vec<usize> = FACTORY_CC_MAP.iter().map(|(_, k)| k.index()).collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(
            seen.len(),
            Knob::COUNT,
            "не все величины попали на крутилки"
        );
    }

    #[test]
    fn a_controller_knob_reaches_the_sound() {
        // Крутилка обязана менять звук, а не только приниматься. Проверяем
        // каждую по рендеру: приняли — значит слышно.
        let img = image();
        let params = OrchParams::default();
        let fs = img.fs as usize;

        // Снятие слышно только ПОСЛЕ снятия ноты, поэтому нота отпускается
        // посередине: иначе тест проверял бы не ту половину звука.
        let render = |cc: Option<(u8, f32)>| -> Vec<f64> {
            let mut engine = Engine::new(&img, img.fs, 0.02, 0.05).unwrap();
            if let Some((n, v)) = cc {
                assert!(engine.controls.accept(n, v), "контроллер {n} не узнан");
            }
            engine.note_on(28, 0.8, &params);
            let mut out = Vec::with_capacity(fs);
            for i in 0..fs {
                if i == fs / 2 {
                    engine.note_off(28);
                }
                engine.steer_all(&params);
                out.push(engine.tick());
            }
            out
        };
        let diff = |a: &[f64], b: &[f64]| -> f64 {
            let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            let den: f64 = a.iter().map(|x| x * x).sum::<f64>().max(1e-30);
            (num / den).sqrt()
        };

        let base = render(None);
        // Громкость проверяется отдельно: она живёт за движком, на выходе.
        for &(cc, knob) in FACTORY_CC_MAP.iter() {
            if knob == Knob::Gain {
                continue;
            }
            // Крутим в дальний от середины край, чтобы разница была заведомо слышна.
            let turned = render(Some((cc, if knob == Knob::Tune { 1.0 } else { 0.95 })));
            assert!(
                diff(&base, &turned) > 0.01,
                "контроллер {cc} ({knob:?}) не слышен"
            );
        }
    }

    #[test]
    fn an_untouched_knob_leaves_the_host_in_charge() {
        // Пока крутилку не тронули, значение берётся из параметра: иначе
        // автоматизация хоста ломалась бы сама собой при загрузке проекта.
        let mut c = Controls::default();
        assert_eq!(c.get(Knob::RosinGrip, 0.85), 0.85);
        assert!(c.accept(77, 1.0));
        assert_eq!(c.get(Knob::RosinGrip, 0.85), 1.15, "крутилка не перебила");
        c.clear();
        assert_eq!(c.get(Knob::RosinGrip, 0.85), 0.85, "сброс не вернул хосту");
    }

    #[test]
    fn an_unknown_controller_is_left_alone() {
        let mut c = Controls::default();
        assert!(!c.accept(3, 1.0), "чужой контроллер принят за свой");
    }

    #[test]
    fn level_is_the_same_at_every_host_sample_rate() {
        let img = image();
        let params = OrchParams::default();
        for fs in [44100.0, 48000.0, 88200.0, 96000.0] {
            let mut engine = Engine::new(&img, fs, 0.02, 0.05).unwrap();
            engine.note_on(28, 1.0, &params);
            let mut peak: f64 = 0.0;
            for _ in 0..(fs as usize * 3) {
                engine.steer_all(&params);
                peak = peak.max((engine.tick() * OUTPUT_SCALE).abs());
            }
            eprintln!("fs {fs}: пик {peak:.3} полной шкалы");
            assert!(peak < 0.7, "на {fs} Гц пик {peak} — перегруз");
        }
    }

    #[test]
    fn nothing_in_the_parameter_space_clips() {
        // Плагин не имеет права перегружать НИ НА ОДНОЙ комбинации собственных
        // ручек. Уровень уже дважды привязывали к точке — к штатной ноте
        // (docs/DECISIONS.md #14) и к одному смычку (#17), — и оба раза сверху
        // оставался запас в полтора десятка децибел. Поэтому перебор, и в нём
        // ОБЯЗАНЫ быть все ручки, включая канифоль и корпус.
        let img = image();
        let lin = |lo: f32, hi: f32| FloatRange::Linear { min: lo, max: hi };
        let mut worst = 0.0f64;
        let mut worst_at = String::new();

        // Края диапазонов: громче всего именно там, середина никого не удивит.
        let bows = [
            (0.01f32, 0.0f32, 0.22f32),
            (0.18, 0.5, 0.09),
            (0.4, 1.0, 0.035),
        ];
        // Канифоль: вялая и предельно цепкая. Корпус: заглушённый и звонкий.
        let rosins = [(0.55f32, 0.5f32, 0.06f32), (1.15, 0.12, 0.008)];
        let bodies = [0.45f32, 3.0];

        for &host_fs in &[44100.0f64, 48000.0] {
            for &(speed, press, beta) in bows.iter() {
                for &(grip, slip, knee) in rosins.iter() {
                    for &body in bodies.iter() {
                        let params = OrchParams {
                            bow_speed: FloatParam::new("s", speed, lin(0.01, 0.4)),
                            force_scale: FloatParam::new("p", press, lin(0.0, 1.0)),
                            bow_position: FloatParam::new("b", beta, lin(0.035, 0.22)),
                            rosin_grip: FloatParam::new("g", grip, lin(0.55, 1.15)),
                            rosin_slip: FloatParam::new("l", slip, lin(0.12, 0.5)),
                            rosin_knee: FloatParam::new("k", knee, lin(0.008, 0.06)),
                            body_damping: FloatParam::new("d", body, lin(0.45, 3.0)),
                            ..Default::default()
                        };
                        let mut engine = Engine::new(&img, host_fs, 0.02, 0.05).unwrap();
                        // Аккорд впритык — теперь он честно занимает четыре струны.
                        for &n in &[45u8, 48, 52, 55] {
                            engine.note_on(n, 1.0, &params);
                        }
                        engine.set_pressure_all(1.0);
                        let mut peak: f64 = 0.0;
                        for _ in 0..(host_fs as usize * 2) {
                            engine.steer_all(&params);
                            peak = peak.max((engine.tick() * OUTPUT_SCALE).abs());
                        }
                        if peak > worst {
                            worst = peak;
                            worst_at = format!(
                                "{host_fs} Гц, смычок {speed}/{press}/{beta}, канифоль {grip}/{slip}/{knee}, корпус {body}"
                            );
                        }
                    }
                }
            }
        }
        eprintln!(
            "громче всего: {worst:.3} полной шкалы ({:+.1} dBFS) — {worst_at}",
            20.0 * worst.log10()
        );
        assert!(worst < 2.0, "перегруз {worst} при {worst_at}");
        assert!(
            worst > 0.3,
            "запаса слишком много, инструмент шепчет: {worst}"
        );
    }

    #[test]
    fn embedded_image_is_a_contrabass() {
        let img = image();
        assert_eq!(img.strings.len(), 4);
        assert!((img.fs - 48000.0).abs() < 1e-9);
        let mut pitches: Vec<f64> = img.strings.iter().map(|s| s.f0).collect();
        pitches.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // E1 A1 D2 G2 с точностью до строя паспорта
        for (got, want) in pitches.iter().zip([41.2, 55.0, 73.42, 98.0]) {
            assert!((got / want - 1.0).abs() < 0.01, "{got} против {want}");
        }
        assert!(!img.body.freqs.is_empty());
    }

    #[test]
    fn engine_plays_a_note_and_falls_silent_after_release() {
        let img = image();
        let params = OrchParams::default();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();

        engine.note_on(40, 0.8, &params); // E2
        let mut peak: f64 = 0.0;
        for _ in 0..(img.fs as usize / 2) {
            peak = peak.max(engine.tick().abs());
        }
        assert!(peak > 0.0, "нота не зазвучала");
        assert!(peak.is_finite());

        engine.note_off(40);
        for _ in 0..(img.fs as usize) {
            engine.tick();
        }
        let mut after: f64 = 0.0;
        for _ in 0..4800 {
            after = after.max(engine.tick().abs());
        }
        assert!(after < peak, "после снятия смычка звук не спадает");
    }

    #[test]
    fn a_flurry_of_keys_decays_after_release() {
        // Воспроизведение живой игры: ноты идут шквалом, больше числа струн,
        // включая клавиши выше диапазона контрабаса; струны перехватываются
        // на лету, ещё звеня. После отпускания всего звук обязан затухнуть —
        // смычок снят, энергии больше неоткуда взяться.
        let img = image();
        let params = OrchParams::default();
        let fs = img.fs;
        let mut engine = Engine::new(&img, fs, 0.02, 0.05).unwrap();

        let flurry = [28u8, 33, 38, 45, 52, 60, 67, 72, 79, 84, 88, 91];
        for &n in &flurry {
            engine.note_on(n, 1.0, &params);
            for _ in 0..(fs as usize / 10) {
                engine.steer_all(&params);
                let v = engine.tick();
                assert!(v.is_finite(), "не конечное значение на ноте {n}");
            }
        }
        for &n in &flurry {
            engine.note_off(n);
        }

        let mut tail = 0.0f64;
        for i in 0..(fs as usize * 4) {
            let v = engine.tick();
            assert!(v.is_finite(), "не конечное значение после отпускания, отсчёт {i}");
            if i > fs as usize * 3 {
                tail = tail.max(v.abs());
            }
        }
        assert!(tail < 1e-3, "после снятия смычка не затухает: хвост {tail}");
    }

    #[test]
    fn each_note_takes_its_own_string() {
        let img = image();
        let params = OrchParams::default();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();

        engine.note_on(28, 0.8, &params); // E1 — нижняя струна
        engine.note_on(43, 0.8, &params); // G2 — верхняя
        let busy = engine.held.iter().filter(|h| h.is_some()).count();
        assert_eq!(busy, 2, "две ноты обязаны занять две разные струны");
    }

    #[test]
    fn note_off_releases_only_its_own_string() {
        let img = image();
        let params = OrchParams::default();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();
        engine.note_on(28, 0.8, &params);
        engine.note_on(43, 0.8, &params);
        engine.note_off(28);
        assert_eq!(engine.held.iter().filter(|h| h.is_some()).count(), 1);
    }

    #[test]
    fn pressure_raises_the_bow_force_of_a_sounding_note() {
        let img = image();
        let params = OrchParams::default();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();
        engine.note_on(33, 0.8, &params);
        engine.steer_all(&params);
        let soft = engine.rides[engine.string_of(33).unwrap()].target().0;

        engine.set_pressure(33, 1.0);
        engine.steer_all(&params);
        let hard = engine.rides[engine.string_of(33).unwrap()].target().0;
        assert!(hard > soft, "давление обязано доходить до прижима");
    }

    #[test]
    fn brightness_moves_the_bow_toward_the_bridge() {
        let img = image();
        let params = OrchParams::default();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();
        engine.note_on(33, 0.8, &params);

        // Больше яркости — смычок ближе к подставке, и по Шелленгу прижим растёт.
        engine.set_brightness(33, 1.0);
        engine.steer_all(&params);
        let near_bridge = engine.rides[engine.string_of(33).unwrap()].target().0;

        engine.set_brightness(33, 0.0);
        engine.steer_all(&params);
        let near_fingerboard = engine.rides[engine.string_of(33).unwrap()].target().0;
        assert!(near_bridge > near_fingerboard);
    }

    #[test]
    fn bow_direction_alternates_between_notes() {
        let img = image();
        let params = OrchParams::default();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();
        engine.note_on(28, 0.8, &params);
        let first = engine.rides[engine.string_of(28).unwrap()].target().1;
        engine.note_off(28);
        engine.note_on(28, 0.8, &params);
        let second = engine.rides[engine.string_of(28).unwrap()].target().1;
        assert!(
            first * second < 0.0,
            "смычок обязан идти в другую сторону: {first} и {second}"
        );
    }

    #[test]
    fn tuning_and_bend_do_not_break_the_instrument() {
        let img = image();
        let params = OrchParams::default();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();
        engine.note_on(33, 0.8, &params);
        for semis in [-2.0f32, -0.5, 0.0, 0.5, 2.0] {
            engine.set_note_tuning(33, semis);
            engine.set_bend(0.5 + semis / 8.0);
            let mut peak: f64 = 0.0;
            for _ in 0..2400 {
                peak = peak.max(engine.tick().abs());
            }
            assert!(peak.is_finite(), "подстрой {semis} развалил инструмент");
        }
    }

    #[test]
    fn expression_on_a_silent_note_is_ignored() {
        let img = image();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();
        engine.set_pressure(60, 1.0);
        engine.set_brightness(60, 1.0);
        engine.set_note_tuning(60, 2.0);
        for _ in 0..480 {
            assert_eq!(engine.tick(), 0.0);
        }
    }

    #[test]
    fn silence_stays_silent() {
        let img = image();
        let mut engine = Engine::new(&img, img.fs, 0.01, 0.02).unwrap();
        for _ in 0..4800 {
            assert_eq!(engine.tick(), 0.0);
        }
    }

    #[test]
    fn default_force_lands_in_the_helmholtz_band() {
        // Проверка связи параметров с физикой: при штатных значениях прижим
        // обязан попасть в измеренную область, иначе плагин звучит мимо режима.
        let params = OrchParams::default();
        let beta = params.bow_position.default_plain_value() as f64;
        let speed = params.bow_speed.default_plain_value() as f64;
        let knob = params.force_scale.default_plain_value() as f64;
        let f = force_in_band(3.47, speed, beta, bow_depth(knob, &Voice::default()));
        // Область масштабируется скоростью смычка линейно, поэтому сверяться
        // с числами, снятыми при 0.05 м/с, нельзя — только с самой областью.
        let (lo, hi) = schelleng_band(3.47, speed, beta);
        assert!(f > lo && f < hi, "прижим {f} вне области {lo}…{hi} Н");
    }

    #[test]
    fn cello_instrument_selection_works_and_sounds() {
        let img = image();
        let params = OrchParams {
            kind: EnumParam::new("k", InstrumentKind::Cello),
            ..OrchParams::default()
        };
        let mut engine = Engine::new(&img, img.fs, 0.02, 0.05).unwrap();
        engine.steer_all(&params);
        assert_eq!(engine.current_kind, InstrumentKind::Cello);
        engine.note_on(36, 0.8, &params);
        let fs = img.fs as usize;
        let mut peak: f64 = 0.0;
        for _ in 0..fs {
            engine.steer_all(&params);
            peak = peak.max(engine.tick().abs());
        }
        assert!(peak > 0.05, "виолончель обязана звучать, peak = {peak}");
    }

    #[test]
    fn stereo_body_stage_decorrelates_while_perfectly_mono_compatible() {
        let mut stage = StereoBodyStage::new(48000.0);
        let mut max_diff: f32 = 0.0;
        for i in 0..4800 {
            let t = i as f32 / 48000.0;
            let mid = (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            let (l, r) = stage.process(mid, 0.5);
            max_diff = max_diff.max((l - r).abs());
            let mono_sum = (l + r) * 0.5;
            assert!((mono_sum - mid).abs() < 1e-6, "mono compatibility violated");
        }
        assert!(max_diff > 0.05, "stereo stage must provide decorrelation");
    }

    #[test]
    fn pizzicato_technique_plucks_and_decays() {
        let img = image();
        let params = OrchParams {
            technique: EnumParam::new("t", Technique::Pizzicato),
            ..OrchParams::default()
        };
        let mut engine = Engine::new(&img, img.fs, 0.02, 0.05).unwrap();
        engine.steer_all(&params);
        engine.note_on(36, 0.9, &params);
        let mut early_energy = 0.0f64;
        let mut late_energy = 0.0f64;
        let fs = img.fs as usize;
        for i in 0..fs {
            let sample = engine.tick();
            if i < fs / 4 {
                early_energy += sample * sample;
            } else if i > fs / 2 {
                late_energy += sample * sample;
            }
        }
        assert!(early_energy > 1e-6, "pizzicato pluck must produce sound");
        assert!(late_energy < early_energy * 0.5, "pizzicato must decay naturally");
    }
}
