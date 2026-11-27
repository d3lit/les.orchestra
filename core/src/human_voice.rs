//! Experimental parametric source/filter voice. No recorded audio.
//! This module is an acoustic approximation, not an anatomical fold solver.

use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy)]
pub struct VoiceParams {
    /// Continuous a/e/i/o/u path, 0..1.
    pub vowel: f64,
    /// Resonance frequency multiplier, independent of F0.
    pub tract: f64,
    pub breath: f64,
    pub whisper: f64,
    /// Continuous modal-to-head source shape, not a biomechanical register model.
    pub register: f64,
    pub vibrato: f64,
    pub tremor: f64,
    pub roughness: f64,
    pub nasality: f64,
    pub focus: f64,
    pub consonant: f64,
    /// Coupling of a 70 Hz false-fold oscillator into the glottal flow, 0..1.
    /// Not a second sine at F0/2.
    pub folds: f64,
    /// Irregular stretch of the glottal period and a shorter open/close. Not tissue.
    pub fry: f64,
    /// Every other glottal pulse quieter. Subharmonic at F0/2, not the 70 Hz fold.
    pub kargyraa: f64,
    pub attack: f64,
    pub release: f64,
}

impl Default for VoiceParams {
    fn default() -> Self {
        Self { vowel: 0.0, tract: 1.0, breath: 0.05, whisper: 0.0,
            register: 0.0, vibrato: 0.0, tremor: 0.0, roughness: 0.0,
            nasality: 0.0, focus: 0.0, consonant: 0.0, folds: 0.0, fry: 0.0,
            kargyraa: 0.0, attack: 0.014, release: 0.08 }
    }
}

#[derive(Clone, Copy, Default)]
struct Resonance { y1: f64, y2: f64 }

impl Resonance {
    // Two-pole damped acoustic mode, normalized near its centre frequency.
    fn tick(&mut self, x: f64, f: f64, bandwidth: f64, fs: f64) -> f64 {
        let w = TAU * f.clamp(30.0, fs * 0.40) / fs;
        let r = (-PI * bandwidth / fs).exp();
        let y = (1.0-r) * w.sin() * x + 2.0*r*w.cos()*self.y1-r*r*self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    // Positive-real bandpass resonator (zeros at DC and Nyquist).
    // Peak gain at `f` is 0.5 for any centre frequency and bandwidth;
    // with alternating signs (+, -, +, -, +) adjacent formants add in phase
    // across every inter-formant valley without subtracting at low F0.
    fn tick_band(&mut self, x: f64, f: f64, bandwidth: f64, fs: f64) -> f64 {
        let w = TAU * f.clamp(30.0, fs * 0.40) / fs;
        let r = (-PI * bandwidth / fs).exp();
        let x_in = 0.30 * (1.0 - r * r) * x;
        let w0 = x_in + 2.0 * r * w.cos() * self.y1 - r * r * self.y2;
        let bp = w0 - self.y2;
        self.y2 = self.y1;
        self.y1 = w0;
        bp
    }
}

#[derive(Clone, Copy)]
struct LfPulse {
    alpha: f64,
    e0: f64,
    epsilon: f64,
    shift: f64,
    delta: f64,
    te: f64,
    omega: f64,
}

impl LfPulse {
    fn sample(self, t: f64) -> f64 {
        if t > self.te {
            (-(-self.epsilon * (t - self.te)).exp() + self.shift) / self.delta
        } else {
            self.e0 * (self.alpha * t).exp() * (self.omega * t).sin()
        }
    }
}

/// Pink Trombone / Fant 1995: Rd from tenseness, then Ra, Rk, Rg.
fn lf_from_tenseness(tenseness: f64) -> LfPulse {
    let rd = (3.0 * (1.0 - tenseness)).clamp(0.5, 2.7);
    // Textbook Ra at this Rd puts the spectral knee near 500 Hz, and the
    // vowel above 1 kHz disappears under the fundamental. Shorter return.
    let ra = (-0.01 + 0.048 * rd) * 0.32;
    let rk = 0.224 + 0.118 * rd;
    let denom = 0.11 * rd - ra * (0.5 + 1.2 * rk);
    let rg = if denom.abs() < 1e-4 { 1.0 } else { (rk / 4.0) * (0.5 + 1.2 * rk) / denom };
    let ta = ra.max(0.008);
    let tp = 1.0 / (2.0 * rg.max(0.2));
    let te = (tp * (1.0 + rk)).clamp(tp + 0.02, 0.92);
    let epsilon = 1.0 / ta;
    let shift = (-epsilon * (1.0 - te)).exp();
    let delta = (1.0 - shift).max(1e-4);
    let rhs = ((1.0 / epsilon) * (shift - 1.0) + (1.0 - te) * shift) / delta;
    let lower = -(te - tp) / 2.0 + rhs;
    let upper = -lower;
    let omega = PI / tp;
    let s = (omega * te).sin();
    let y = -PI * s * upper / (tp * 2.0);
    let span = tp / 2.0 - te;
    if y > 1e-8 && span.abs() > 1e-4 && s.abs() > 1e-6 {
        let mut alpha = (y.ln() / span).clamp(0.0, 8.0);
        let cot_wt = (omega * te).cos() / s;
        for _ in 0..2 {
            let eat = (-alpha * te).exp();
            let num = omega * eat / s + alpha - omega * cot_wt;
            let den = alpha * alpha + omega * omega;
            let f_err = num / den - rhs;
            let d_num = -te * omega * eat / s + 1.0;
            let df = (d_num * den - 2.0 * alpha * num) / (den * den);
            if df.abs() > 1e-9 {
                alpha = (alpha - f_err / df).clamp(-2.0, 12.0);
            }
        }
        let e0 = -1.0 / (s * (alpha * te).exp());
        if alpha.is_finite() && e0.is_finite() {
            return LfPulse { alpha, e0, epsilon, shift, delta, te, omega };
        }
    }
    LfPulse { alpha: 0.0, e0: 1.0, epsilon, shift, delta, te, omega }
}

pub struct HumanVoice {
    fs: f64,
    phase: f64,
    lfo: f64,
    pitch: f64,
    pitch_target: f64,
    gate: f64,
    envelope: f64,
    noise_prev: f64,
    jitter: f64,
    seed: u32,
    modes: [Resonance; 5],
    low_f1: Resonance,
    chest: Resonance,
    epilarynx: Resonance,
    trachea: Resonance,
    nasal: Resonance,
    tract_ret: f64,
    vent_pressure: f64,
    flow_state: f64,
    lr_phase: f64,
    sup_f: [f64; 16],
    sup_b: [f64; 16],
    sub_f: [f64; 12],
    sub_b: [f64; 12],
    pir_f: [f64; 3],
    pir_b: [f64; 3],
    lip_lp: f64,
    body_delay: [f64; 64],
    body_w: usize,
    chest_lp: f64,
    breath_lp1: f64,
    breath_lp2: f64,
    drift_lp: f64,
    tremor_bp: f64,
    notch_x1: f64,
    notch_x2: f64,
    notch_y1: f64,
    notch_y2: f64,
    shape: VoiceParams,
    formants: [f64; 5],
    onset: f64,
    /// False-fold phase in cycles. Natural rate is 70 Hz, independent of the note.
    fold_phase: f64,
    /// Period multiplier, held for one glottal cycle. 1 keeps the step f0/fs.
    fry_mul: f64,
    /// Lowpass state for the held constriction noise.
    hiss: f64,
    /// 0 or 1, flipped only when the glottal phase actually wraps.
    alt: f64,
    /// Kargyraa drone phase, in cycles, and the integer divider held for one drone cycle.
    karg_phase: f64,
    karg_n: f64,
    /// Two-pole highpass state for the drone pulse. Keeps the 67 Hz fundamental
    /// under the melody partial.
    karg_x1: f64,
    karg_hp: f64,
    karg_x2: f64,
    karg_hp2: f64,
    /// Seconds, for the Klatt flutter sines.
    seconds: f64,
    /// Liljencrants–Fant pulse, rebuilt once per glottal cycle.
    lf: LfPulse,
}

impl HumanVoice {
    pub fn new(fs: f64) -> Self {
        Self { fs: if fs.is_finite() { fs.clamp(8000.0, 384000.0) } else { 48000.0 },
            phase: 0.0, lfo: 0.0, pitch: 140.0, pitch_target: 140.0,
            gate: 0.0, envelope: 0.0, noise_prev: 0.0,
            jitter: 0.0, seed: 0x12345678, modes: [Resonance::default(); 5],
            low_f1: Resonance::default(), chest: Resonance::default(),
            epilarynx: Resonance::default(), trachea: Resonance::default(),
            nasal: Resonance::default(),
            tract_ret: 0.0, vent_pressure: 0.0, flow_state: 0.0, lr_phase: 0.0,
            sup_f: [0.0; 16], sup_b: [0.0; 16],
            sub_f: [0.0; 12], sub_b: [0.0; 12],
            pir_f: [0.0; 3], pir_b: [0.0; 3], lip_lp: 0.0,
            body_delay: [0.0; 64], body_w: 0, chest_lp: 0.0,
            breath_lp1: 0.0, breath_lp2: 0.0,
            drift_lp: 0.0, tremor_bp: 0.0,
            notch_x1: 0.0, notch_x2: 0.0, notch_y1: 0.0, notch_y2: 0.0,
            shape: VoiceParams::default(),
            formants: [700.0, 1200.0, 2500.0, 3500.0, 4500.0], onset: 0.0,
            fold_phase: 0.0, fry_mul: 1.0, alt: 0.0, hiss: 0.0,
            karg_phase: 0.0, karg_n: 2.0, karg_x1: 0.0, karg_hp: 0.0,
            karg_x2: 0.0, karg_hp2: 0.0, seconds: 0.0,
            lf: lf_from_tenseness(0.78) }
    }

    pub fn note_on(&mut self, hz: f64, velocity: f64) {
        self.set_pitch(hz);
        self.gate = clean(velocity, 0.0, 1.0, 0.0);
        self.onset = self.gate;
    }

    pub fn set_pitch(&mut self, hz: f64) { self.pitch_target = clean(hz, 40.0, 1000.0, 140.0); }
    pub fn note_off(&mut self) { self.gate = 0.0; }
    pub fn formants(&self) -> [f64; 5] { self.formants }

    pub fn tick(&mut self, target: &VoiceParams) -> f64 {
        let slew = 1.0 - (-1.0 / (0.015 * self.fs)).exp();
        macro_rules! smooth {
            ($field:ident, $lo:expr, $hi:expr, $fallback:expr) => {
                self.shape.$field += slew * (clean(target.$field, $lo, $hi, $fallback) - self.shape.$field);
            }
        }
        smooth!(vowel, 0.0, 1.0, 0.0); smooth!(tract, 0.6, 1.8, 1.0);
        smooth!(breath, 0.0, 1.0, 0.0); smooth!(whisper, 0.0, 1.0, 0.0);
        // Aspiration only while the register knob is still moving.
        let register_gap = (clean(target.register, 0.0, 1.0, 0.0) - self.shape.register).abs();
        smooth!(register, 0.0, 1.0, 0.0); smooth!(vibrato, 0.0, 1.0, 0.0);
        smooth!(tremor, 0.0, 1.0, 0.0); smooth!(roughness, 0.0, 1.0, 0.0);
        smooth!(nasality, 0.0, 1.0, 0.0); smooth!(focus, 0.0, 1.0, 0.0);
        smooth!(consonant, 0.0, 1.0, 0.0); smooth!(folds, 0.0, 1.0, 0.0);
        smooth!(fry, 0.0, 1.0, 0.0); smooth!(kargyraa, 0.0, 1.0, 0.0);
        let p = self.shape;
        let time = if self.gate > self.envelope { target.attack } else { target.release };
        self.envelope += (self.gate - self.envelope) * (1.0-(-1.0/(clean(time, 0.002, 1.0, 0.08)*self.fs)).exp());
        if self.envelope < 1e-10 && self.gate == 0.0 { self.envelope = 0.0; }
        self.pitch += slew * (self.pitch_target-self.pitch);
        self.seed ^= self.seed << 13; self.seed ^= self.seed >> 17; self.seed ^= self.seed << 5;
        let noise = self.seed as f64 / u32::MAX as f64 * 2.0 - 1.0;
        self.jitter += (noise-self.jitter) * (1.0-(-TAU*30.0/self.fs).exp());
        self.drift_lp += (noise - self.drift_lp) * (1.0 - (-TAU * 1.6 / self.fs).exp());
        self.tremor_bp += (self.jitter - self.tremor_bp) * (1.0 - (-TAU * 6.5 / self.fs).exp());
        let phys_drift = self.drift_lp * 1.6;
        let phys_trem = (self.tremor_bp - self.drift_lp) * 1.8;
        self.lfo = (self.lfo + 5.5/self.fs).fract();
        self.seconds += 1.0 / self.fs;
        // Klatt 1990: three slow sines + multi-level physiological micro-tremor. About ±1.5% of F0.
        let flutter = ((TAU * 12.7 * self.seconds).sin()
            + (TAU * 7.1 * self.seconds).sin()
            + (TAU * 4.7 * self.seconds).sin()) / 3.0
            + 0.14 * phys_trem
            + 0.10 * phys_drift;
        let cents = 70.0*p.vibrato*(TAU*self.lfo).sin() + 120.0*p.roughness*self.jitter;
        let f0 = self.pitch * 2.0_f64.powf(cents/1200.0) * (1.0 + 0.015 * flutter);
        // Hold the period multiplier for the whole cycle; pick the next one
        // only as this cycle wraps. Fry 0 leaves the step at f0/fs.
        let step = f0 / self.fs / self.fry_mul;
        if self.phase + step >= 1.0 {
            let unit = (self.jitter.clamp(-1.0, 1.0) + 1.0) * 0.5;
            // Centred on 1 so fry wanders around the commanded pitch.
            self.fry_mul = 1.0 + p.fry * 0.45 * (unit * 2.0 - 1.0);
        }
        let prev_phase = self.phase;
        self.phase = (self.phase + f0 / self.fs / self.fry_mul).fract();
        // The fry prediction can disagree with this step, so the flip follows the real wrap.
        if self.phase < prev_phase {
            self.alt = 1.0 - self.alt;
            // Above the Pink Trombone lax default (0.6): that setting left the
            // fundamental louder than the vowel. Near 1 is the robotic closure.
            let tense = (0.78 - 0.25 * p.register + 0.30 * p.fry).clamp(0.15, 0.95);
            self.lf = lf_from_tenseness(tense);
        }
        // Liljencrants–Fant flow derivative (Fant, Liljencrants & Lin 1985),
        // coupled with two-mass mucosal wave secondary closure, left/right fold
        // micro-asymmetry, Morgagni ventricle pressure, and returning waveguide
        // reflections from the epilarynx and subglottal trachea.
        let low_reg = ((165.0 - f0) / 95.0).clamp(0.0, 1.0) * (1.0 - 0.65 * p.register);
        self.lr_phase = (self.lr_phase + (2.4 + 1.8 * phys_trem) / self.fs).fract();
        let lr_slip = (TAU * self.lr_phase).sin() * 0.45 + 0.35 * phys_drift + 0.20 * self.jitter;
        let lr_shift = 0.0028 * low_reg * lr_slip;
        let lf_l = self.lf.sample((self.phase + 1.0 + lr_shift).fract());
        let lf_r = self.lf.sample((self.phase + 1.0 - lr_shift).fract());
        let lf_main = 0.52 * lf_l + 0.48 * lf_r;
        let p_upper = (self.phase + 1.0 - 0.046).fract();
        let lf_upper = self.lf.sample(p_upper) * (0.14 + 0.22 * low_reg) * (1.0 - 0.55 * p.register);
        let open_phase = if self.phase < self.lf.te {
            (PI * self.phase / self.lf.te.max(0.05)).sin()
        } else {
            0.0
        };
        // Returning wave from epilarynx (sup_b[0]), trachea (sub_b[0]), and Morgagni ventricle
        let p_supra_ret = self.sup_b[0];
        let p_sub_ret = self.sub_b[0];
        let p_lung_am = (1.0 + 0.045 * phys_drift + 0.025 * phys_trem).clamp(0.88, 1.14);
        let delta_p = (1.0 + 0.22 * (open_phase * (p_sub_ret - p_supra_ret + 0.35 * self.tract_ret)).tanh()) * p_lung_am;
        let target_flow = open_phase * delta_p;
        let inert_rate = if target_flow > self.flow_state { 0.28 } else { 0.78 };
        self.flow_state += inert_rate * (target_flow - self.flow_state);
        let open_ripple = open_phase * (0.20 * (p_supra_ret - p_sub_ret) + 0.12 * self.tract_ret);
        let lf = (lf_main + lf_upper) * delta_p + open_ripple;
        // Aeroacoustic dipole vortex spectrum (550..2100 Hz) + warm posterior glottal chink flow:
        let a_b1 = 1.0 - (-TAU * 2100.0 / self.fs).exp();
        let a_b2 = 1.0 - (-TAU * 360.0 / self.fs).exp();
        self.breath_lp1 += a_b1 * (noise - self.breath_lp1);
        self.breath_lp2 += a_b2 * (self.breath_lp1 - self.breath_lp2);
        let vortex_turb = (self.breath_lp1 - 0.72 * self.breath_lp2) * 1.48;
        let chink_flow = 0.58 * self.breath_lp1 + 0.52 * vortex_turb;

        let tense_now = (0.78 - 0.25 * p.register + 0.30 * p.fry).clamp(0.15, 0.95);
        let aspiration = (1.0 - tense_now.sqrt()) * (0.035 + 0.055 * open_phase) * vortex_turb;
        let mut voiced = (lf + aspiration) * (1.0 + 0.04 * flutter);
        // Kargyraa: the pulse rate is the played note divided by the integer
        // nearest 70 Hz, held for one drone cycle. The played note itself is
        // put back afterwards as one narrow partial. Knob at 0 keeps `voiced`.
        let mut drone_hz = f0 / self.karg_n;
        if self.karg_phase + drone_hz / self.fs >= 1.0 {
            self.karg_n = (f0 / 70.0).round().clamp(2.0, 16.0);
            drone_hz = f0 / self.karg_n;
        }
        let prev_karg = self.karg_phase;
        self.karg_phase = (self.karg_phase + drone_hz / self.fs).fract();
        // One sample per drone cycle. The formant bank turns it into the comb.
        // The amplitude looks large because each resonator's input gain is tiny.
        let click = if self.karg_phase < prev_karg { 8.8 } else { 0.0 };
        let hp_a = (-TAU * 90.0 / self.fs).exp();
        let hp1 = hp_a * (self.karg_hp + click - self.karg_x1);
        self.karg_x1 = click;
        self.karg_hp = hp1;
        let hp = hp_a * (self.karg_hp2 + hp1 - self.karg_x2);
        self.karg_x2 = hp1;
        self.karg_hp2 = hp;
        voiced = voiced * (1.0 - p.kargyraa) + hp * p.kargyraa;
        let breath_tau = std::f64::consts::TAU;
        let breath_wave = 0.65 * (breath_tau * 1.45 * self.seconds).sin()
            + 0.35 * (breath_tau * 2.85 * self.seconds + 0.7).sin()
            + 0.35 * phys_drift;
        let env_lung = (1.0 + 0.048 * breath_wave + 0.024 * phys_trem).clamp(0.86, 1.16);
        voiced *= env_lung;
        // Injection lock: a 70 Hz fold is kicked by the glottal pulse toward
        // one cycle per two pulses. The flow is gated by the fold opening.
        let pulse = open_phase;
        let fold_hz = 70.0;
        let err = (TAU * (self.phase - 2.0 * self.fold_phase)).sin();
        self.fold_phase = (self.fold_phase + fold_hz / self.fs + p.folds * 0.04 * pulse * err).fract();
        let opening = 0.5 * (1.0 - (TAU * self.fold_phase).cos());
        let aperture = 1.0 - p.folds * 0.65 * (1.0 - opening);
        // Morgagni laryngeal ventricle cavity between true and false folds:
        let vent_in = voiced * aperture - 0.35 * p_supra_ret;
        self.vent_pressure = (0.68 * self.vent_pressure + 0.32 * vent_in).clamp(-2.5, 2.5);
        // Reynolds-number pulsed glottal jet vortex shedding + posterior arytenoid chink + pre-phonatory onset puff:
        let jet_pulse = 0.38
            + 0.62 * open_phase
            + 0.22 * lf.abs().min(1.5)
            + 0.24 * p.folds * (1.0 - opening);
        let onset_puff = self.onset * (0.20 * p.breath + 0.14 * p.whisper);
        let sub_mod = 1.0 + 0.18 * p_sub_ret.tanh();
        let air = (vortex_turb * jet_pulse * (0.15 * p.breath + 0.25 * p.whisper)
            + chink_flow * (0.10 * p.breath + 0.22 * p.whisper + onset_puff))
            * sub_mod;
        let source = ((voiced * aperture + 0.16 * self.vent_pressure * low_reg) * (1.0-p.whisper) + air + vortex_turb * 0.55 * register_gap) * self.envelope
            * (1.0-0.25*p.tremor + 0.25*p.tremor*(TAU*self.lfo*0.73).sin());

        // Bidirectional Kelly-Lochbaum waveguide (16 supraglottal + 12 subglottal + piriform branch)
        // Sections 0..2: narrow epilarynx funnel; Sections 3..8: pharynx; Sections 9..15: oral cavity
        let areas_a: [f64; 16] = [0.40, 0.48, 0.60, 4.2, 4.8, 5.1, 4.5, 3.6, 4.4, 5.6, 6.8, 7.4, 7.0, 5.8, 4.8, 4.0];
        let areas_i: [f64; 16] = [0.42, 0.52, 0.66, 5.2, 6.0, 5.8, 4.6, 2.8, 1.6, 1.3, 1.5, 2.2, 3.4, 4.4, 4.6, 4.2];
        let areas_u: [f64; 16] = [0.38, 0.45, 0.56, 3.6, 4.6, 5.6, 5.2, 3.4, 2.2, 3.2, 5.4, 6.8, 5.2, 2.8, 1.6, 1.2];
        let r_glot = 0.91 - 0.44 * open_phase * (1.0 - p.kargyraa);
        let trans_glot = 0.28 * open_phase * (1.0 - p.kargyraa);
        let wg_exc = source.clamp(-2.0, 2.0);
        let mut next_sup_f = [0.0; 16];
        let mut next_sup_b = [0.0; 16];
        next_sup_f[0] = (wg_exc * 0.38 + r_glot * self.sup_b[0] + trans_glot * self.sub_b[0]).clamp(-3.0, 3.0);
        for i in 0..15 {
            let a1 = if p.vowel < 0.5 {
                let m = p.vowel * 2.0;
                areas_a[i] * (1.0 - m) + areas_i[i] * m
            } else {
                let m = (p.vowel - 0.5) * 2.0;
                areas_i[i] * (1.0 - m) + areas_u[i] * m
            };
            let a2 = if p.vowel < 0.5 {
                let m = p.vowel * 2.0;
                areas_a[i + 1] * (1.0 - m) + areas_i[i + 1] * m
            } else {
                let m = (p.vowel - 0.5) * 2.0;
                areas_i[i + 1] * (1.0 - m) + areas_u[i + 1] * m
            };
            let k = (a2 - a1) / (a2 + a1);
            let f_in = self.sup_f[i] * 0.995;
            let b_in = self.sup_b[i + 1] * 0.995;
            let j = k * (f_in - b_in);
            next_sup_f[i + 1] = f_in + j;
            next_sup_b[i] = b_in + j;
        }
        // Piriform sinus side-branch at junction 3 (epilarynx-to-pharynx transition)
        let pir_in = next_sup_f[3];
        let pir_ret = self.pir_b[0];
        next_sup_f[3] -= 0.22 * (pir_in - pir_ret);
        next_sup_b[2] -= 0.22 * (pir_in - pir_ret);
        self.pir_b[0] = self.pir_b[1];
        self.pir_b[1] = self.pir_b[2];
        self.pir_b[2] = 0.88 * self.pir_f[2];
        self.pir_f[2] = self.pir_f[1];
        self.pir_f[1] = self.pir_f[0];
        self.pir_f[0] = 0.78 * pir_in + 0.22 * pir_ret;
        let lip_inc = self.sup_f[15];
        self.lip_lp += 0.38 * (lip_inc - self.lip_lp);
        next_sup_b[15] = -0.86 * self.lip_lp;
        let wg_standing = 0.45 * (next_sup_f[2] - next_sup_b[2]) + 0.40 * (next_sup_f[6] + next_sup_b[6]);
        self.sup_f = next_sup_f;
        self.sup_b = next_sup_b;

        // Subglottal trachea (12 segments)
        let mut next_sub_f = [0.0; 12];
        let mut next_sub_b = [0.0; 12];
        next_sub_f[0] = (-wg_exc * 0.34 + r_glot * self.sub_b[0] + trans_glot * self.sup_b[0]).clamp(-3.0, 3.0);
        for i in 0..11 {
            let f_in = self.sub_f[i] * 0.993;
            let b_in = self.sub_b[i + 1] * 0.993;
            let j = 0.08 * (f_in - b_in);
            next_sub_f[i + 1] = f_in + j;
            next_sub_b[i] = b_in + j;
        }
        next_sub_b[11] = -0.72 * self.sub_f[11];
        let sub_wave = next_sub_f[5] + next_sub_b[5];
        self.sub_f = next_sub_f;
        self.sub_b = next_sub_b;

        let vowels = [
            [700.0,1200.0,2500.0,3500.0,4500.0],
            [500.0,1900.0,2600.0,3500.0,4500.0],
            [300.0,2300.0,3000.0,3700.0,4700.0],
            [450.0,800.0,2600.0,3500.0,4500.0],
            [325.0,700.0,2500.0,3500.0,4500.0],
        ];
        let location = p.vowel * 4.0;
        let index = (location.floor() as usize).min(3);
        let mix = location-index as f64;
        // Klatt alternating signs (+, -, +, -, +) on bandpass modes plus
        // series inter-cavity coupling, waveguide reflection injection, and
        // epilarynx resonator (2840 Hz) keep overtones & reflections rich on low tones.
        // Subglottal tracheal pole enters the pharynx physically through the open glottis (`open_phase`)
        let trach = self.trachea.tick_band(
            source + 0.40 * sub_wave * (1.0 - p.kargyraa),
            545.0 * p.tract.sqrt(),
            95.0,
            self.fs,
        );
        let weights = [1.18, -0.86, 0.68, -0.44, 0.26];
        let base_bw = [86.0, 115.0, 150.0, 205.0, 275.0];
        let mut bws = [0.0; 5];
        let mut out = 0.0;
        let chink_open = (0.35 * p.breath + 0.70 * p.whisper).clamp(0.0, 1.0);
        let tract_drive = source
            + 0.22 * wg_standing * (1.0 - p.kargyraa)
            - (0.16 * open_phase * low_reg + 0.18 * chink_open) * trach * (1.0 - p.kargyraa);
        let mut prev_mode = 0.0;
        let mut f3_mode = 0.0;
        let spec_tau = std::f64::consts::TAU;
        let spectral_breath = 0.65 * (spec_tau * 1.45 * self.seconds).sin()
            + 0.35 * (spec_tau * 2.85 * self.seconds + 0.7).sin();
        for (i, weight) in weights.iter().enumerate() {
            let i_f = i as f64;
            let wobble = 1.0
                + 0.008 * flutter
                + 0.014 * (spec_tau * (1.35 + 0.45 * i_f) * self.seconds + 1.15 * i_f).sin();
            let frequency = (vowels[index][i]*(1.0-mix)+vowels[index+1][i]*mix)*p.tract*wobble;
            self.formants[i] = frequency.min(0.4*self.fs);
            let bw_breath = if i < 2 { 1.0 + 0.16 * spectral_breath } else { 1.0 - 0.18 * spectral_breath };
            bws[i] = (base_bw[i] * (1.0 - 0.6 * p.focus) * bw_breath).max(24.0);
            // Open-glottis and breath-chink subglottal coupling shifts F1 slightly and widens F1/F2
            let f_eff = if i == 0 {
                self.formants[0] * (1.0 + (0.04 * open_phase + 0.03 * chink_open) * (1.0 - p.kargyraa))
            } else {
                self.formants[i]
            };
            let bw_eff = if i == 0 {
                bws[0] * (1.0 + (0.28 * open_phase + 0.34 * chink_open) * (1.0 - p.kargyraa))
            } else if i == 1 {
                bws[1] * (1.0 + 0.18 * chink_open * (1.0 - p.kargyraa))
            } else {
                bws[i]
            };
            let stage_in = tract_drive + 0.30 * prev_mode;
            let y_i = self.modes[i].tick_band(stage_in, f_eff, bw_eff, self.fs);
            prev_mode = y_i;
            if i == 2 {
                f3_mode = y_i;
            }
            out += weight * y_i;
        }
        let low_skirt = self.low_f1.tick(tract_drive, self.formants[0], bws[0], self.fs);
        // Epilarynx funnel (2840 Hz) driven in series by F3 (`f3_mode`) and epilarynx standing wave
        let epi = self.epilarynx.tick_band(
            tract_drive + 0.52 * f3_mode,
            2840.0 * p.tract,
            105.0,
            self.fs,
        );
        // Thoracic / sternum & neck wall radiation with tissue low-pass and anatomical time-of-flight delay (~0.65 ms)
        let chest_raw = self.chest.tick_band(
            source + 0.38 * sub_wave * (1.0 - p.kargyraa),
            340.0 * p.tract.sqrt(),
            170.0,
            self.fs,
        );
        let lp_a = 1.0 - (-TAU * 420.0 / self.fs).exp();
        self.chest_lp += lp_a * (chest_raw - self.chest_lp);
        let bw_idx = self.body_w;
        self.body_delay[bw_idx] = 0.72 * chest_raw + 0.28 * self.chest_lp;
        let chest_delay_samps = ((0.00065 * self.fs) as usize).clamp(1, 60);
        let chest_delayed = self.body_delay[(bw_idx + 64 - chest_delay_samps) & 63];
        self.body_w = (bw_idx + 1) & 63;
        let chest_body = chest_delayed * (1.0 - p.kargyraa) + chest_raw * p.kargyraa;
        let low_tilt = 1.0 - 0.18 * spectral_breath;
        let epi_tilt = 1.0 + 0.25 * spectral_breath;
        out += low_skirt * (0.96 * low_tilt)
            + chest_body * (0.38 * low_tilt)
            + epi * ((0.38 + 0.22 * low_reg) * epi_tilt);
        self.tract_ret = (out * 0.85).clamp(-1.5, 1.5);
        let nasal = self.nasal.tick_band(source, 280.0*p.tract, 90.0, self.fs);
        out = out*(1.0-0.35*p.nasality) + nasal*p.nasality*0.55;
        // Narrow notch at 1120 Hz. Nasality 0 leaves `out` unchanged.
        let w = TAU * 1120.0 / self.fs;
        let r = 0.97;
        let c = w.cos();
        let x = out;
        let y = x - 2.0 * c * self.notch_x1 + self.notch_x2
            + 2.0 * r * c * self.notch_y1 - r * r * self.notch_y2;
        self.notch_x2 = self.notch_x1;
        self.notch_x1 = x;
        self.notch_y2 = self.notch_y1;
        self.notch_y1 = y;
        out += p.nasality * (y - x);
        let burst = (noise-self.noise_prev)*self.onset*p.consonant*0.025;
        self.noise_prev = noise;
        self.onset *= (-1.0/(0.035*self.fs)).exp();
        // Held constriction. The onset burst above dies in about 35 ms; this
        // highpassed noise stays while the knob is up. Consonant 0 adds nothing.
        let follow = 1.0 - (-TAU * 1800.0 / self.fs).exp();
        self.hiss += (noise - self.hiss) * follow;
        let place = (self.formants[1] / 2000.0).clamp(0.35, 1.4);
        let held = (noise - self.hiss) * 0.06 * p.consonant * place;
        // Partial N of the drone, locked to the pulse. A small lift, so the
        // comb around it stays audible.
        let partial = (TAU * self.karg_phase * self.karg_n).sin();
        let lifted = partial * p.kargyraa * (1.0 - p.whisper) * self.envelope * 0.048;
        // Conservative fixed gain, no per-buffer normalization or clipping.
        (out + burst + held + lifted)*0.7
    }
}

fn clean(x: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if x.is_finite() { x.clamp(lo, hi) } else { fallback }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_silence_gate_release_and_host_rates() {
        for fs in [44100.0, 48000.0, 96000.0] {
            let mut v = HumanVoice::new(fs);
            let p = VoiceParams::default();
            for _ in 0..1000 { assert_eq!(v.tick(&p), 0.0); }
            v.note_on(140.0, 0.8);
            let mut energy = 0.0;
            for _ in 0..fs as usize {
                let x = v.tick(&p);
                assert!(x.is_finite() && x.abs() < 1.0);
                energy += x*x;
            }
            assert!(energy / fs > 1e-7);
            v.note_off();
            for _ in 0..(fs * 2.0) as usize { v.tick(&p); }
            assert!(v.tick(&p).abs() < 1e-6);
        }
    }

    #[test]
    fn pitch_does_not_change_tract_resonances() {
        let p = VoiceParams::default();
        let mut v = HumanVoice::new(48000.0);
        v.note_on(110.0, 1.0);
        v.tick(&p);
        let a = v.formants();
        v.note_on(220.0, 1.0);
        v.tick(&p);
        let b = v.formants();
        for (x, y) in a.iter().zip(b.iter()) {
            let ratio = x / y;
            assert!((ratio - 1.0).abs() < 0.05, "tract followed the pitch: {x} vs {y}");
        }
    }

    #[test]
    fn controls_are_bounded_and_render_without_allocations() {
        for fs in [44100.0, 96000.0] {
            for amount in [0.0, 1.0] {
                let p = VoiceParams { vowel: amount, tract: 0.6+1.2*amount,
                    breath: amount, whisper: amount, register: amount, vibrato: amount,
                    tremor: amount, roughness: amount, nasality: amount, focus: amount,
                    consonant: amount, folds: amount, fry: amount, kargyraa: amount, ..VoiceParams::default() };
                let mut v = HumanVoice::new(fs);
                v.note_on(400.0, 1.0);
                assert_no_alloc::assert_no_alloc(|| {
                    for _ in 0..fs as usize {
                        let x = v.tick(&p);
                        assert!(x.is_finite() && x.abs() < 1.0);
                    }
                });
            }
        }
    }

    fn corr_at(audio: &[f64], lag: usize) -> f64 {
        let n = audio.len() / 2;
        let (mut dot, mut e0, mut e1) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let a = audio[i];
            let b = audio[i + lag];
            dot += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        dot / (e0 * e1).sqrt().max(1e-9)
    }

    fn best_corr(audio: &[f64], guess: usize) -> f64 {
        let lo = ((guess as f64) * 0.97).round() as usize;
        let hi = ((guess as f64) * 1.03).round() as usize;
        (lo..=hi).map(|lag| corr_at(audio, lag)).fold(0.0, f64::max)
    }

    #[test]
    fn voiced_output_repeats_at_the_commanded_pitch() {
        for hz in [100.0, 200.0] {
            let mut v = HumanVoice::new(48000.0);
            let p = VoiceParams { breath: 0.0, ..VoiceParams::default() };
            v.note_on(hz, 1.0);
            for _ in 0..48000 { v.tick(&p); }
            let audio: Vec<f64> = (0..4800).map(|_| v.tick(&p)).collect();
            let period = (48000.0 / hz).round() as usize;
            let corr = best_corr(&audio, period);
            let half = corr_at(&audio, period / 2);
            assert!(corr > 0.85, "pitch drifted at {hz}: {corr}");
            assert!(half < corr - 0.08, "octave error at {hz}: {half} vs {corr}");
        }
    }

    fn tone_energy(audio: &[f64], fs: f64, freq: f64) -> f64 {
        let coeff = 2.0 * (TAU * freq / fs).cos();
        let (mut s1, mut s2) = (0.0, 0.0);
        for &x in audio {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        s1 * s1 + s2 * s2 - coeff * s1 * s2
    }

    fn render_voice(hz: f64, folds: f64) -> Vec<f64> {
        let mut v = HumanVoice::new(48000.0);
        let p = VoiceParams { breath: 0.0, folds, ..VoiceParams::default() };
        v.note_on(hz, 1.0);
        for _ in 0..24000 { v.tick(&p); }
        (0..48000).map(|_| v.tick(&p)).collect()
    }

    #[test]
    fn false_folds_add_a_subharmonic_without_dropping_the_note() {
        let plain = render_voice(140.0, 0.0);
        let coupled = render_voice(140.0, 1.0);
        let dropped = render_voice(70.0, 0.0);
        let sub = |x: &[f64]| tone_energy(x, 48000.0, 70.0);
        let fund = |x: &[f64]| tone_energy(x, 48000.0, 140.0);
        assert!(sub(&coupled) > 4.0 * sub(&plain).max(1.0), "складки не дали субгармонику");
        // Заданный тон остаётся главным. У ноты октавой ниже 140 Гц — вторая
        // гармоника того же порядка, что и 70 Гц, а не оставшийся основной тон.
        assert!(fund(&coupled) > 4.0 * sub(&coupled), "пропал заданный тон");
        assert!(fund(&dropped) < 2.0 * sub(&dropped), "октава вниз неотличима от складок");
        assert!(coupled.iter().all(|x| x.is_finite() && x.abs() < 1.0));
    }

    #[test]
    fn fry_wanders_and_keeps_a_short_pulse() {
        let settle = |fry: f64| {
            let mut v = HumanVoice::new(48000.0);
            let p = VoiceParams { breath: 0.0, fry, ..VoiceParams::default() };
            v.note_on(140.0, 1.0);
            for _ in 0..24000 { v.tick(&p); }
            (0..4800).map(|_| v.tick(&p)).collect::<Vec<_>>()
        };
        let modal = settle(0.0);
        let fry = settle(1.0);
        let rough = |audio: &[f64]| {
            let energy: f64 = audio[..2400].iter().map(|x| x*x).sum();
            let period = (48000.0_f64 / 140.0).round() as usize;
            let error: f64 = (0..2400).map(|i| (audio[i]-audio[i+period]).powi(2)).sum();
            let edge: f64 = audio.windows(2).map(|w| (w[1]-w[0]).powi(2)).sum();
            (error / energy, edge)
        };
        let (modal_err, modal_edge) = rough(&modal);
        let (fry_err, fry_edge) = rough(&fry);
        let modal_corr = best_corr(&modal, (48000.0_f64 / 140.0).round() as usize);
        assert!(modal_corr > 0.8, "модальный голос развалился: {modal_corr}");
        assert!(fry_err > modal_err * 2.2, "фрай не хаотичнее моды: {fry_err} vs {modal_err}");
        assert!(fry_edge > modal_edge, "импульс фрая не стал короче");
        let e140 = tone_energy(&fry, 48000.0, 140.0);
        let e70 = tone_energy(&fry, 48000.0, 70.0);
        assert!(e140 > e70, "фрай подменил высоту: {e140}/{e70}");
        assert!(fry.iter().all(|x| x.is_finite() && x.abs() < 1.0));
    }

    #[test]
    fn head_register_softens_the_closure() {
        let render = |register: f64| {
            let mut v = HumanVoice::new(48000.0);
            let p = VoiceParams { breath: 0.0, register, ..VoiceParams::default() };
            v.note_on(140.0, 1.0);
            for _ in 0..24000 { v.tick(&p); }
            (0..4800).map(|_| v.tick(&p)).collect::<Vec<_>>()
        };
        let edge = |audio: &[f64]| audio.windows(2).map(|w| (w[1]-w[0]).powi(2)).sum::<f64>();
        let modal = render(0.0);
        let head = render(1.0);
        assert!(edge(&head) < edge(&modal), "головной регистр не мягче");
        let period = (48000.0_f64 / 140.0).round() as usize;
        assert!(best_corr(&head, period) > 0.75, "регистр сбил высоту");
    }

    #[test]
    fn nasality_dips_near_1120_and_keeps_the_low_pole() {
        let render = |nasality: f64| {
            let mut v = HumanVoice::new(48000.0);
            let p = VoiceParams { breath: 0.0, nasality, ..VoiceParams::default() };
            v.note_on(140.0, 1.0);
            for _ in 0..24000 { v.tick(&p); }
            (0..48000).map(|_| v.tick(&p)).collect::<Vec<_>>()
        };
        let oral = render(0.0);
        let nasal = render(1.0);
        let band = |x: &[f64], hz| tone_energy(x, 48000.0, hz);
        let shape = |x: &[f64]| band(x, 1120.0) / band(x, 980.0).max(1.0);
        assert!(shape(&nasal) < 0.85 * shape(&oral), "нет провала у 1120 Гц");
        assert!(band(&nasal, 280.0) > band(&oral, 280.0), "пропал низкий носовой полюс");
        assert!(nasal.iter().all(|x| x.is_finite() && x.abs() < 1.0));
    }

    #[test]
    fn consonant_hiss_stays_after_the_onset() {
        let render = |consonant: f64| {
            let mut v = HumanVoice::new(48000.0);
            let p = VoiceParams { breath: 0.0, consonant, ..VoiceParams::default() };
            v.note_on(140.0, 1.0);
            for _ in 0..24000 { v.tick(&p); }
            (0..24000).map(|_| v.tick(&p)).collect::<Vec<_>>()
        };
        let quiet = render(0.0);
        let hiss = render(1.0);
        let hf = |a: &[f64]| a.windows(2).map(|w| (w[1]-w[0]).powi(2)).sum::<f64>();
        assert!(hf(&hiss) > 1.5 * hf(&quiet), "шум не держится: {} / {}", hf(&hiss), hf(&quiet));
        let energy: f64 = hiss[..12000].iter().map(|x| x*x).sum();
        let period = (48000.0_f64 / 140.0).round() as usize;
        let error: f64 = (0..12000).map(|i| (hiss[i]-hiss[i+period]).powi(2)).sum();
        // High harmonics make the slow flutter show up as period error. The
        // pitch is still there while this stays well below 1.
        assert!(error < energy * 0.22, "согласный съел высоту: {error}/{energy}");
        assert!(hiss.iter().all(|x| x.is_finite() && x.abs() < 1.0));
    }

    #[test]
    fn modal_vowel_is_not_just_the_fundamental() {
        let mut v = HumanVoice::new(48000.0);
        let p = VoiceParams { breath: 0.0, ..VoiceParams::default() };
        v.note_on(140.0, 1.0);
        for _ in 0..24000 { v.tick(&p); }
        let audio: Vec<f64> = (0..48000).map(|_| v.tick(&p)).collect();
        let e = |hz| tone_energy(&audio, 48000.0, hz);
        let low = e(140.0);
        let f1 = e(700.0);
        let f2 = e(1120.0).max(e(1260.0));
        // Goertzel energy. 6 dB is about 4x, 18 dB about 63x.
        assert!(f1 > low / 4.0, "основной тон глушит первую форманту: {f1} против {low}");
        assert!(f2 > low / 63.0, "вторая форманта провалилась: {f2} против {low}");
        let mut lowpass = 0.0;
        let follow = 1.0 - (-TAU * 1500.0 / 48000.0).exp();
        let (mut high, mut total) = (0.0, 0.0);
        for &x in &audio {
            lowpass += follow * (x - lowpass);
            let above = x - lowpass;
            high += above * above;
            total += x * x;
        }
        assert!(high > total * 0.03, "выше 1.5 кГц пусто: {high} против {total}");
        assert!(audio.iter().all(|x| x.is_finite() && x.abs() < 1.0));
    }

    #[test]
    fn kargyraa_drones_near_70_and_lifts_the_played_note() {
        let render_at = |hz: f64, kargyraa: f64| {
            let mut v = HumanVoice::new(48000.0);
            let p = VoiceParams { breath: 0.0, fry: 0.0, kargyraa, folds: 0.0, ..VoiceParams::default() };
            v.note_on(hz, 1.0);
            for _ in 0..24000 { v.tick(&p); }
            (0..48000).map(|_| v.tick(&p)).collect::<Vec<_>>()
        };
        // 200/70 rounds to 3, so the pulse is 200/3 Hz and the played note is its 3rd partial.
        let note = 200.0;
        let drone = note / 3.0;
        let plain = render_at(note, 0.0);
        let karg = render_at(note, 1.0);
        let e = |x: &[f64], hz| tone_energy(x, 48000.0, hz);
        let kd = e(&karg, drone);
        let kn = e(&karg, note);
        let lo = e(&karg, drone * 2.0);
        let hi = e(&karg, drone * 4.0);
        let pd = e(&plain, drone);
        assert!(kd > 4.0 * pd.max(1.0), "нет дрона около 67 Гц: {kd} против {pd}");
        assert!(kn > kd, "сыгранная нота тише дрона: {kn} против {kd}");
        assert!(kn > 2.0 * lo, "нота не выделяется над нижней соседкой: {kn} против {lo}");
        assert!(kn > 2.0 * hi, "нота не выделяется над верхней соседкой: {kn} против {hi}");
        assert!(e(&plain, note) > 4.0 * pd, "дрон звучит и без ручки");
        // 600/70 rounds to 9: the same rule in the register of the Tuvan recording.
        let sung = 600.0;
        let low = sung / 9.0;
        let k6 = render_at(sung, 1.0);
        let p6 = render_at(sung, 0.0);
        let n6 = e(&k6, sung);
        assert!(e(&k6, low) > 4.0 * e(&p6, low).max(1.0), "нет дрона на 600 Гц");
        assert!(n6 > e(&k6, low), "600 Гц тише своего дрона");
        assert!(n6 > 2.0 * e(&k6, low * 8.0), "600 Гц не выше нижней соседки");
        assert!(n6 > 2.0 * e(&k6, low * 10.0), "600 Гц не выше верхней соседки");
        assert!(karg.iter().chain(k6.iter()).all(|x| x.is_finite() && x.abs() < 1.0));
    }

    #[test]
    fn tract_fills_interformant_valley_and_chest_body() {
        let mut v = HumanVoice::new(48000.0);
        let p = VoiceParams { breath: 0.0, ..VoiceParams::default() };
        v.note_on(140.0, 1.0);
        for _ in 0..24000 { v.tick(&p); }
        let audio: Vec<f64> = (0..48000).map(|_| v.tick(&p)).collect();
        let e = |hz| tone_energy(&audio, 48000.0, hz);
        let f1 = e(700.0);
        let f2 = e(1120.0).max(e(1260.0));
        let valley_f1_f2 = e(840.0).max(e(980.0));
        let chest_harmonics = e(280.0) + e(420.0) + e(560.0);
        // Alternating-sign bandpass modes keep the F1..F2 valley from collapsing
        // into an anti-phase notch, and chest/low-F1 support fills 280..560 Hz.
        assert!(valley_f1_f2 > f2 * 0.25, "провал фазы между F1 и F2: {valley_f1_f2} против {f2}");
        assert!(chest_harmonics > f1 * 0.65, "пропала грудная опора 280..560 Гц: {chest_harmonics} против {f1}");
    }

    #[test]
    fn low_bass_register_has_waveguide_reflections_and_epilarynx_ring() {
        let mut v = HumanVoice::new(48000.0);
        let p = VoiceParams { breath: 0.0, folds: 0.35, ..VoiceParams::default() };
        v.note_on(82.41, 1.0);
        for _ in 0..24000 { v.tick(&p); }
        let audio: Vec<f64> = (0..48000).map(|_| v.tick(&p)).collect();
        assert!(audio.iter().all(|x| x.is_finite() && x.abs() < 1.0));
        let mut lp = 0.0;
        let alpha = 1.0 - (-TAU * 1200.0 / 48000.0).exp();
        let (mut hi_e, mut tot_e) = (0.0, 0.0);
        for &x in &audio {
            lp += alpha * (x - lp);
            let hi = x - lp;
            hi_e += hi * hi;
            tot_e += x * x;
        }
        assert!(hi_e > tot_e * 0.015, "на 82.4 Гц пропали верхние обертоны: {hi_e}/{tot_e}");
    }

    #[test]
    fn breath_is_shaped_and_pulsed_by_glottal_flow_and_tract() {
        let mut v_dry = HumanVoice::new(48000.0);
        let mut v_breath = HumanVoice::new(48000.0);
        let p_dry = VoiceParams { breath: 0.0, ..VoiceParams::default() };
        let p_breath = VoiceParams { breath: 0.85, ..VoiceParams::default() };
        v_dry.note_on(82.41, 1.0);
        v_breath.note_on(82.41, 1.0);
        for _ in 0..24000 {
            v_dry.tick(&p_dry);
            v_breath.tick(&p_breath);
        }
        let dry: Vec<f64> = (0..24000).map(|_| v_dry.tick(&p_dry)).collect();
        let breathy: Vec<f64> = (0..24000).map(|_| v_breath.tick(&p_breath)).collect();
        assert!(breathy.iter().all(|x| x.is_finite() && x.abs() < 1.0));
        let period = (48000.0_f64 / 82.41).round() as usize;
        let cycle_diff = |a: &[f64]| -> f64 {
            let e: f64 = a[..12000].iter().map(|x| x * x).sum::<f64>().max(1e-9);
            let d: f64 = (0..12000).map(|i| (a[i] - a[i + period]).powi(2)).sum();
            d / e
        };
        assert!(
            cycle_diff(&breathy) > cycle_diff(&dry) * 1.35,
            "дыхание не добавило живой турбулентности в период"
        );
    }
}
