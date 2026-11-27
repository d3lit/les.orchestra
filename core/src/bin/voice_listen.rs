//! Short 16-bit clips of the experimental voice, one knob at a time,
//! plus side-by-side volumetric acoustic experiments with spectral metrics.
#![allow(dead_code)]
use std::{f64::consts::{PI, TAU}, fs::File, io::{self, Write}, path::Path};
use orch_core::human_voice::{HumanVoice, VoiceParams};

fn render(seconds: f64, hz: f64, params: VoiceParams) -> Vec<f64> {
    let mut voice = HumanVoice::new(48000.0);
    voice.note_on(hz, 0.9);
    let n = (seconds * 48000.0) as usize;
    (0..n).map(|_| voice.tick(&params)).collect()
}

#[allow(dead_code)]
fn write_pcm(path: &Path, samples: &[f64], gain: f64) -> io::Result<()> {
    let mut f = File::create(path)?;
    let data = (samples.len() * 2) as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&48000u32.to_le_bytes())?;
    f.write_all(&96000u32.to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data.to_le_bytes())?;
    let mut peak = 0.0_f64;
    for &x in samples {
        let y = (x * gain).clamp(-1.0, 1.0);
        peak = peak.max(y.abs());
        let s = (y * 32767.0).round() as i16;
        f.write_all(&s.to_le_bytes())?;
    }
    println!("{path}: {secs:.2}s peak {peak:.3}", path = path.display(), secs = samples.len() as f64 / 48000.0);
    Ok(())
}

fn write_stereo_pcm(path: &Path, frames: &[(f64, f64)], gain: f64) -> io::Result<()> {
    let mut f = File::create(path)?;
    let data = (frames.len() * 4) as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&48000u32.to_le_bytes())?;
    f.write_all(&192000u32.to_le_bytes())?;
    f.write_all(&4u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data.to_le_bytes())?;
    let mut peak = 0.0_f64;
    for &(l, r) in frames {
        let yl = (l * gain).clamp(-1.0, 1.0);
        let yr = (r * gain).clamp(-1.0, 1.0);
        peak = peak.max(yl.abs()).max(yr.abs());
        f.write_all(&((yl * 32767.0).round() as i16).to_le_bytes())?;
        f.write_all(&((yr * 32767.0).round() as i16).to_le_bytes())?;
    }
    println!("{path}: {secs:.2}s stereo peak {peak:.3}", path = path.display(), secs = frames.len() as f64 / 48000.0);
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Mode2 { y1: f64, y2: f64 }

impl Mode2 {
    fn tick_old(&mut self, x: f64, f: f64, bw: f64, fs: f64) -> f64 {
        let w = TAU * f.clamp(30.0, fs * 0.40) / fs;
        let r = (-PI * bw / fs).exp();
        let y = (1.0 - r) * w.sin() * x + 2.0 * r * w.cos() * self.y1 - r * r * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// Physical unity-DC Helmholtz / low-pass cavity resonator: |H(0)| = 1.0, resonant peak at `f`,
    /// preserving 100% of sub-bass (25..180 Hz) weight without differentiating or phase-inverting the low end.
    fn tick_helmholtz(&mut self, x: f64, f: f64, bw: f64, fs: f64) -> f64 {
        let w = TAU * f.clamp(24.0, fs * 0.40) / fs;
        let r = (-PI * bw / fs).exp();
        let dc_norm = 1.0 - 2.0 * r * w.cos() + r * r;
        let y = dc_norm * x + 2.0 * r * w.cos() * self.y1 - r * r * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// Input-normalized bandpass resonator: scaling `x` by `0.30 * (1 - r^2)` at entry prevents
    /// parametric AM state surges when `bw` widens during the open glottal phase.
    fn tick_band(&mut self, x: f64, f: f64, bw: f64, fs: f64) -> f64 {
        let w = TAU * f.clamp(30.0, fs * 0.40) / fs;
        let r = (-PI * bw / fs).exp();
        let x_in = 0.30 * (1.0 - r * r) * x;
        let w0 = x_in + 2.0 * r * w.cos() * self.y1 - r * r * self.y2;
        let bp = w0 - self.y2;
        self.y2 = self.y1;
        self.y1 = w0;
        bp
    }

    // Peaking Lorentzian cascade stage: |1 + g * B(w)| >= 1 everywhere, zero notches.
    fn tick_lorentz(&mut self, x: f64, f: f64, bw: f64, gain: f64, fs: f64) -> f64 {
        let w = TAU * f.clamp(30.0, fs * 0.40) / fs;
        let r = (-PI * bw / fs).exp();
        let x_in = 0.5 * (1.0 - r * r) * x;
        let w0 = x_in + 2.0 * r * w.cos() * self.y1 - r * r * self.y2;
        let bp = w0 - self.y2;
        self.y2 = self.y1;
        self.y1 = w0;
        x + gain * bp
    }

    // Physical side-branch anti-resonance notch (Piriform Sinus 4.25 kHz / Nasal zero 1.16 kHz)
    // implemented in Transposed Direct Form II (TDF-II) for artifact-free time-varying tract modulation.
    fn tick_sidebranch_notch(&mut self, x: f64, f_zero: f64, bw_zero: f64, fs: f64) -> f64 {
        let w = TAU * f_zero.clamp(80.0, fs * 0.44) / fs;
        let rz = (-PI * bw_zero / fs).exp();
        let rp = (-PI * (bw_zero * 3.8) / fs).exp();
        let c = w.cos();
        let dc_gain = (1.0 - 2.0 * rp * c + rp * rp) / (1.0 - 2.0 * rz * c + rz * rz).max(1e-5);
        let x_in = x * dc_gain;
        let y = x_in + self.y1;
        self.y1 = -2.0 * c * (rz * x_in - rp * y) + self.y2;
        self.y2 = (rz * rz) * x_in - (rp * rp) * y;
        y
    }
}

struct GlottalSource {
    fs: f64,
    phase: f64,
    seconds: f64,
    seed: u32,
}

impl GlottalSource {
    fn new(fs: f64, seed: u32) -> Self {
        Self { fs, phase: 0.0, seconds: 0.0, seed }
    }

    /// Identical LF tenseness=0.78 pulse and Klatt flutter as `HumanVoice`,
    /// plus the open-phase volume flow dome for subglottal/chest coupling.
    fn step(&mut self, base_f0: f64) -> (f64, f64) {
        self.seconds += 1.0 / self.fs;
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        let noise = self.seed as f64 / u32::MAX as f64 * 2.0 - 1.0;
        let flutter = ((TAU * 12.7 * self.seconds).sin()
            + (TAU * 7.1 * self.seconds).sin()
            + (TAU * 4.7 * self.seconds).sin()) / 3.0;
        let f0 = base_f0 * (1.0 + 0.015 * flutter);
        self.phase = (self.phase + f0 / self.fs).fract();
        let te = 0.56;
        let tp = 0.42;
        let ta = 0.010;
        let lf = if self.phase > te {
            let eps = 1.0 / ta;
            let shift = (-eps * (1.0 - te)).exp();
            (-(-eps * (self.phase - te)).exp() + shift) / (1.0 - shift)
        } else {
            let omega = PI / tp;
            0.42 * (1.35 * self.phase).exp() * (omega * self.phase).sin()
        };
        let dome = if self.phase < te {
            (PI * self.phase / te).sin().powi(2)
        } else {
            0.0
        };
        let env = (self.seconds / 0.03).min(1.0);
        ((lf + 0.007 * noise) * (1.0 + 0.04 * flutter) * env, dome * env)
    }
}

/// Schroeder all-pass diffuser stage: perfectly flat frequency response (|H| = 1 for all frequencies),
/// zero resonant comb peaks, pure phase dispersion and spatial depth.
#[allow(dead_code)]
struct AllPass {
    buf: Vec<f64>,
    w: usize,
    g: f64,
}

#[allow(dead_code)]
impl AllPass {
    fn new(len: usize, g: f64) -> Self {
        Self {
            buf: vec![0.0; len],
            w: 0,
            g,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let n = self.buf.len();
        let delayed = self.buf[self.w];
        let y = -self.g * x + delayed;
        self.buf[self.w] = x + self.g * y;
        self.w = (self.w + 1) % n;
        y
    }
}

/// Natural wooden acoustic studio room space without metallic comb resonances or plastic coloration.
/// Uses long mutually prime delay lines (> 24 ms) with frequency-dependent air absorption (~3 kHz).
struct StereoBody {
    buf_l: Vec<f64>,
    buf_r: Vec<f64>,
    w: usize,
    lp_l: f64,
    lp_r: f64,
    lp_low_side: f64,
    lp_hi_l: f64,
    lp_hi_r: f64,
}

impl StereoBody {
    fn new() -> Self {
        Self {
            buf_l: vec![0.0; 8192],
            buf_r: vec![0.0; 8192],
            w: 0,
            lp_l: 0.0,
            lp_r: 0.0,
            lp_low_side: 0.0,
            lp_hi_l: 0.0,
            lp_hi_r: 0.0,
        }
    }

    fn process(&mut self, dry_l: f64, dry_r: f64) -> (f64, f64) {
        self.process_space(dry_l, dry_r, 0.22)
    }

    fn process_space(&mut self, dry_l: f64, dry_r: f64, space_amt: f64) -> (f64, f64) {
        if space_amt <= 0.0001 {
            return (dry_l, dry_r);
        }
        let n = self.buf_l.len();
        let tap = |buf: &[f64], w: usize, delay: usize| buf[(w + n - delay) % n];

        let near_l = tap(&self.buf_l, self.w, 19);
        let near_r = tap(&self.buf_r, self.w, 55);

        // Sparse natural room reflections with prime delays > 24 ms (floor, walls, ceiling)
        let ref_l = 0.34 * tap(&self.buf_l, self.w, 1187)
            + 0.26 * tap(&self.buf_r, self.w, 1669)
            + 0.20 * tap(&self.buf_l, self.w, 2339)
            + 0.14 * tap(&self.buf_r, self.w, 3181);

        let ref_r = 0.34 * tap(&self.buf_r, self.w, 1277)
            + 0.26 * tap(&self.buf_l, self.w, 1787)
            + 0.20 * tap(&self.buf_r, self.w, 2473)
            + 0.14 * tap(&self.buf_l, self.w, 3299);

        // Frequency-dependent air absorption (~3.5 kHz lowpass) + high-band air shimmer (2.5..8.5 kHz)
        self.lp_l += 0.36 * (ref_l - self.lp_l);
        self.lp_r += 0.36 * (ref_r - self.lp_r);
        self.lp_hi_l += 0.58 * ((ref_l - self.lp_l) - self.lp_hi_l);
        self.lp_hi_r += 0.58 * ((ref_r - self.lp_r) - self.lp_hi_r);

        // Low-band (60..250 Hz) binaural baffle/thorax decorrelation
        let low_diff = (ref_l - ref_r) + 0.65 * (near_l - near_r);
        self.lp_low_side += 0.032 * (low_diff - self.lp_low_side);

        // Soft room recirculating feedback (decay time ~0.55 s)
        self.buf_l[self.w] = dry_l + 0.18 * self.lp_r;
        self.buf_r[self.w] = dry_r + 0.18 * self.lp_l;
        self.w = (self.w + 1) % n;

        let wet = space_amt.clamp(0.05, 0.45);
        let side_gain = (0.42 + 1.25 * wet).clamp(0.45, 0.85);
        let mid_diff = 0.5 * (self.lp_l - self.lp_r);
        let hi_diff = 0.5 * (self.lp_hi_l - self.lp_hi_r);
        let common_room = 0.5 * wet * (self.lp_l + self.lp_r);
        let side = side_gain * (0.78 * self.lp_low_side + 0.92 * mid_diff + 1.15 * hi_diff);

        let out_l = dry_l + common_room + side;
        let out_r = dry_r + common_room - side;
        (out_l, out_r)
    }
}

/// Short-time windowed Goertzel power (40 ms frames, ±2% sweep) around `hz`
/// so natural pitch flutter/vibrato on high harmonics (n=30..45) is measured accurately.
fn band_db(samples: &[f64], fs: f64, hz: f64) -> f64 {
    let slice = &samples[24000.min(samples.len())..samples.len().min(72000)];
    let win = 1920; // 40 ms window -> 25 Hz bin width
    let mut total_power = 0.0;
    let mut count = 0usize;
    for chunk in slice.chunks_exact(win) {
        let mut best_chunk = 1e-18_f64;
        for k in -3..=3 {
            let f = hz * (1.0 + 0.008 * k as f64);
            let coeff = 2.0 * (TAU * f / fs).cos();
            let (mut s1, mut s2) = (0.0, 0.0);
            for &x in chunk {
                let s0 = x + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (win as f64).powi(2);
            best_chunk = best_chunk.max(power);
        }
        total_power += best_chunk;
        count += 1;
    }
    10.0 * (total_power / count.max(1) as f64).max(1e-18).log10()
}

/// Normalize each stereo experiment to the same target RMS (0.14 = -17 dBFS)
/// so A/B listening compares timbre and spatial volume rather than loudness.
fn normalize_rms(mut frames: Vec<(f64, f64)>, target_rms: f64) -> Vec<(f64, f64)> {
    let start = 12000.min(frames.len());
    let end = frames.len().saturating_sub(12000).max(start + 1);
    let sum_sq: f64 = frames[start..end]
        .iter()
        .map(|&(l, r)| 0.5 * (l * l + r * r))
        .sum();
    let rms = (sum_sq / (end - start) as f64).sqrt().max(1e-9);
    let peak = frames
        .iter()
        .fold(0.0_f64, |p, &(l, r)| p.max(l.abs()).max(r.abs()))
        .max(1e-9);
    let scale = (target_rms / rms).min(0.85 / peak);
    for (l, r) in &mut frames {
        *l *= scale;
        *r *= scale;
    }
    frames
}

struct Experiment {
    name: &'static str,
    desc: &'static str,
    frames: Vec<(f64, f64)>,
}

fn run_experiments(exp_dir: &Path) -> io::Result<()> {
    std::fs::create_dir_all(exp_dir)?;
    let fs = 48000.0;
    let n = (2.5 * fs) as usize;
    let f_a = [700.0, 1200.0, 2500.0, 3500.0, 4500.0];

    // 1. Old baseline: same-sign parallel (+,+,+,+,+), wide bandwidths, no chest
    let mut exp1 = Vec::with_capacity(n);
    {
        let mut src = GlottalSource::new(fs, 0x12345678);
        let mut m = [Mode2::default(); 5];
        let w = [1.0, 0.65, 0.35, 0.18, 0.10];
        let bw = [130.0, 190.0, 260.0, 340.0, 420.0];
        for _ in 0..n {
            let (lf, _) = src.step(140.0);
            let mut y = 0.0;
            for i in 0..5 {
                y += w[i] * m[i].tick_old(lf, f_a[i], bw[i], fs);
            }
            exp1.push((y, y));
        }
    }

    // 2. Current HumanVoice (Klatt alternating bandpass + low F1 skirt + chest 210 Hz)
    let exp2_mono = render(2.5, 140.0, VoiceParams { breath: 0.0, ..VoiceParams::default() });
    let exp2: Vec<(f64, f64)> = exp2_mono.iter().map(|&x| (x, x)).collect();

    // 3. Lorentzian Cascade Tube + Subglottal/Chest dome (true multiplicative vocal tract)
    let mut exp3 = Vec::with_capacity(n);
    {
        let mut src = GlottalSource::new(fs, 0x12345678);
        let mut m = [Mode2::default(); 5];
        let mut chest = Mode2::default();
        let mut low = Mode2::default();
        let bw = [80.0, 110.0, 145.0, 200.0, 260.0];
        let gains = [3.2, 2.6, 2.0, 1.4, 0.9];
        for _ in 0..n {
            let (lf, dome) = src.step(140.0);
            let base = low.tick_old(lf, f_a[0], bw[0], fs) * 0.85
                - chest.tick_band(lf + 0.45 * dome, 195.0, 120.0, fs) * 0.55;
            let mut y = base;
            for i in 0..5 {
                y = m[i].tick_lorentz(y, f_a[i], bw[i], gains[i], fs);
            }
            exp3.push((y, y));
        }
    }

    // 4. Singer's Ring + Open-phase Subglottal Warmth (epilarynx 2880 Hz cluster + deep chest)
    let mut exp4 = Vec::with_capacity(n);
    {
        let mut src = GlottalSource::new(fs, 0x12345678);
        let mut m = [Mode2::default(); 5];
        let mut chest = Mode2::default();
        let mut epilarynx = Mode2::default();
        let mut low = Mode2::default();
        let bw = [75.0, 100.0, 130.0, 160.0, 220.0];
        let w = [1.25, -0.90, 0.70, -0.50, 0.30];
        for _ in 0..n {
            let (lf, dome) = src.step(140.0);
            let exc = lf + 0.35 * dome;
            let mut y = low.tick_old(exc, f_a[0], bw[0], fs) * 0.95
                - chest.tick_band(exc, 190.0, 110.0, fs) * 0.55;
            for i in 0..5 {
                y += w[i] * m[i].tick_band(lf, f_a[i], bw[i], fs);
            }
            y += 0.42 * epilarynx.tick_band(lf, 2880.0, 120.0, fs);
            exp4.push((y, y));
        }
    }

    // 5. Stereo Early Reflections / Acoustic Chamber around Current HumanVoice + Singer's Ring
    let mut exp5 = Vec::with_capacity(n);
    {
        let mut body = StereoBody::new();
        for &(l, r) in &exp4 {
            exp5.push(body.process(l, r));
        }
    }

    // 6. Stereo Micro-Doubling (2 coupled glottal/tract paths with ±1.2% tract & phase offset + stereo body)
    let mut exp6 = Vec::with_capacity(n);
    {
        let mut v_l = HumanVoice::new(fs);
        let mut v_r = HumanVoice::new(fs);
        v_l.note_on(140.0, 0.9);
        v_r.note_on(140.35, 0.9);
        let p_l = VoiceParams { tract: 0.99, focus: 0.25, ..VoiceParams::default() };
        let p_r = VoiceParams { tract: 1.012, focus: 0.25, roughness: 0.03, ..VoiceParams::default() };
        for _ in 0..140 {
            v_r.tick(&p_r);
        }
        let mut body = StereoBody::new();
        for _ in 0..n {
            let l = v_l.tick(&p_l);
            let r = v_r.tick(&p_r);
            let mix_l = 0.82 * l + 0.28 * r;
            let mix_r = 0.82 * r + 0.28 * l;
            exp6.push(body.process(mix_l, mix_r));
        }
    }

    // 7. Full Volumetric Vocal Phrase (4.5s: vowel morph A -> O -> U -> E -> I -> A + pitch movement + stereo body)
    let n_phrase = (4.5 * fs) as usize;
    let mut exp7 = Vec::with_capacity(n_phrase);
    {
        let mut v_l = HumanVoice::new(fs);
        let mut v_r = HumanVoice::new(fs);
        v_l.note_on(130.81, 0.92); // C3
        v_r.note_on(131.10, 0.92);
        for _ in 0..120 {
            v_r.tick(&VoiceParams::default());
        }
        let mut body = StereoBody::new();
        let notes = [130.81, 146.83, 164.81, 196.00, 146.83]; // C3 -> D3 -> E3 -> G3 -> D3
        for i in 0..n_phrase {
            let t = i as f64 / n_phrase as f64;
            let step_idx = ((t * notes.len() as f64).floor() as usize).min(notes.len() - 1);
            let target_hz = notes[step_idx];
            v_l.set_pitch(target_hz);
            v_r.set_pitch(target_hz * 1.002);
            if i == (4.15 * fs) as usize {
                v_l.note_off();
                v_r.note_off();
            }
            let vowel = 0.5 * (1.0 - (TAU * 0.85 * t).cos());
            let p_l = VoiceParams {
                vowel,
                tract: 0.98,
                vibrato: 0.28,
                focus: 0.30,
                folds: 0.18,
                ..VoiceParams::default()
            };
            let p_r = VoiceParams {
                vowel: (vowel + 0.02).clamp(0.0, 1.0),
                tract: 1.01,
                vibrato: 0.31,
                focus: 0.30,
                folds: 0.18,
                roughness: 0.03,
                ..VoiceParams::default()
            };
            let l = v_l.tick(&p_l);
            let r = v_r.tick(&p_r);
            exp7.push(body.process(0.82 * l + 0.28 * r, 0.82 * r + 0.28 * l));
        }
    }

    let experiments = vec![
        Experiment {
            name: "01-old-flat-mono.wav",
            desc: "Старый параллельный банк (+,+,+,+,+), широкие полосы 130..420 Гц",
            frames: normalize_rms(exp1, 0.16),
        },
        Experiment {
            name: "02-klatt-chest-mono.wav",
            desc: "Текущее ядро: полосовой Клатт (+,-,+,-,+) + НЧ-юбка F1 + грудной 210 Гц",
            frames: normalize_rms(exp2, 0.16),
        },
        Experiment {
            name: "03-cascade-tube-mono.wav",
            desc: "Каскадная труба Лоренца (умножение добротностей F1*F2) + купол потока",
            frames: normalize_rms(exp3, 0.16),
        },
        Experiment {
            name: "04-singers-ring-mono.wav",
            desc: "Певческая форманта (эпиларинкс 2880 Гц) + глубокий грудной 190 Гц",
            frames: normalize_rms(exp4, 0.16),
        },
        Experiment {
            name: "05-stereo-chamber.wav",
            desc: "Эксперимент 04 + стерео ранние отражения корпуса/комнаты (1.9..18 мс)",
            frames: normalize_rms(exp5, 0.16),
        },
        Experiment {
            name: "06-stereo-micro-double.wav",
            desc: "Двойной декоррелированный тракт (±1.2% тракт, 2.9 мс сдвиг) + стерео-тело",
            frames: normalize_rms(exp6, 0.16),
        },
        Experiment {
            name: "07-full-volumetric-phrase.wav",
            desc: "Вокальная фраза (C3-D3-E3-G3-D3, морфинг гласных + стерео-объём)",
            frames: normalize_rms(exp7, 0.16),
        },
    ];

    let mut seq = Vec::new();
    let gap = vec![(0.0, 0.0); 9600];
    for exp in &experiments[..6] {
        seq.extend_from_slice(&exp.frames[..(1.8 * fs) as usize]);
        seq.extend_from_slice(&gap);
    }

    let mut report = String::from(
        "Эксперименты объёма голоса (RMS выровнен на -16 dBFS, 140 Гц, гласная A)\r\n\
         ================================================================================\r\n\
         Файл                        | H1 140 | Грудь 280-420 | F1 700 | Долина 980 | F2 1260 | Певч. 2800 | Стерео-ширина\r\n\
         ----------------------------|--------|---------------|--------|------------|---------|------------|--------------\r\n",
    );

    for exp in &experiments {
        write_stereo_pcm(&exp_dir.join(exp.name), &exp.frames, 1.0)?;
        let mono: Vec<f64> = exp.frames.iter().map(|&(l, r)| 0.5 * (l + r)).collect();
        let h1 = band_db(&mono, fs, 140.0);
        let chest = band_db(&mono, fs, 280.0).max(band_db(&mono, fs, 420.0));
        let f1 = band_db(&mono, fs, 700.0);
        let valley = band_db(&mono, fs, 840.0).max(band_db(&mono, fs, 980.0));
        let f2 = band_db(&mono, fs, 1120.0).max(band_db(&mono, fs, 1260.0));
        let ring = band_db(&mono, fs, 2800.0).max(band_db(&mono, fs, 2520.0));
        let side_e: f64 = exp.frames.iter().map(|&(l, r)| (l - r).powi(2)).sum();
        let mid_e: f64 = exp.frames.iter().map(|&(l, r)| (l + r).powi(2)).sum::<f64>().max(1e-18);
        let width_pct = (side_e / mid_e).sqrt() * 100.0;
        let line = format!(
            "{name:<27} | {h1:+5.1}  | {chest:+12.1}  | {f1:+5.1}  | {valley:+9.1}  | {f2:+6.1}  | {ring:+9.1}  | {width_pct:5.1} %\r\n   -> {desc}\r\n",
            name = exp.name,
            desc = exp.desc,
        );
        print!("{line}");
        report.push_str(&line);
    }
    write_stereo_pcm(&exp_dir.join("08-ab-comparison-sequence.wav"), &seq, 1.0)?;
    std::fs::write(exp_dir.join("EXPERIMENT-METRICS.txt"), &report)?;
    Ok(())
}

/// Configuration switches for the deep low-pitch laryngeal & aeroacoustic breath study around 06-R4 (73.4 Hz D2 / 55.0 Hz A1).
#[derive(Clone, Copy)]
struct LowHypothesisConfig {
    /// Use H0 baseline
    baseline_h0: bool,
    /// True 4-point physical body radiation in air with real time-of-flight delays & tissue low-pass filters:
    /// Lips (0 ms) + Nostrils/Sinuses (+0.19 ms) + Neck Wall LP (+0.25 ms) + Sternum/Thorax LP (+0.75 ms) + Torso (+1.15 ms)
    real_4point_body: bool,
    /// Ventricular (false fold) modulation depth: ~0.44 for 06-R4 throat-subharmonic lock
    vent_depth: f64,
    /// B1: Reynolds-number pulsed glottal jet vortex shedding in Morgagni's ventricle & across false folds (650..2600 Hz dipole)
    b1_pulsed_vortex: bool,
    /// B2: Posterior arytenoid glottal chink flow (220..1500 Hz) + subglottal tracheal (535/1380 Hz) breath coupling & B1/B2 softening
    b2_tracheal_chink: bool,
    /// B3: Pre-phonatory onset breath puff + 3D binaurally decorrelated nostril (+0.19 ms) & lip (0 ms) boundary-layer eddies
    b3_binaural_airflow: bool,
    /// Smooth vocal-fold adduction gate (1.0 = full phonation, 0.0 = abducted open glottis during inhale or release sigh)
    voicing_gate: f64,
    /// Inspiratory airflow drive (0.0 = exhale/phonation, 0.0..1.0 = physiological inhale with lowered larynx & open trachea)
    inhale_drive: f64,
    /// Post-phonatory abduction sigh drive (0.0..1.0 = warm exhalatory release sigh at phrase end)
    sigh_drive: f64,
    /// Overall amount of voiced-phase breath turbulence (B1 vortex + B2 chink + B3 eddies), 1.0 = B4 master
    breath_amt: f64,
    /// Real aerodynamic vortex turbulence intensity (0.0 = clean, 1.0 = natural living flow, 2.0 = heavy roaring throat turbulence)
    turb_depth: f64,
    /// Multi-level physiological stochastic aberration depth (0.0 = static, 1.0 = natural living human throat, 1.6 = rich organic flutter)
    aberration_depth: f64,
    /// "Звенящая нота на фоне баса" (Overtone Ring harmonic multiplier: 0.0 = Squillo 2.8k, 8.0 = D5, 10.0 = F#5, 12.0 = A5, 16.0 = D6)
    overtone_harmonic: f64,
    /// "Звенящая нота" ringing amplitude (0.0 = off, 1.0 = clear ringing flute/bell presence over the bass drone)
    overtone_ring_amt: f64,
}

/// Deep anatomical larynx + continuous series vocal tract + 4-point physical body radiator
/// + aeroacoustic breath engine (pulsed ventricular vortex, arytenoid chink, binaural nostril/lip eddies, inhale/exhale).
struct CoupledBassVoice {
    fs: f64,
    phase: f64,
    up_phase: f64,
    lr_phase: f64,
    vent_phase: f64,
    seconds: f64,
    seed: u32,
    seed_r: u32,
    flow_state: f64,
    prev_flow: f64,
    prev_ufalse: f64,
    vortex_bp1: f64,
    vortex_bp2: f64,
    jet_hiss_lp: f64,
    turb_rumble_lp1: f64,
    turb_rumble_lp2: f64,
    chink_lp1: f64,
    chink_lp2: f64,
    inhale_lp1: f64,
    inhale_lp2: f64,
    eddy_l_lp1: f64,
    eddy_l_lp2: f64,
    eddy_r_lp1: f64,
    eddy_r_lp2: f64,
    // Biomechanical 2-mass viscoelastic mucosal cushion state (192 kHz 4x sub-stepped)
    x1_l: f64,
    v1_l: f64,
    x2_l: f64,
    v2_l: f64,
    // Cycle-latched Fant (1995) LF parameter tuples (latched strictly at phase wrap to prevent mid-cycle glitches!)
    lf_l_low: (f64, f64, f64, f64, f64, f64, f64),
    lf_r_low: (f64, f64, f64, f64, f64, f64, f64),
    lf_l_up: (f64, f64, f64, f64, f64, f64, f64),
    lf_r_up: (f64, f64, f64, f64, f64, f64, f64),
    lf_v: (f64, f64, f64, f64, f64, f64, f64),
    // Dag Kargyraa ventricular odd-cycle occlusion & viscoelastic mucosal thud (125..330 Hz)
    vent_muffle_lp: f64,
    vent_thud_bp1: f64,
    vent_thud_bp2: f64,
    // Morgagni laryngeal ventricle pressure & low-passed mechano-acoustic pull
    p_vent: f64,
    pull_lp: f64,
    // Supraglottal Kelly-Lochbaum waveguide (24 sections = ~18 cm male bass vocal tract)
    sup_f: [f64; 24],
    sup_b: [f64; 24],
    // Asymmetric Left (3-sample) and Right (4-sample) Piriform Sinus side-branches
    pir_l_f: [f64; 3],
    pir_l_b: [f64; 3],
    pir_r_f: [f64; 4],
    pir_r_b: [f64; 4],
    // Subglottal trachea waveguide (18 sections = ~14 cm trachea to carina)
    sub_f: [f64; 18],
    sub_b: [f64; 18],
    // 4-point physical body propagation delay buffers (128 samples = 2.66 ms at 48 kHz)
    nose_buf: [f64; 128],
    neck_buf: [f64; 128],
    sternum_buf: [f64; 128],
    torso_buf: [f64; 128],
    body_w: usize,
    lip_lp: f64,
    velvet_lp1: f64,
    velvet_lp2: f64,
    prev_rad: f64,
    prev_nose: f64,
    torso_lp: f64,
    // 3D Close-Mic spherical head-shadow & proximity bass warmth states
    head_sh_l: f64,
    head_sh_r: f64,
    prox_bass_l: f64,
    prox_bass_r: f64,
    // Series / parallel vocal-tract modes
    parallel: [Mode2; 5],
    epilarynx: Mode2,
    epilarynx2: Mode2,
    piriform_notch: Mode2,
    // Nasal & paranasal sinus branch (tapped after F1 in the upper pharynx)
    sinus_low: Mode2,
    sinus_mid: Mode2,
    nasal_zero: Mode2,
    // Mechanical tissue/bone Helmholtz low-pass radiators for Sternum, Ribcage, Neck Wall, and Pharyngeal Sub-Bass
    sternum_sub: Mode2,
    chest_wall: Mode2,
    neck_wall: Mode2,
    trachea_pole: Mode2,
    trachea_pole2: Mode2,
    low_skirt: Mode2,
    sub_helmholtz: Mode2,
    // Multi-level stochastic aberration noise states ("слеплены из шумов разных уровней")
    drift_lp: f64,          // Уровень 1: Медленный диафрагмальный дрейф давления (0.8..2.2 Гц)
    tremor_bp1: f64,        // Уровень 2: Нервно-мышечный тремор связок (5.5 Гц полосовой шум)
    tremor_bp2: f64,
    jitter_lp: f64,         // Уровень 3: Микро-джиттер соударения кромок слизистой (25 Гц)
    vortex_perturb: f64,    // Уровень 4: Хаотические флуктуации скорости струи (160 Гц)
    // Биомеханическая инерция 2-го порядка спинки языка (плавная перестройка F2 без ступенек)
    f2_smooth: f64,
    f2_vel: f64,
}

impl CoupledBassVoice {
    /// Exact Fant (1995) area-balanced C0-continuous LF glottal pulse generator with 2-step Newton-Raphson
    /// integral refinement (< 1e-12 DC error) and thick Russian oktavist return-phase scaling.
    fn make_lf(tenseness: f64, f0_hz: f64) -> (f64, f64, f64, f64, f64, f64, f64) {
        let rd = (3.0 * (1.0 - tenseness)).clamp(0.45, 2.4);
        // Thick, meaty vocal fold return phase for low bass (55-73 Hz) so f0/2 and f0 carry massive physical weight:
        let pitch_scale = (f0_hz / 115.0).clamp(0.66, 1.0);
        let ra = (-0.01 + 0.048 * rd) * 0.28 * pitch_scale;
        let rk = 0.224 + 0.118 * rd;
        let denom = 0.11 * rd - ra * (0.5 + 1.2 * rk);
        let rg = if denom.abs() < 1e-4 { 1.0 } else { (rk / 4.0) * (0.5 + 1.2 * rk) / denom };
        let ta = ra.clamp(0.0042, 0.018);
        let tp = (1.0 / (2.0 * rg.max(0.2))).clamp(0.36, 0.54);
        let te = (tp * (1.0 + rk)).clamp(tp + 0.04, 0.78);
        let eps = 1.0 / ta;
        let shift = (-eps * (1.0 - te)).exp();
        let delta = (1.0 - shift).max(1e-4);
        let rhs = ((1.0 / eps) * (shift - 1.0) + (1.0 - te) * shift) / delta;
        let upper = (te - tp) / 2.0 - rhs;
        let omega = PI / tp;
        let s = (omega * te).sin();
        let y = -PI * s * upper / (tp * 2.0);
        let span = tp / 2.0 - te;
        let (alpha, e0) = if y > 1e-8 && span.abs() > 1e-4 && s.abs() > 1e-6 {
            let mut a = (y.ln() / span).clamp(0.0, 8.0);
            let cot_wt = (omega * te).cos() / s;
            for _ in 0..2 {
                let eat = (-a * te).exp();
                let num = omega * eat / s + a - omega * cot_wt;
                let den = a * a + omega * omega;
                let f_err = num / den - rhs;
                let d_num = -te * omega * eat / s + 1.0;
                let df = (d_num * den - 2.0 * a * num) / (den * den);
                if df.abs() > 1e-9 {
                    a = (a - f_err / df).clamp(-2.0, 12.0);
                }
            }
            let e = -1.0 / (s * (a * te).exp());
            (a, e)
        } else {
            (2.8, 0.15)
        };
        (alpha, e0, eps, shift, delta, te, omega)
    }

    fn new(fs: f64, seed: u32) -> Self {
        let init_lf = Self::make_lf(0.78, 73.42);
        let init_lf_v = Self::make_lf(0.68, 36.71);
        Self {
            fs,
            phase: 0.0,
            up_phase: (1.0 - 0.016_f64).rem_euclid(1.0),
            lr_phase: 0.0,
            vent_phase: 0.0,
            seconds: 0.0,
            seed,
            seed_r: seed ^ 0x9E37_79B9,
            flow_state: 0.0,
            prev_flow: 0.0,
            prev_ufalse: 0.0,
            vortex_bp1: 0.0,
            vortex_bp2: 0.0,
            jet_hiss_lp: 0.0,
            turb_rumble_lp1: 0.0,
            turb_rumble_lp2: 0.0,
            chink_lp1: 0.0,
            chink_lp2: 0.0,
            inhale_lp1: 0.0,
            inhale_lp2: 0.0,
            eddy_l_lp1: 0.0,
            eddy_l_lp2: 0.0,
            eddy_r_lp1: 0.0,
            eddy_r_lp2: 0.0,
            x1_l: 0.0,
            v1_l: 0.0,
            x2_l: 0.0,
            v2_l: 0.0,
            lf_l_low: init_lf,
            lf_r_low: init_lf,
            lf_l_up: init_lf,
            lf_r_up: init_lf,
            lf_v: init_lf_v,
            vent_muffle_lp: 0.0,
            vent_thud_bp1: 0.0,
            vent_thud_bp2: 0.0,
            p_vent: 0.0,
            pull_lp: 0.0,
            sup_f: [0.0; 24],
            sup_b: [0.0; 24],
            pir_l_f: [0.0; 3],
            pir_l_b: [0.0; 3],
            pir_r_f: [0.0; 4],
            pir_r_b: [0.0; 4],
            sub_f: [0.0; 18],
            sub_b: [0.0; 18],
            nose_buf: [0.0; 128],
            neck_buf: [0.0; 128],
            sternum_buf: [0.0; 128],
            torso_buf: [0.0; 128],
            body_w: 0,
            lip_lp: 0.0,
            velvet_lp1: 0.0,
            velvet_lp2: 0.0,
            prev_rad: 0.0,
            prev_nose: 0.0,
            torso_lp: 0.0,
            head_sh_l: 0.0,
            head_sh_r: 0.0,
            prox_bass_l: 0.0,
            prox_bass_r: 0.0,
            parallel: [Mode2::default(); 5],
            epilarynx: Mode2::default(),
            epilarynx2: Mode2::default(),
            piriform_notch: Mode2::default(),
            sinus_low: Mode2::default(),
            sinus_mid: Mode2::default(),
            nasal_zero: Mode2::default(),
            sternum_sub: Mode2::default(),
            chest_wall: Mode2::default(),
            neck_wall: Mode2::default(),
            trachea_pole: Mode2::default(),
            trachea_pole2: Mode2::default(),
            low_skirt: Mode2::default(),
            sub_helmholtz: Mode2::default(),
            drift_lp: 0.0,
            tremor_bp1: 0.0,
            tremor_bp2: 0.0,
            jitter_lp: 0.0,
            vortex_perturb: 0.0,
            f2_smooth: 920.0,
            f2_vel: 0.0,
        }
    }

    fn step_stereo(
        &mut self,
        base_f0: f64,
        vowel: f64,
        tract: f64,
        cfg: LowHypothesisConfig,
    ) -> (f64, f64) {
        self.seconds += 1.0 / self.fs;
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        let white = self.seed as f64 / u32::MAX as f64 * 2.0 - 1.0;

        self.seed_r ^= self.seed_r << 13;
        self.seed_r ^= self.seed_r >> 17;
        self.seed_r ^= self.seed_r << 5;
        let white_r = self.seed_r as f64 / u32::MAX as f64 * 2.0 - 1.0;

        // --- ЖИВЫЕ АБЕРРАЦИИ ИЗ ШУМОВ РАЗНЫХ УРОВНЕЙ (Multi-Level Noise Layering) ---
        // Уровень 1: Медленный физиологический дрейф подсвязочного давления (0.8..2.2 Гц Brownian noise):
        let f_dr = 1.0 - (-TAU * 1.6 / self.fs).exp();
        self.drift_lp += f_dr * (white - self.drift_lp);
        let drift = self.drift_lp * 1.8;

        // Уровень 2: Нервно-мышечный тремор голосовых связок (полосовой стохастический шум 5.5 Гц):
        let f_tr = 1.0 - (-TAU * 7.5 / self.fs).exp();
        self.tremor_bp1 += f_tr * (white - self.tremor_bp1);
        self.tremor_bp2 += (1.0 - (-TAU * 4.5 / self.fs).exp()) * (self.tremor_bp1 - self.tremor_bp2);
        let tremor = (self.tremor_bp1 - 0.70 * self.tremor_bp2) * 2.4;

        // Уровень 3: Микро-джиттер соударения слизистой оболочки (25 Гц lowpass jitter):
        let f_jit = 1.0 - (-TAU * 26.0 / self.fs).exp();
        self.jitter_lp += f_jit * (white_r - self.jitter_lp);
        let jitter = self.jitter_lp * 1.6;

        // Уровень 4: Хаотические флуктуации скорости струи (160 Гц vortex perturbation):
        let f_vp = 1.0 - (-TAU * 160.0 / self.fs).exp();
        self.vortex_perturb += f_vp * (white - self.vortex_perturb);
        let v_perturb = self.vortex_perturb * 1.4;

        // Суммарная живая органическая физиологическая модуляция:
        let ab = cfg.aberration_depth;

        // Дыхательная амплитудная модуляция (AM) давления легких (диафрагма 1.6 Гц + тремор 5.5 Гц):
        let p_lung = (1.0 + 0.080 * drift * ab + 0.045 * tremor * ab).clamp(0.72, 1.35);

        // Центрированная частотная нестабильность связок (FM, мягкие ±13 центов без уплывания строя):
        let flutter = (0.35 * drift + 0.45 * tremor + 0.20 * jitter) * ab;

        let p_supra_ret = self.sup_b[0];
        let p_sub_ret = self.sub_b[0];

        // Dynamic laryngeal pulling with diaphragmatic sway (~1.2% tract length drift):
        let inhale = cfg.inhale_drive.clamp(0.0, 1.0);
        let sigh = cfg.sigh_drive.clamp(0.0, 1.0);
        let v_gate = cfg.voicing_gate.clamp(0.0, 1.0);
        let tract_eff = tract * (1.0 + 0.048 * inhale + 0.015 * sigh + 0.012 * drift * ab);

        // Mechano-acoustic frequency pulling from trachea, Morgagni ventricle, and epilarynx:
        // Low-passed below 18 Hz so vocal fold tissue inertia never suffers audio-rate FM intermodulation!
        let raw_pull = if cfg.baseline_h0 {
            0.0
        } else {
            (p_sub_ret - p_supra_ret + 0.35 * self.p_vent).tanh()
        };
        let f_pull = 1.0 - (-TAU * 18.0 / self.fs).exp();
        self.pull_lp += f_pull * (raw_pull - self.pull_lp);
        let pull = 0.0020 * self.pull_lp;
        let f0 = base_f0 * (1.0 + 0.0075 * flutter + pull);

        // Стохастический медленный дрейф асимметрии левой и правой складок (без 18.5 Гц тремоло-биений):
        self.lr_phase = (self.lr_phase + (2.4 + 1.8 * tremor + 1.2 * jitter * ab) / self.fs).rem_euclid(1.0);
        let lr_slip = (TAU * self.lr_phase).sin() * 0.45
            + 0.35 * drift * ab
            + 0.20 * jitter * ab;

        // --- H0 BASELINE ---
        if cfg.baseline_h0 {
            self.phase = (self.phase + f0 / self.fs).rem_euclid(1.0);
            let p = self.phase;
            let te = 0.54;
            let tp = 0.41;
            let ta = 0.008_f64;
            let eps = 1.0 / ta;
            let shift = (-eps * (1.0 - te)).exp();
            let lf = if p > te {
                (-(-eps * (p - te)).exp() + shift) / (1.0 - shift)
            } else {
                let omega = PI / tp;
                0.42 * (1.35 * p).exp() * (omega * p).sin()
            };
            let exc = (lf + 0.007 * white) * (1.0 + 0.04 * flutter);
            let f = [680.0 * tract, 1180.0 * tract, 2520.0 * tract, 3450.0 * tract, 4450.0 * tract];
            let bw = [95.0, 125.0, 170.0, 230.0, 300.0];
            let weights = [1.20, -0.82, 0.54, -0.32, 0.20];
            let mut out = 0.0;
            for i in 0..5 {
                out += weights[i] * self.parallel[i].tick_band(exc, f[i], bw[i], self.fs);
            }
            out += self.low_skirt.tick_old(exc, f[0], bw[0], self.fs) * 0.92
                - self.chest_wall.tick_band(exc, 210.0 * tract.sqrt(), 135.0, self.fs) * 0.48;
            let s = out * (self.seconds / 0.035).min(1.0);
            return (s, s);
        }

        // --- 1. GLOTTAL & VENTRICULAR BIOMECHANICS (4x Sub-Stepped 192 kHz Exact Fant-1995 Area-Balanced LF + Mucosa) ---
        // Eliminates the 1180 Hz / 2480 Hz / 1980 Hz metallic oscillators and bipolar 2015 Hz Mexican-hat wavelets.
        // Solves the exact zero-mean (area-balanced) C0-continuous Fant (1995) glottal flow derivative at 192 kHz,
        // coupled with critically damped viscoelastic mucosal compliance and ventricular false-fold lock (f0/2).
        let dt_sub = 1.0 / (4.0 * self.fs);
        let v_depth = (cfg.vent_depth * v_gate).clamp(0.0, 0.72);

        // Dynamic tenseness & return phase governed by subglottal lung pressure P_lung and micro-shimmer:
        let sq_adduct = if cfg.overtone_ring_amt > 0.01 && cfg.overtone_harmonic <= 0.5 { 0.08 } else { 0.0 };
        let oq_shimmer = (0.015 * drift + 0.010 * jitter) * ab;
        let lr_split = 0.0042 * lr_slip;
        let tense_l = (0.80 * p_lung.powf(0.35) + sq_adduct + lr_split - oq_shimmer).clamp(0.58, 0.94);
        let tense_r = (0.79 * p_lung.powf(0.35) + sq_adduct - lr_split - oq_shimmer).clamp(0.58, 0.94);

        // Exact Fant (1995) area-balanced C0-continuous LF glottal pulse generator:
        // Integrates to 0 over [0, 1] (opening dome ~ +0.24, smooth exponential closing peak = -1.0 at te):
        let make_lf = |tenseness: f64, f0_hz: f64| -> (f64, f64, f64, f64, f64, f64, f64) {
            let rd = (3.0 * (1.0 - tenseness)).clamp(0.45, 2.4);
            // Scale return time with pitch so the glottal corner frequency sits naturally at ~1.9 kHz even at 55-73 Hz:
            let pitch_scale = (f0_hz / 135.0).clamp(0.42, 1.0);
            let ra = (-0.01 + 0.048 * rd) * 0.28 * pitch_scale;
            let rk = 0.224 + 0.118 * rd;
            let denom = 0.11 * rd - ra * (0.5 + 1.2 * rk);
            let rg = if denom.abs() < 1e-4 { 1.0 } else { (rk / 4.0) * (0.5 + 1.2 * rk) / denom };
            let ta = ra.clamp(0.0038, 0.016);
            let tp = (1.0 / (2.0 * rg.max(0.2))).clamp(0.36, 0.54);
            let te = (tp * (1.0 + rk)).clamp(tp + 0.04, 0.78);
            let eps = 1.0 / ta;
            let shift = (-eps * (1.0 - te)).exp();
            let delta = (1.0 - shift).max(1e-4);
            let rhs = ((1.0 / eps) * (shift - 1.0) + (1.0 - te) * shift) / delta;
            let upper = (te - tp) / 2.0 - rhs;
            let omega = PI / tp;
            let s = (omega * te).sin();
            let y = -PI * s * upper / (tp * 2.0);
            let span = tp / 2.0 - te;
            let (alpha, e0) = if y > 1e-8 && span.abs() > 1e-4 && s.abs() > 1e-6 {
                let a = (y.ln() / span).clamp(0.0, 5.2);
                let e = -1.0 / (s * (a * te).exp());
                (a, e)
            } else {
                (2.8, 0.15)
            };
            (alpha, e0, eps, shift, delta, te, omega)
        };

        let eval_lf = |ph: f64, params: (f64, f64, f64, f64, f64, f64, f64)| -> (f64, f64) {
            let (alpha, e0, eps, shift, delta, te, omega) = params;
            let t = ph.rem_euclid(1.0);
            let deriv = if t > te {
                (-(-eps * (t - te)).exp() + shift) / delta
            } else {
                e0 * (alpha * t).exp() * (omega * t).sin()
            };
            let area = if t < te {
                let x = t / te;
                (PI * x).sin().powf(1.35) * (0.65 + 0.35 * x)
            } else {
                0.0
            };
            (deriv, area)
        };

        let lf_l_params = make_lf(tense_l, f0);
        let lf_r_params = make_lf(tense_r, f0);
        let lf_v_params = make_lf(0.68, f0 * 0.5);

        let mut ug_deriv_acc = 0.0;
        let mut a_true_acc = 0.0;
        let mut vent_gate_acc = 0.0;
        let mut u_true_acc = 0.0;
        let mut d_vent_acc = 0.0;

        // Critically damped viscoelastic mucosal tissue compliance (2350 Hz & 1150 Hz — warm flesh, ZERO metallic ringing!):
        let w_muc1 = TAU * 2350.0;
        let w_muc2 = TAU * 1150.0;

        for _ in 0..4 {
            self.phase = (self.phase + f0 * dt_sub).rem_euclid(1.0);
            let p_sub = self.phase;
            // Vertical mucosal wave phase delay between lower and upper margins (0.016 of period):
            let p_up = (p_sub + 1.0 - 0.016).rem_euclid(1.0);

            let (d_1l, a_1l) = eval_lf(p_sub, lf_l_params);
            let (d_1r, a_1r) = eval_lf(p_sub, lf_r_params);
            let (d_2l, a_2l) = eval_lf(p_up, lf_l_params);
            let (d_2r, a_2r) = eval_lf(p_up, lf_r_params);

            let a_low = 0.52 * a_1l + 0.48 * a_1r;
            let a_up = 0.52 * a_2l + 0.48 * a_2r;
            let a_series = (a_low * a_up) / (a_low * a_low + a_up * a_up + 1e-6).sqrt() * 1.414;
            let mucosal_zipper = (a_up - a_low).max(0.0) * 0.30;
            let a_true_sub = (a_series + mucosal_zipper) * v_gate;

            // Ventricular (false-fold) aerodynamic subharmonic lock at f0 / 2 (Kargyraa period-doubling):
            let sync_err = (TAU * (p_sub - 2.0 * self.vent_phase)).sin();
            self.vent_phase = (self.vent_phase + (f0 * 0.5 + 0.35 * f0 * a_true_sub * sync_err) * dt_sub).rem_euclid(1.0);
            let (d_vent, a_vent) = eval_lf(self.vent_phase, lf_v_params);
            let vent_gate_sub = (1.0 - v_depth) + v_depth * (0.25 + 0.75 * a_vent);

            // Period-doubling ventricular modulation of the true vocal fold closure (authentic Kargyraa subharmonic!):
            let vent_mod = 1.0 + 0.46 * (TAU * self.vent_phase).cos() * v_depth;
            let raw_lf_deriv = ((0.38 * (d_1l + d_1r) + 0.22 * (d_2l + d_2r)) * vent_mod
                + 0.42 * d_vent * v_depth)
                * v_gate
                * p_lung.powf(1.20);

            // Critically damped viscoelastic mucosal filter (zeta = 1.0 -> zero overshoot, zero metallic ringing):
            let acc1 = -w_muc1 * w_muc1 * self.x1_l - 2.0 * w_muc1 * self.v1_l + raw_lf_deriv * w_muc1 * w_muc1;
            self.v1_l += acc1 * dt_sub;
            self.x1_l += self.v1_l * dt_sub;

            let acc2 = -w_muc2 * w_muc2 * self.x2_l - 2.0 * w_muc2 * self.v2_l + raw_lf_deriv * w_muc2 * w_muc2;
            self.v2_l += acc2 * dt_sub;
            self.x2_l += self.v2_l * dt_sub;

            // Transglottal volume velocity with sub/supraglottal pressure feedback:
            let dp_true = ((1.0 + 0.35 * (p_sub_ret - 0.55 * self.p_vent - 0.48 * p_supra_ret).tanh()) * p_lung).max(0.18);
            let u_target = a_true_sub * vent_gate_sub * dp_true.sqrt() * (1.0 + 0.03 * v_perturb * ab);
            let alpha_u = if u_target > self.flow_state { 0.08 } else { 0.28 };
            self.flow_state += alpha_u * (u_target - self.flow_state);

            let cushioned_deriv = if sq_adduct > 0.01 {
                0.68 * raw_lf_deriv + 0.22 * self.x1_l + 0.10 * self.x2_l
            } else {
                0.38 * raw_lf_deriv + 0.42 * self.x1_l + 0.20 * self.x2_l
            };
            ug_deriv_acc += 0.25 * cushioned_deriv;
            a_true_acc += 0.25 * a_true_sub;
            vent_gate_acc += 0.25 * vent_gate_sub;
            u_true_acc += 0.25 * self.flow_state;
            d_vent_acc += 0.25 * d_vent * v_depth;
        }

        let u_true = u_true_acc;
        let a_true = a_true_acc;
        let vent_gate = vent_gate_acc;
        let u_false = u_true * vent_gate;

        let norm_d = (self.fs / 3600.0).min(14.0);
        let du_true = (u_true - self.prev_flow) * norm_d;
        let du_false = (u_false - self.prev_ufalse) * norm_d;
        self.prev_flow = u_true;
        self.prev_ufalse = u_false;

        // Effective glottal opening area (includes phonatory opening + posterior chink + abduction during inhale/sigh):
        let chink_area = if cfg.b2_tracheal_chink {
            0.055 + 0.35 * sigh + 0.65 * inhale
        } else {
            0.35 * sigh + 0.65 * inhale
        };
        let ag = (a_true * vent_gate + chink_area).clamp(0.0, 1.2);
        let open_c = (ag / (ag + 0.14)) * (0.38 * p_supra_ret - 0.30 * p_sub_ret + 0.24 * self.p_vent);
        let ug_deriv = 1.95 * ug_deriv_acc + 0.22 * du_false + 0.18 * du_true + open_c;

        // Aeroacoustic ducking factor at the instant of fold closure so turbulence fills the open jet
        // rather than stacking on the negative closure peak:
        let snap_duck = 1.0 / (1.0 + 3.0 * ug_deriv_acc.abs());

        // --- REAL ORGANIC AERODYNAMIC TURBULENCE ---
        // 1. Low-frequency throat vortex rumble / aerodynamic chug (120..320 Hz):
        let f_r = 1.0 - (-TAU * 260.0 / self.fs).exp();
        self.turb_rumble_lp1 += f_r * (white - self.turb_rumble_lp1);
        self.turb_rumble_lp2 += f_r * (self.turb_rumble_lp1 - self.turb_rumble_lp2);
        let turb_rumble = self.turb_rumble_lp1 - 0.50 * self.turb_rumble_lp2;

        // 2. Mid-frequency shear layer vortices in Morgagni's ventricle (650..2500 Hz dipole):
        let f_vort = 1.0 - (-TAU * 2500.0 / self.fs).exp();
        self.vortex_bp1 += f_vort * (white - self.vortex_bp1);
        self.vortex_bp2 += (1.0 - (-TAU * 650.0 / self.fs).exp()) * (self.vortex_bp1 - self.vortex_bp2);
        let dipole_vortex = self.vortex_bp1 - 0.76 * self.vortex_bp2;

        // 3. High-frequency mucosal detachment hiss & airway breath (3.9 kHz):
        let f_hiss = 1.0 - (-TAU * 3900.0 / self.fs).exp();
        self.jet_hiss_lp += f_hiss * ((white - self.vortex_bp1) - self.jet_hiss_lp);

        let t_mult = cfg.turb_depth;
        let (vortex, vent_vortex_exc) = if cfg.b1_pulsed_vortex {
            let reynolds_jet = (u_true.max(0.0).powf(1.45) * (1.0 + 0.65 * (1.0 - vent_gate))
                + 0.24 * (1.0 - a_true.min(1.0)) * v_gate)
                * snap_duck;
            let sub_mod = 1.0 + 0.18 * p_sub_ret.tanh();
            let v_burst = (dipole_vortex * 0.09 + turb_rumble * 0.13 * t_mult + self.jet_hiss_lp * 0.030)
                * reynolds_jet * sub_mod;
            (v_burst, (dipole_vortex * 0.10 + turb_rumble * 0.07 * t_mult) * reynolds_jet)
        } else {
            let shear = ((a_true * vent_gate) * (0.8 + 0.7 * ug_deriv.abs())).clamp(0.0, 3.2);
            ((self.vortex_bp1 - self.vortex_bp2) * 0.044 * (0.10 + shear), 0.0)
        };

        // Overdamped Morgagni ventricle cavity pressure (no 1980 Hz high-Q ringing!):
        let vent_charge = (u_true - u_false) + vent_vortex_exc - 0.25 * p_supra_ret + 0.20 * p_sub_ret;
        self.p_vent = (0.82 * self.p_vent + 0.18 * vent_charge).clamp(-2.0, 2.0);
        let sub_drive = (0.45 * ug_deriv_acc + 0.35 * du_false + 0.45 * d_vent_acc + 0.28 * self.p_vent).clamp(-2.5, 2.5);

        // --- AEROACOUSTIC BREATH MECHANISM B2: Posterior Arytenoid Glottal Chink & Subglottal Tracheal Stream ---
        let f_chink1 = 1.0 - (-TAU * 1480.0 / self.fs).exp();
        let f_chink2 = 1.0 - (-TAU * 230.0 / self.fs).exp();
        self.chink_lp1 += f_chink1 * (white - self.chink_lp1);
        self.chink_lp2 += f_chink2 * (self.chink_lp1 - self.chink_lp2);
        let chink_tubular = self.chink_lp1 - 0.68 * self.chink_lp2;

        // Pre-phonatory exhale onset puff (0..45 ms natural air rush before full fold closure)
        let onset_puff = if cfg.b3_binaural_airflow && inhale < 0.05 {
            (self.seconds / 0.010).min(1.0) * (-self.seconds / 0.028).exp()
        } else {
            0.0
        };

        let chink_stream = if cfg.b2_tracheal_chink || sigh > 0.001 || onset_puff > 0.001 {
            let chink_env = ((if cfg.b2_tracheal_chink { 0.08 * snap_duck } else { 0.0 })
                + 0.16 * onset_puff * snap_duck)
                * cfg.breath_amt
                + 0.16 * sigh * (1.0 - 0.5 * v_gate);
            chink_tubular * chink_env * (1.0 + 0.18 * p_sub_ret.tanh())
        } else {
            0.0
        };

        // --- AEROACOUSTIC BREATH MECHANISM B5: Physiological Inhale Stream (Lips -> Pharynx -> Open Glottis -> Trachea) ---
        let f_inh1 = 1.0 - (-TAU * 2150.0 / self.fs).exp();
        let f_inh2 = 1.0 - (-TAU * 280.0 / self.fs).exp();
        self.inhale_lp1 += f_inh1 * ((0.65 * white + 0.35 * white_r) - self.inhale_lp1);
        self.inhale_lp2 += f_inh2 * (self.inhale_lp1 - self.inhale_lp2);
        let inhale_stream = if inhale > 0.001 {
            (self.inhale_lp1 - 0.60 * self.inhale_lp2 + 0.25 * self.jet_hiss_lp) * inhale * 0.38
        } else {
            0.0
        };

        // Linear, unclipped acoustic source excitation (no .tanh() intermodulation between impulse and breath):
        let glottal_exc = ((ug_deriv + vortex + 0.45 * chink_stream) * 0.92 - 0.45 * inhale_stream)
            * (1.0 + 0.03 * flutter);

        // --- 2. ANATOMICAL KELLY-LOCHBAUM WAVEGUIDES (18 cm Supraglottal + 14 cm Subglottal + L/R Piriform) ---
        let areas_a: [f64; 24] = [
            0.36, 0.40, 0.46, 0.56, // narrow epilarynx funnel (~3 cm)
            4.4, 4.9, 5.3, 5.5, 5.0, 4.3, 3.6, 3.2, // deep hypopharynx & pharynx
            4.5, 5.4, 6.2, 7.0, 7.6, 7.8, 7.2, 6.6, 5.8, 5.0, 4.4, 3.8, // oral cavity
        ];
        let areas_o: [f64; 24] = [
            0.35, 0.39, 0.44, 0.52,
            3.8, 4.6, 5.4, 6.0, 5.8, 4.9, 3.8, 3.0,
            2.8, 3.6, 4.8, 6.2, 7.2, 7.4, 6.4, 4.8, 3.2, 2.2, 1.6, 1.3,
        ];
        let areas_e: [f64; 24] = [
            0.38, 0.42, 0.48, 0.60,
            4.8, 5.4, 5.8, 5.6, 5.2, 4.4, 3.4, 2.6,
            2.1, 1.8, 1.6, 1.7, 2.0, 2.6, 3.4, 4.0, 4.6, 4.8, 4.5, 4.2,
        ];
        // Анатомический профиль каргыраа/хоомей: расширенная нижняя глотка + купол спинки языка у твердого нёба + округлые губы:
        let areas_karg: [f64; 24] = [
            0.32, 0.36, 0.42, 0.50, // сомкнутая воронка надгортанника
            5.2, 6.0, 6.6, 6.8, 6.2, 5.1, 3.4, 2.1, // огромный резонатор нижней глотки
            1.4, 1.1, 1.2, 1.6, 2.8, 4.2, 5.0, 4.4, 3.2, 2.1, 1.5, 1.3, // нёбное сужение языка (фокусировка F2) и губы
        ];
        let karg_morph = if cfg.overtone_harmonic > 0.5 {
            (cfg.overtone_ring_amt * 0.85).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut areas = [0.0; 24];
        for i in 0..24 {
            let base_a = if vowel < 0.5 {
                let m = vowel * 2.0;
                areas_a[i] * (1.0 - m) + areas_o[i] * m
            } else {
                let m = (vowel - 0.5) * 2.0;
                areas_o[i] * (1.0 - m) + areas_e[i] * m
            };
            areas[i] = base_a * (1.0 - karg_morph) + areas_karg[i] * karg_morph;
        }

        let ag_clamped = ag.clamp(0.0, 1.0);
        let r_glot = 0.95 - 0.46 * ag_clamped;
        let trans_glot = 0.34 * ag_clamped;

        let mut next_sup_f = [0.0; 24];
        let mut next_sup_b = [0.0; 24];
        next_sup_f[0] = (glottal_exc * 0.48 + r_glot * self.sup_b[0] + trans_glot * self.sub_b[0])
            .clamp(-4.5, 4.5);

        for i in 0..23 {
            let a1 = areas[i];
            let a2 = areas[i + 1];
            let k = (a2 - a1) / (a2 + a1);
            let f_in = self.sup_f[i] * 0.9978;
            let b_in = self.sup_b[i + 1] * 0.9978;
            let junction = k * (f_in - b_in);
            next_sup_f[i + 1] = f_in + junction;
            next_sup_b[i] = b_in + junction;
        }

        // Left Piriform Sinus (3-sample side branch at junction 3) & Right Piriform Sinus (4-sample at junction 4)
        let pir_l_in = next_sup_f[3];
        let pir_l_ret = self.pir_l_b[0];
        next_sup_f[3] -= 0.19 * (pir_l_in - pir_l_ret);
        next_sup_b[2] -= 0.19 * (pir_l_in - pir_l_ret);
        self.pir_l_f[2] = self.pir_l_f[1];
        self.pir_l_f[1] = self.pir_l_f[0];
        self.pir_l_f[0] = 0.81 * pir_l_in + 0.19 * pir_l_ret;
        self.pir_l_b[0] = self.pir_l_b[1];
        self.pir_l_b[1] = self.pir_l_b[2];
        self.pir_l_b[2] = 0.91 * self.pir_l_f[2];

        let pir_r_in = next_sup_f[4];
        let pir_r_ret = self.pir_r_b[0];
        next_sup_f[4] -= 0.23 * (pir_r_in - pir_r_ret);
        next_sup_b[3] -= 0.23 * (pir_r_in - pir_r_ret);
        self.pir_r_f[3] = self.pir_r_f[2];
        self.pir_r_f[2] = self.pir_r_f[1];
        self.pir_r_f[1] = self.pir_r_f[0];
        self.pir_r_f[0] = 0.77 * pir_r_in + 0.23 * pir_r_ret;
        self.pir_r_b[0] = self.pir_r_b[1];
        self.pir_r_b[1] = self.pir_r_b[2];
        self.pir_r_b[2] = self.pir_r_b[3];
        self.pir_r_b[3] = 0.93 * self.pir_r_f[3];

        let lip_inc = self.sup_f[23];
        self.lip_lp += 0.35 * (lip_inc - self.lip_lp);
        // During inhalation (`inhale_stream`), inspiratory turbulence enters inward at the lips (`next_sup_b[23]`)!
        next_sup_b[23] = -0.89 * self.lip_lp + 0.65 * inhale_stream;

        let epi_standing = (next_sup_f[2] - next_sup_b[2]) + 0.55 * (pir_l_ret - pir_r_ret);
        let phar_standing = next_sup_f[7] + next_sup_b[7];

        self.sup_f = next_sup_f;
        self.sup_b = next_sup_b;

        // Subglottal trachea & bronchial tree (18 segments = ~14 cm)
        let mut next_sub_f = [0.0; 18];
        let mut next_sub_b = [0.0; 18];
        next_sub_f[0] = (-glottal_exc * 0.44 + 0.55 * chink_stream + 0.70 * inhale_stream
            + r_glot * self.sub_b[0] + trans_glot * self.sup_b[0])
            .clamp(-4.5, 4.5);
        for i in 0..17 {
            let k = if i == 6 || i == 12 { -0.18 } else { 0.07 };
            let f_in = self.sub_f[i] * 0.9965;
            let b_in = self.sub_b[i + 1] * 0.9965;
            let j = k * (f_in - b_in);
            next_sub_f[i + 1] = f_in + j;
            next_sub_b[i] = b_in + j;
        }
        next_sub_b[17] = -0.78 * self.sub_f[17];
        let sub_chest_wave = next_sub_f[6] + next_sub_b[6] + 0.65 * (next_sub_f[13] + next_sub_b[13]);
        self.sub_f = next_sub_f;
        self.sub_b = next_sub_b;

        // --- ЕДИНЫЙ ВОКАЛЬНЫЙ ТРАКТ (True Cascade Lorentzian Architecture — БЕЗ гребенки и пластика!) ---
        // Глубокий мужской профиль basso profondo (опущенная гортань, широкая глотка, теплая гласная /a/-/o/):
        let vowels = [
            [520.0, 920.0, 2420.0, 3280.0, 4180.0],
            [430.0, 780.0, 2380.0, 3240.0, 4120.0],
            [480.0, 1680.0, 2480.0, 3360.0, 4240.0],
        ];
        let v_idx = if vowel < 0.5 { 0 } else { 1 };
        let v_mix = if vowel < 0.5 { vowel * 2.0 } else { (vowel - 0.5) * 2.0 };
        let mut f = [0.0; 5];
        for i in 0..5 {
            f[i] = (vowels[v_idx][i] * (1.0 - v_mix) + vowels[v_idx + 1][i] * v_mix) * tract_eff;
        }
        // Естественное затухание мягких влажных стенок глотки (Fujimura & Lindqvist 1971):
        let mut bw = [78.0, 88.0, 135.0, 195.0, 260.0];

        let open_glot = (a_true * vent_gate).clamp(0.0, 1.0);
        let abduct_bw = inhale + 0.65 * sigh + if cfg.b2_tracheal_chink { 0.04 } else { 0.0 };

        let is_overtone_mode = cfg.overtone_ring_amt > 0.01 && cfg.overtone_harmonic > 0.5;
        let is_squillo_mode = cfg.overtone_ring_amt > 0.01 && cfg.overtone_harmonic <= 0.5;

        if is_overtone_mode {
            // Режим горлового пения (Каргыраа / Хоомей):
            // Спинка языка поднимается к твердому нёбу и настраивает ВТОРУЮ ФОРМАНТУ ТРАКТА (F2)
            // прямо на целевую гармонику баса! Звон — это сама гласная F2 единого тракта!
            let harm = cfg.overtone_harmonic.round();
            let target_f2 = (base_f0 * harm).clamp(480.0, 1650.0);
            let alpha_tongue = 1.0 - (-TAU * 18.0 / self.fs).exp();
            self.f2_smooth += alpha_tongue * (target_f2 - self.f2_smooth);

            // Первая форманта (F1) удерживает глубокую полость глотки (~410..560 Гц), давая мощный фундамент:
            f[0] = (self.f2_smooth * 0.60).clamp(410.0, 560.0) * tract_eff;
            f[1] = self.f2_smooth;
            f[2] = (2320.0 * tract_eff).max(self.f2_smooth + 640.0);

            let focus = cfg.overtone_ring_amt.clamp(0.5, 1.4);
            bw[0] = 62.0 + 42.0 * open_glot + 40.0 * abduct_bw;
            bw[1] = (22.0 / focus) + 22.0 * open_glot + 22.0 * abduct_bw;
            bw[2] = 115.0 + 30.0 * open_glot;
        } else {
            let alpha_tongue = 1.0 - (-TAU * 18.0 / self.fs).exp();
            self.f2_smooth += alpha_tongue * (f[1] - self.f2_smooth);
            f[0] *= 1.0 + 0.05 * ag_clamped;
            f[1] *= 1.0 + 0.025 * ag_clamped;
            bw[0] += 54.0 * open_glot + 48.0 * abduct_bw;
            bw[1] += 38.0 * open_glot + 32.0 * abduct_bw;

            if is_squillo_mode {
                // Оперный бас-профундо (Basso Profondo Squillo):
                // Опущенная гортань (F1=490 Гц, F2=880 Гц) + кластеризация F3/F4 вокруг 2740..3060 Гц (Сундберг):
                f[0] = 490.0 * tract_eff;
                f[1] = 880.0 * tract_eff;
                f[2] = 2740.0 * tract_eff;
                f[3] = 3060.0 * tract_eff;
                bw[2] = 58.0 + 22.0 * open_glot;
                bw[3] = 74.0 + 25.0 * open_glot;
            }
        }

        // Subglottal tracheal poles (535 Hz & 1380 Hz) driven by glottis + chink + inspiratory flow
        let trach_exc = glottal_exc + 0.65 * sub_chest_wave + 0.90 * chink_stream + 1.15 * inhale_stream;
        let trach1 = self.trachea_pole.tick_band(
            trach_exc,
            535.0 * tract_eff.sqrt(),
            84.0,
            self.fs,
        );
        let trach2 = self.trachea_pole2.tick_band(
            trach_exc,
            1380.0 * tract_eff.sqrt(),
            125.0,
            self.fs,
        );

        // --- 3. TRUE CASCADE VOCAL TRACT & 4-POINT BODY RADIATION IN AIR ---
        let chink_coup = if cfg.b2_tracheal_chink { 0.12 * snap_duck } else { 0.0 } + 0.38 * inhale + 0.30 * sigh;
        let trach_transmitted = (ag_clamped + chink_coup).min(1.0) * (0.28 * trach1 - 0.16 * trach2);

        // Clean pharyngeal excitation (glottal jet + pharyngeal standing wave + tracheal breath):
        let tract_drive = 0.72 * glottal_exc
            + 0.42 * phar_standing
            + 0.24 * epi_standing
            + 0.30 * chink_stream
            + 0.42 * inhale_stream
            - trach_transmitted;

        // Физиологическое тембральное дыхание формант:
        let f1_am = 1.0 + (0.015 * tremor + 0.010 * drift) * ab;
        let f2_am = if is_overtone_mode {
            1.0 + (0.0028 * tremor - 0.0020 * drift + 0.0010 * jitter) * ab
        } else {
            1.0 + (0.012 * tremor - 0.008 * drift) * ab
        };
        let f3_am = 1.0 + (0.008 * tremor - 0.004 * drift) * ab;
        let f_dyn = [
            f[0] * f1_am,
            f[1] * f2_am,
            f[2] * f3_am,
            f[3] * (1.0 + 0.005 * tremor * ab),
            f[4],
        ];
        let bw_dyn = [
            bw[0] * (1.0 + 0.06 * drift * ab),
            bw[1] * (1.0 + 0.05 * drift * ab),
            bw[2],
            bw[3],
            bw[4],
        ];

        // Единая последовательно-связанная колонка резонаторов тракта (F1 -> F2 -> F3 -> F4 -> F5):
        // В режиме обертона (Каргыраа) спинка языка фокусирует F2 на целевой гармонике (звенящая нота в самом теле гласной!),
        // а в модальном режиме F3..F5 естественно спадают (-18 дБ относительно F1), убирая любой ВЧ-зуд!
        let f2_weight = if is_overtone_mode {
            let freq_comp = (f[1] / 540.0).powf(0.92).clamp(1.0, 2.55);
            -3.65 * cfg.overtone_ring_amt.clamp(0.7, 1.35) * freq_comp
        } else {
            -2.35
        };
        let f3_weight = if is_squillo_mode { 3.45 } else { 1.05 };
        let f4_weight = if is_squillo_mode { -2.40 } else { -0.58 };
        let horn_weights = [3.15, f2_weight, f3_weight, f4_weight, 0.32];
        let mut mode_outs = [0.0; 5];
        let mut oral_modes = 0.0;

        for i in 0..5 {
            let q_boost = (f_dyn[i] / bw_dyn[i]).sqrt() * 0.38;
            let stage_in = if i > 0 {
                // Истинная последовательная (каскадная) связь полостей: F1 питает F2, F2 питает F3!
                (1.0 - 0.14 * i as f64) * tract_drive + 1.55 * mode_outs[i - 1]
            } else {
                tract_drive
            };
            let y_i = self.parallel[i].tick_band(stage_in, f_dyn[i], bw_dyn[i], self.fs);
            mode_outs[i] = y_i * (1.0 + 0.35 * q_boost);
            oral_modes += horn_weights[i] * q_boost * y_i;
        }

        // Глубокая фарингальная опора F1 (пропускает фундаментальный бас f0/2f0 в ротовую полость):
        let f1_skirt = self.low_skirt.tick_old(tract_drive, f[0], bw[0], self.fs) * 1.05;

        // Надгортанная воронка (Epilarynx): мягкая и бархатная в обычном басе (без металлического звона),
        // серебристая и сфокусированная в оперном Squillo (2810 & 2960 Гц):
        let epi_in = 0.55 * tract_drive
            + (if is_squillo_mode { 2.85 } else { 1.10 }) * mode_outs[2]
            + 0.45 * epi_standing
            + 0.30 * vent_vortex_exc;
        let (epi_f1, epi_f2, epi_bw1, epi_bw2, epi_gain) = if is_squillo_mode {
            (
                2810.0 * tract_eff,
                2960.0 * tract_eff,
                28.0 + 14.0 * open_glot,
                34.0 + 16.0 * open_glot,
                14.5 * cfg.overtone_ring_amt.clamp(0.6, 1.3),
            )
        } else {
            (
                2740.0 * tract_eff,
                3040.0 * tract_eff,
                95.0 + 25.0 * open_glot,
                115.0 + 28.0 * open_glot,
                0.75,
            )
        };
        let epi1 = self.epilarynx.tick_band(epi_in, epi_f1, epi_bw1, self.fs);
        let epi2 = self.epilarynx2.tick_band(epi_in + 1.65 * epi1, epi_f2, epi_bw2, self.fs);
        let epi_raw = (epi1 - 0.84 * epi2) * epi_gain;

        // Антирезонанс грушевидных пазух (Piriform Sinus notch 4.25 kHz):
        let epi_mix = if is_squillo_mode {
            0.85 * epi_raw
        } else if is_overtone_mode {
            0.22 * epi_raw
        } else {
            0.55 * epi_raw
        };
        let raw_oral_col = self.piriform_notch.tick_sidebranch_notch(
            oral_modes + f1_skirt + epi_mix,
            4250.0 * tract_eff,
            190.0,
            self.fs,
        );

        // Бархатное демпфирование мягких влажных тканей вокального тракта (убирает любой синтетический ВЧ-зуд!):
        let velvet_fc = if is_squillo_mode {
            3450.0
        } else if is_overtone_mode {
            (self.f2_smooth * 3.10).clamp(2850.0, 3850.0)
        } else {
            2450.0
        };
        let a_velvet = 1.0 - (-TAU * velvet_fc / self.fs).exp();
        self.velvet_lp1 += a_velvet * (raw_oral_col - self.velvet_lp1);
        self.velvet_lp2 += a_velvet * (self.velvet_lp1 - self.velvet_lp2);
        let u_oral_col = 0.76 * self.velvet_lp2 + 0.24 * self.velvet_lp1;

        // Spherical head-baffle radiation at the lips (с сохранением полной басовой опоры):
        let p_lips = 0.42 * (u_oral_col - 0.82 * self.prev_rad) + 0.58 * u_oral_col;
        self.prev_rad = u_oral_col;

        let env = (self.seconds / 0.035).min(1.0);
        if !cfg.real_4point_body {
            let s = p_lips * 0.72 * env;
            return (s, s);
        }

        // --- AEROACOUSTIC BREATH MECHANISM B3: 3D Binaurally Decorrelated Nostril & Lip Boundary-Layer Eddies ---
        let (eddy_lip_l, eddy_lip_r, eddy_nose_turbulence) = if cfg.b3_binaural_airflow {
            let flow_vel = (0.42 * u_true + 0.30 * (1.0 - vent_gate) * u_true
                + if cfg.b2_tracheal_chink { 0.16 } else { 0.08 }
                + 0.48 * onset_puff
                + 0.70 * sigh
                + 0.80 * inhale)
                .clamp(0.0, 2.0);

            let f_ed1 = 1.0 - (-TAU * 1850.0 / self.fs).exp();
            let f_ed2 = 1.0 - (-TAU * 280.0 / self.fs).exp();
            self.eddy_l_lp1 += f_ed1 * (white - self.eddy_l_lp1);
            self.eddy_l_lp2 += f_ed2 * (self.eddy_l_lp1 - self.eddy_l_lp2);
            self.eddy_r_lp1 += f_ed1 * (white_r - self.eddy_r_lp1);
            self.eddy_r_lp2 += f_ed2 * (self.eddy_r_lp1 - self.eddy_r_lp2);

            let ed_l = (self.eddy_l_lp1 - 0.72 * self.eddy_l_lp2) * flow_vel;
            let ed_r = (self.eddy_r_lp1 - 0.72 * self.eddy_r_lp2) * flow_vel;
            let oral_env = 1.0 + 0.25 * mode_outs[0].clamp(-1.5, 1.5);
            let amt = cfg.turb_depth;
            (ed_l * 0.08 * oral_env * amt, ed_r * 0.08 * oral_env * amt, 0.55 * (ed_l + ed_r) * amt)
        } else {
            (0.0, 0.0, 0.0)
        };

        // 4. REAL 4-POINT ANATOMICAL BODY RADIATION IN 3D AIR (Zero Comb-Filtering on F1/F2):
        //    Radiator 1: Lips (0.0 ms direct + L/R lip boundary-layer eddies)
        //    Radiator 2: Nostrils & Paranasal Sinuses (tapped from upper pharynx `mode_outs[0]`, +0.19 ms = 8/10 samples)
        let nasal_in = 0.65 * mode_outs[0] + 0.35 * eddy_nose_turbulence + 0.35 * inhale_stream;
        let n_s1 = self.sinus_low.tick_band(nasal_in, 255.0 * tract_eff, 48.0, self.fs);
        let n_s2 = self.sinus_mid.tick_band(nasal_in + 0.65 * n_s1, 440.0 * tract_eff, 58.0, self.fs);
        let u_nose = self.nasal_zero.tick_sidebranch_notch(0.58 * n_s1 - 0.42 * n_s2, 1160.0 * tract_eff, 110.0, self.fs);

        //    Radiator 3: Neck & Thyroid Cartilage Wall (+0.25 ms = 11/13 samples, 134 Hz mode + tissue LP < 220 Hz)
        let neck_in = glottal_exc + 0.40 * sub_drive + 0.45 * f1_skirt;
        let neck_mode = self.neck_wall.tick_band(neck_in, 132.0 * tract_eff.sqrt(), 64.0, self.fs);
        let lp_neck = 1.0 - (-TAU * 210.0 / self.fs).exp();
        self.prev_nose += lp_neck * (neck_mode - self.prev_nose);
        let p_neck = 0.50 * neck_mode + 0.50 * self.prev_nose;

        //    Radiator 4: Sternum & Thoracic Cage (+0.75 ms = 34/39 samples, adaptive sub-bass mode + 168 Hz ribs)
        let chest_in = glottal_exc + 0.40 * sub_drive + 0.65 * sub_chest_wave + 0.40 * trach1;
        let stern_f = (74.0 * tract_eff.sqrt()).min(f0 * 1.02).max(46.0);
        let stern_bw = (46.0 * (stern_f / 74.0)).clamp(28.0, 52.0);
        let stern_mode = self.sternum_sub.tick_band(chest_in, stern_f, stern_bw, self.fs);
        let ribs_168 = self.chest_wall.tick_band(chest_in, 166.0 * tract_eff.sqrt(), 72.0, self.fs);
        let p_sternum = 0.62 * stern_mode + 0.38 * ribs_168;

        //    Radiator 5: Low-Frequency Torso & Chest Diffraction (< 260 Hz ONLY so it never comb-filters F1 at 435 Hz!)
        let torso_in = 0.55 * p_sternum + 0.45 * p_neck;
        let lp_torso = 1.0 - (-TAU * 260.0 / self.fs).exp();
        self.torso_lp += lp_torso * (torso_in - self.torso_lp);

        let bw_i = self.body_w;
        self.nose_buf[bw_i] = u_nose;
        self.neck_buf[bw_i] = p_neck;
        self.sternum_buf[bw_i] = p_sternum;
        self.torso_buf[bw_i] = self.torso_lp;
        self.body_w = (bw_i + 1) & 127;

        // Linear acoustic superposition in air at Left and Right ears (real anatomical time-of-flight delays):
        let nose_l = self.nose_buf[(bw_i + 128 - 8) & 127];
        let nose_r = self.nose_buf[(bw_i + 128 - 10) & 127];
        let neck_l = self.neck_buf[(bw_i + 128 - 11) & 127];
        let neck_r = self.neck_buf[(bw_i + 128 - 13) & 127];
        let stern_l = self.sternum_buf[(bw_i + 128 - 34) & 127];
        let stern_r = self.sternum_buf[(bw_i + 128 - 39) & 127];
        let torso_l = self.torso_buf[(bw_i + 128 - 52) & 127];
        let torso_r = self.torso_buf[(bw_i + 128 - 59) & 127];

        let air_l = (0.94 * p_lips + eddy_lip_l + 0.24 * nose_l + 0.30 * neck_l + 0.34 * stern_l + 0.22 * torso_l) * 0.66 * env;
        let air_r = (0.94 * p_lips + eddy_lip_r + 0.24 * nose_r + 0.30 * neck_r + 0.34 * stern_r + 0.22 * torso_r) * 0.66 * env;
        (air_l, air_r)
    }
}

/// Measure inter-pulse reflection & aeroacoustic breath fill ratio: ratio of RMS in the second half of the
/// glottal period (between closure snaps) to the full-period RMS.
fn interpulse_reflection_db(samples: &[f64], fs: f64, f0: f64) -> f64 {
    let slice = &samples[24000.min(samples.len())..samples.len().min(72000)];
    let period = (fs / f0).round() as usize;
    if slice.len() < period * 4 {
        return -40.0;
    }
    let mut tail_sq = 0.0;
    let mut peak_sq = 0.0;
    let mut tail_n = 0usize;
    let mut peak_n = 0usize;
    for chunk in slice.chunks_exact(period) {
        let max_idx = chunk
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        for (i, &x) in chunk.iter().enumerate() {
            let dist = (i + period - max_idx) % period;
            if dist < period / 4 {
                peak_sq += x * x;
                peak_n += 1;
            } else if dist > period / 2 && dist < (period * 7) / 8 {
                tail_sq += x * x;
                tail_n += 1;
            }
        }
    }
    let peak_rms = (peak_sq / peak_n.max(1) as f64).sqrt().max(1e-12);
    let tail_rms = (tail_sq / tail_n.max(1) as f64).sqrt().max(1e-12);
    20.0 * (tail_rms / peak_rms).log10()
}

fn run_low_pitch_experiments(low_dir: &Path) -> io::Result<()> {
    std::fs::create_dir_all(low_dir)?;
    let fs = 48000.0;
    let n = (2.8 * fs) as usize;
    let low_f0 = 73.42; // D2 (глубокий бас 73.4 Гц, субгармоника ложных складок 36.7 Гц D1)

    let render_cfg = |f0: f64, cfg: LowHypothesisConfig, space_amt: f64| -> Vec<(f64, f64)> {
        let mut v = CoupledBassVoice::new(fs, 0x13572468);
        if cfg.overtone_harmonic > 0.5 {
            v.f2_smooth = (f0 * cfg.overtone_harmonic.round()).clamp(480.0, 1650.0);
        }
        let mut body = StereoBody::new();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t_sec = i as f64 / fs;
            let mut step_cfg = cfg;
            if cfg.b3_binaural_airflow {
                let onset_adduct = (t_sec / 0.028).clamp(0.15, 1.0);
                let rem_sec = (n - i) as f64 / fs;
                let release_abduct = (rem_sec / 0.22).clamp(0.0, 1.0);
                step_cfg.voicing_gate = onset_adduct * release_abduct;
                if rem_sec < 0.24 {
                    step_cfg.sigh_drive = ((0.24 - rem_sec) / 0.06).min(1.0) * (rem_sec / 0.16).min(1.0);
                }
            }
            let (l, r) = v.step_stereo(f0, 0.0, 0.95, step_cfg);
            out.push(body.process_space(l, r, space_amt));
        }
        out
    };

    // Базовый модальный бас (4x 192 kHz Biomechanical Two-Mass ODE + True Cascade Lorentzian Tract):
    let b4_living = LowHypothesisConfig {
        baseline_h0: false,
        real_4point_body: true,
        vent_depth: 0.0,       // Чистые модальные связки без хрипа ложных складок
        b1_pulsed_vortex: true,
        b2_tracheal_chink: true,
        b3_binaural_airflow: true,
        voicing_gate: 1.0,
        inhale_drive: 0.0,
        sigh_drive: 0.0,
        breath_amt: 0.52,     // теплое физиологическое дыхание без белого шума
        turb_depth: 0.36,     // мягкое урчание струи, ноль шипения
        aberration_depth: 1.0, // живая физиология (AM легких + тремор F1/F2 + микро-асимметрия связок)
        overtone_harmonic: 0.0,
        overtone_ring_amt: 0.0,
    };

    // Конфигурация горлового баса Каргыраа (включен биомеханический контур ложных складок f0/2):
    let b4_kargyraa = LowHypothesisConfig {
        vent_depth: 0.72,
        ..b4_living
    };

    // 01: Чистый открытый модальный бас-профундо (точка отсчета, гласная /a/-/o/, без синтетики и без хрипа)
    let c_b4_base = render_cfg(low_f0, b4_living, 0.24);

    // 02: Оперный бас-профундо (Squillo 2.8-3.0 кГц за счет сближения F3/F4 и сужения надгортанника в каскаде Лоренца)
    let c_squillo = render_cfg(low_f0, LowHypothesisConfig { overtone_harmonic: 0.0, overtone_ring_amt: 1.0, ..b4_living }, 0.08);

    // 03: Каргыраа — 8-я гармоника (587 Гц / D5: купол языка настраивает F2 на октавный обертон баса D2)
    let c_h8_ring = render_cfg(low_f0, LowHypothesisConfig { overtone_harmonic: 8.0, overtone_ring_amt: 1.05, ..b4_kargyraa }, 0.08);

    // 04: Каргыраа — 10-я гармоника (734 Гц / F#5: F2 тракта на мажорной терции в теле баса D2)
    let c_h10_ring = render_cfg(low_f0, LowHypothesisConfig { overtone_harmonic: 10.0, overtone_ring_amt: 1.10, ..b4_kargyraa }, 0.08);

    // 05: Каргыраа — 12-я гармоника (881 Гц / A5: классический квинтовый обертон F2 в едином тракте)
    let c_h12_ring = render_cfg(low_f0, LowHypothesisConfig { overtone_harmonic: 12.0, overtone_ring_amt: 1.15, ..b4_kargyraa }, 0.08);

    // 06: Каргыраа/Хоомей — 16-я гармоника (1175 Гц / D6: высокая фокусировка спинки языка F2 у твердого нёба)
    let c_h16_ring = render_cfg(low_f0, LowHypothesisConfig { overtone_harmonic: 16.0, overtone_ring_amt: 1.20, ..b4_kargyraa }, 0.08);

    // 07: Сверхнизкий A1 (55.00 Гц, субгармоника A0 27.5 Гц) с формантой F2 на 12-й гармонике (660 Гц / E5)
    let c_a1_ring = render_cfg(55.00, LowHypothesisConfig { overtone_harmonic: 12.0, overtone_ring_amt: 1.15, ..b4_kargyraa }, 0.08);

    // 08: Глубокий C2 (65.41 Гц, субгармоника C1 32.7 Гц) с формантой F2 на 10-й гармонике (654 Гц / E5)
    let c_c2_ring = render_cfg(65.41, LowHypothesisConfig { overtone_harmonic: 10.0, overtone_ring_amt: 1.10, ..b4_kargyraa }, 0.08);

    // 09: Живая полифоническая фраза (A1 -> C2 -> D2 -> E2 -> G2 -> C2):
    //     бас идет по фундаментальным ступеням, а язык плавно перестраивает F2 по обертонной мелодии!
    let n_phrase = (5.8 * fs) as usize;
    let mut c_phrase = Vec::with_capacity(n_phrase);
    {
        let mut v = CoupledBassVoice::new(fs, 0x13572468);
        v.f2_smooth = 55.00 * 12.0;
        let mut body = StereoBody::new();
        let mut cur_f0 = 55.00;
        for i in 0..n_phrase {
            let t = i as f64 / fs;
            let (target_f0, harm) = if t < 1.05 {
                (55.00, 12.0) // A1 + E5 (660 Hz)
            } else if t < 1.95 {
                (65.41, 10.0) // C2 + E5 (654 Hz) -> плавный переход на 12-ю (785 Hz)
            } else if t < 2.85 {
                (73.42, 12.0) // D2 + A5 (881 Hz)
            } else if t < 3.75 {
                (82.41, 9.0)  // E2 + F#5 (742 Hz)
            } else if t < 4.55 {
                (98.00, 8.0)  // G2 + G5 (784 Hz)
            } else {
                (65.41, 10.0) // C2 + E5 (654 Hz)
            };
            cur_f0 += 0.0011 * (target_f0 - cur_f0);
            let mut cfg = LowHypothesisConfig {
                overtone_harmonic: harm,
                overtone_ring_amt: 0.88,
                ..b4_kargyraa
            };
            cfg.voicing_gate = (t / 0.028).clamp(0.15, 1.0);
            if t > 5.35 {
                let rel = ((t - 5.35) / 0.45).min(1.0);
                cfg.voicing_gate = (1.0 - rel * 2.3).max(0.0);
                cfg.sigh_drive = (PI * rel).sin().powf(0.75) * 0.78;
            }
            let (l, r) = v.step_stereo(cur_f0, 0.0, 0.95, cfg);
            c_phrase.push(body.process_space(l, r, 0.24));
        }
    }

    let target = 0.14;
    let experiments: Vec<(Experiment, f64)> = vec![
        (Experiment {
            name: "01-h-natural-bass-open-73hz.wav",
            desc: "Живой открытый бас D2 (73.4 Гц): биологические связки LF + многоуровневые аберрации (точка отсчета)",
            frames: normalize_rms(c_b4_base, target),
        }, low_f0),
        (Experiment {
            name: "02-h-single-tract-operatic-squillo-2800hz.wav",
            desc: "Оперный бас-профундо (73.4 Гц): певческая форманта Сундберга (сближение F3/F4 2.8 кГц в едином тракте)",
            frames: normalize_rms(c_squillo, target),
        }, low_f0),
        (Experiment {
            name: "03-h-single-tract-kargyraa-h8-587hz.wav",
            desc: "Каргыраа (единый тракт): язык фокусирует F2 на 8-й гармонике (587 Гц / D5 над басом 73.4 Гц)",
            frames: normalize_rms(c_h8_ring, target),
        }, low_f0),
        (Experiment {
            name: "04-h-single-tract-kargyraa-h10-734hz.wav",
            desc: "Каргыраа (единый тракт): язык фокусирует F2 на 10-й гармонике (734 Гц / F#5 над басом 73.4 Гц)",
            frames: normalize_rms(c_h10_ring, target),
        }, low_f0),
        (Experiment {
            name: "05-h-single-tract-kargyraa-h12-881hz.wav",
            desc: "Каргыраа (единый тракт): язык фокусирует F2 на 12-й гармонике (881 Гц / A5 над басом 73.4 Гц)",
            frames: normalize_rms(c_h12_ring, target),
        }, low_f0),
        (Experiment {
            name: "06-h-single-tract-kargyraa-h16-1175hz.wav",
            desc: "Каргыраа/Хоомей (единый тракт): язык фокусирует F2 на 16-й гармонике (1175 Гц / D6 над басом 73.4 Гц)",
            frames: normalize_rms(c_h16_ring, target),
        }, low_f0),
        (Experiment {
            name: "07-h-ultra-low-a1-55hz-kargyraa-h12.wav",
            desc: "Сверхнизкий бас A1 (55 Гц / субгармоника 27.5 Гц) + F2 тракта на 12-й гармонике (660 Гц / E5)",
            frames: normalize_rms(c_a1_ring, target),
        }, 55.00),
        (Experiment {
            name: "08-h-deep-c2-65hz-kargyraa-h10.wav",
            desc: "Глубокий бас C2 (65.4 Гц / субгармоника 32.7 Гц) + F2 тракта на 10-й гармонике (654 Гц / E5)",
            frames: normalize_rms(c_c2_ring, target),
        }, 65.41),
        (Experiment {
            name: "09-h-legato-phrase-single-tract-polyphony.wav",
            desc: "Живая легато-фраза A1-C2-D2-E2-G2-C2: плавное скольжение языка F2 по гармоникам в едином тракте!",
            frames: normalize_rms(c_phrase, target),
        }, 73.42),
    ];

    let mut seq = Vec::new();
    let gap = vec![(0.0, 0.0); 9600];
    for (exp, _) in &experiments[..6] {
        let take = exp.frames.len().min((2.4 * fs) as usize);
        seq.extend_from_slice(&exp.frames[..take]);
        seq.extend_from_slice(&gap);
    }

    let mut pitch_seq = Vec::new();
    for idx in [6, 7, 4, 5] {
        let exp = &experiments[idx].0;
        let take = exp.frames.len().min((2.4 * fs) as usize);
        pitch_seq.extend_from_slice(&exp.frames[..take]);
        pitch_seq.extend_from_slice(&gap);
    }

    let mut report = String::from(
        "Серия H: Абсолютный реализм — Единый вокальный тракт (F2/F3 без отдельного свистка) + Биологические связки LF.\r\n\
         RMS = -17 dBFS. Полная природная монолитность: обертон рождается самой формантой гласной, связки дышат объемом и тембром.\r\n\
         ==========================================================================================================\r\n\
         Файл                                            |  RMS dBFS |  Пик  | Бас f0/2f0 | F1/F2 Тело | Звон 2.8кГц | Хвост\r\n\
         ------------------------------------------------|-----------|-------|------------|------------|-------------|--------\r\n",
    );

    println!("\n=== СЕРИЯ H: АБСОЛЮТНЫЙ РЕАЛИЗМ (ЕДИНЫЙ ВОКАЛЬНЫЙ ТРАКТ + БИОЛОГИЧЕСКИЕ LF-СВЯЗКИ) ===");
    if let Some((exp0, _)) = experiments.first() {
        let compat_dir = Path::new("renders/voice-low-experiments");
        std::fs::create_dir_all(compat_dir)?;
        write_stereo_pcm(
            &compat_dir.join("05-b4-master-living-breath-throat-bass-73hz.wav"),
            &exp0.frames,
            1.0,
        )?;
    }
    for (exp, f0) in &experiments {
        write_stereo_pcm(&low_dir.join(exp.name), &exp.frames, 1.0)?;
        let mono: Vec<f64> = exp.frames.iter().map(|&(l, r)| 0.5 * (l + r)).collect();
        let mid = &exp.frames[12000.min(exp.frames.len())..exp.frames.len().saturating_sub(12000)];
        let rms = (mid.iter().map(|&(l, r)| 0.5 * (l * l + r * r)).sum::<f64>() / mid.len().max(1) as f64).sqrt();
        let rms_db = 20.0 * rms.max(1e-12).log10();
        let peak = exp.frames.iter().fold(0.0_f64, |p, &(l, r)| p.max(l.abs()).max(r.abs()));
        let bass = band_db(&mono, fs, *f0).max(band_db(&mono, fs, 2.0 * f0));
        let f1 = [513.94, 587.36, 654.10, 660.00, 734.20, 881.04, 1174.72]
            .into_iter()
            .map(|hz| band_db(&mono, fs, hz))
            .fold(-120.0_f64, f64::max);
        let ring = [2646.0, 2716.5, 2790.0, 2863.4, 2936.8]
            .into_iter()
            .map(|hz| band_db(&mono, fs, hz))
            .fold(-120.0_f64, f64::max);
        let tail_db = interpulse_reflection_db(&mono, fs, *f0);
        let line = format!(
            "{name:<47} | {rms_db:+8.1}  | {peak:.3} | {bass:+7.1} dB | {f1:+7.1} dB | {ring:+8.1} dB | {tail_db:+5.1} dB\r\n   -> {desc}\r\n",
            name = exp.name,
            desc = exp.desc,
        );
        print!("{line}");
        report.push_str(&line);
    }
    write_stereo_pcm(&low_dir.join("10-h-ab-single-tract-comparison-73hz.wav"), &seq, 1.0)?;
    write_stereo_pcm(&low_dir.join("11-h-ab-pitch-ladder-55-98hz.wav"), &pitch_seq, 1.0)?;
    std::fs::write(low_dir.join("H-SERIES-METRICS.txt"), &report)?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "renders/voice-listen".into());
    std::fs::create_dir_all(&dir)?;
    let dir = Path::new(&dir);
    let dry = VoiceParams { breath: 0.0, ..VoiceParams::default() };
    let clip = |extra: VoiceParams, hz: f64| render(2.5, hz, extra);
    let mut files: Vec<(&str, Vec<f64>)> = vec![
        ("01-modal-140.wav", clip(dry, 140.0)),
        ("02-fry.wav", clip(VoiceParams { fry: 1.0, ..dry }, 140.0)),
        ("03-false-folds.wav", clip(VoiceParams { folds: 1.0, ..dry }, 140.0)),
        ("04-plain-200.wav", clip(dry, 200.0)),
        ("05-kargyraa-200.wav", clip(VoiceParams { kargyraa: 1.0, ..dry }, 200.0)),
        ("05b-kargyraa-600.wav", clip(VoiceParams { kargyraa: 1.0, ..dry }, 600.0)),
        ("06-nasal.wav", clip(VoiceParams { nasality: 1.0, ..dry }, 140.0)),
        ("07-head-register.wav", clip(VoiceParams { register: 1.0, ..dry }, 140.0)),
        ("08-consonant.wav", clip(VoiceParams { consonant: 1.0, ..dry }, 140.0)),
        ("09-whisper.wav", clip(VoiceParams { whisper: 1.0, ..dry }, 140.0)),
    ];
    let mut sequence = Vec::new();
    let gap = vec![0.0; 7200];
    for (_, samples) in &files {
        sequence.extend_from_slice(&samples[..(1.6 * 48000.0) as usize]);
        sequence.extend_from_slice(&gap);
    }
    files.push(("10-sequence.wav", sequence));
    let stereo_files: Vec<(&str, Vec<(f64, f64)>)> = files
        .into_iter()
        .map(|(name, samples)| {
            let mut body = StereoBody::new();
            let frames = samples
                .into_iter()
                .map(|x| body.process_space(x, x, 0.24))
                .collect();
            (name, frames)
        })
        .collect();
    let peak = stereo_files
        .iter()
        .flat_map(|(_, frames)| frames.iter().map(|&(l, r)| l.abs().max(r.abs())))
        .fold(0.0_f64, f64::max);
    let gain = if peak > 1e-9 { 0.7 / peak } else { 1.0 };
    for (name, frames) in &stereo_files {
        write_stereo_pcm(&dir.join(name), frames, gain)?;
    }
    let note = "\
01  modal, 140 Гц. Источник Liljencrants–Fant, напряжённость 0.78, короче фаза возврата\r\n\
02  fry = 1\r\n\
03  false folds = 1\r\n\
04  чистые 200 Гц, пара к каргыраа\r\n\
05  kargyraa = 1 на 200 Гц, дрон около 67 Гц, нота — третья частичная\r\n\
05b kargyraa = 1 на 600 Гц, тот же дрон, нота — девятая частичная\r\n\
06  nasality = 1\r\n\
07  register = 1\r\n\
08  consonant = 1, шипение держится\r\n\
09  whisper = 1, файл тихий\r\n\
10  те же куски по 1.6 с\r\n\
Один уровень, пик 0.7. Для прослушивания, не замер.\r\n";
    std::fs::write(dir.join("LISTEN.txt"), note)?;
    println!("gain {gain:.2} from peak {peak:.4}");

    run_experiments(Path::new("renders/voice-experiments"))?;
    run_low_pitch_experiments(Path::new("renders/voice-breath-b4"))?;
    Ok(())
}
