//! Рендерер партитуры в WAV с физической моделью les.orchestra.
//!
//! Использование:
//!   cargo run --release --bin render_score -- image=instruments/cello.orchimg score=renders/cello_score.txt out=renders/cello.wav technique=arco

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

use orch_core::performer::{choose_free_string, force_in_band, midi_to_hz, BowRide};
use orch_core::{Instrument, InstrumentImage, Rosin, StringGesture, OUTPUT_SCALE};

const DAMP_FULL: f64 = 0.85;

#[derive(Clone, Copy, Debug)]
struct Damper {
    level: f64,
    target: f64,
    attack: f64,
    release: f64,
}

impl Damper {
    fn new(attack: f64, release: f64) -> Self {
        Self {
            level: 0.0,
            target: 0.0,
            attack,
            release,
        }
    }
    fn press(&mut self) {
        self.target = DAMP_FULL;
    }
    fn lift(&mut self) {
        self.target = 0.0;
    }
    fn slap(&mut self) {
        self.level = DAMP_FULL;
    }
    fn tick(&mut self, fs: f64) -> f64 {
        let span = if self.target > self.level {
            self.release
        } else {
            self.attack
        };
        let step = DAMP_FULL / (span * fs);
        if self.level < self.target {
            self.level = (self.level + step).min(self.target);
        } else if self.level > self.target {
            self.level = (self.level - step).max(self.target);
        }
        self.level
    }
}

#[derive(Clone, Debug)]
struct Note {
    start: f64,
    dur: f64,
    midi: u8,
    vel: f64,
}

fn write_wav_float(path: &Path, samples: &[f32], channels: u16, fs: u32) -> io::Result<()> {
    let mut f = File::create(path)?;
    let bytes = (samples.len() * 4) as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(bytes + 36).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&3u16.to_le_bytes())?; // IEEE Float
    f.write_all(&channels.to_le_bytes())?;
    f.write_all(&fs.to_le_bytes())?;
    f.write_all(&(fs * channels as u32 * 4).to_le_bytes())?;
    f.write_all(&(channels * 4).to_le_bytes())?;
    f.write_all(&32u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&bytes.to_le_bytes())?;
    for &x in samples {
        f.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| a.split_once('=').map(|(k, v)| (k.into(), v.into())))
        .collect();

    let get = |k: &str, d: f64| -> f64 {
        args.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    };

    let image_path = args
        .get("image")
        .cloned()
        .unwrap_or_else(|| "instruments/cello.orchimg".into());
    let score_path = args
        .get("score")
        .cloned()
        .unwrap_or_else(|| "renders/cello_score.txt".into());
    let out_path = args
        .get("out")
        .cloned()
        .unwrap_or_else(|| "renders/cello.wav".into());
    let technique = args
        .get("technique")
        .map(|s| s.as_str())
        .unwrap_or("arco");

    let beta = get("beta", 0.065); // sul ponticello bite
    let speed = get("speed", 0.16);
    let press = get("press", 0.55);
    let attack = get("attack", 0.020);
    let release = get("release", 0.060);
    let rosin_grip = get("rosin_grip", 0.95);
    let rosin_slip = get("rosin_slip", 0.28);
    let rosin_knee = get("rosin_knee", 0.020);
    let body_damping = get("body_damping", 0.90);
    let gain_db = get("gain", 3.0);
    let gain = 10.0f64.powf(gain_db / 20.0);

    let img = InstrumentImage::from_file(&image_path)?;
    let fs = img.fs;

    let rosin = Rosin {
        mu_s: rosin_grip,
        mu_d: rosin_slip,
        v0: rosin_knee,
    };

    let mut inst = Instrument::from_image(&img, rosin)?;
    inst.set_body_damping(body_damping);
    let n_strings = inst.n_strings();
    let open_pitches: Vec<f64> = img.strings.iter().map(|s| s.f0).collect();

    // Читаем партитуру
    let file = File::open(&score_path)?;
    let mut notes = Vec::new();
    let mut max_end = 0.0f64;
    for line in BufReader::new(file).lines() {
        let line = line?;
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            continue;
        }
        let start: f64 = parts[0].parse()?;
        let dur: f64 = parts[1].parse()?;
        let midi: u8 = parts[2].parse()?;
        let vel: f64 = parts[3].parse()?;
        max_end = max_end.max(start + dur);
        notes.push(Note {
            start,
            dur,
            midi,
            vel,
        });
    }

    notes.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());

    let total_samples = ((max_end + 1.2) * fs) as usize;
    let mut out_buffer = vec![0.0f32; total_samples * 2];

    let mut rides = vec![BowRide::new(fs, attack, release); n_strings];
    let mut gestures = vec![StringGesture::default(); n_strings];
    let mut dampers = vec![Damper::new(attack, release); n_strings];
    let mut held: Vec<Option<usize>> = vec![None; n_strings]; // note index
    let mut held_pitch = vec![0.0f64; n_strings];
    let mut held_elapsed = vec![0.0f64; n_strings];
    let mut bow_dir = 1.0f64;

    // 3D multi-band stereo body/room stage (near-field plate dipole + 18..62 ms early reflections).
    const STEREO_LEN: usize = 4096;
    const STEREO_MASK: usize = STEREO_LEN - 1;
    let mut st_buf = vec![0.0f64; STEREO_LEN];
    let mut st_idx: usize = 0;
    let st_taps: [usize; 6] = [0.00032, 0.00115, 0.0187, 0.0293, 0.0439, 0.0617]
        .map(|s| ((s * fs).round() as usize).clamp(1, STEREO_MASK));
    let w0_bp = 2.0 * std::f64::consts::PI * 340.0 / fs;
    let alpha_bp = w0_bp.sin() / (2.0 * 0.85);
    let a0_bp = 1.0 + alpha_bp;
    let b0_bp = alpha_bp / a0_bp;
    let b2_bp = -alpha_bp / a0_bp;
    let a1_bp = -2.0 * w0_bp.cos() / a0_bp;
    let a2_bp = (1.0 - alpha_bp) / a0_bp;
    let (mut bp_x1, mut bp_x2, mut bp_y1, mut bp_y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let lp_coeff = |fc: f64| -> f64 {
        let dt = 1.0 / fs;
        let rc = 1.0 / (2.0 * std::f64::consts::PI * fc.min(0.42 * fs));
        dt / (rc + dt)
    };
    let (lp_mid_a, lp_low_a, lp_air_a) = (lp_coeff(4200.0), lp_coeff(240.0), lp_coeff(5600.0));
    let (mut lp_mid_s, mut lp_low_s, mut lp_air_s) = (0.0f64, 0.0f64, 0.0f64);

    let mut note_cursor = 0usize;

    for s in 0..total_samples {
        let t = s as f64 / fs;

        // Note offs
        for i in 0..n_strings {
            if let Some(n_idx) = held[i] {
                let n = &notes[n_idx];
                if t >= n.start + n.dur {
                    held[i] = None;
                    rides[i].stop();
                    inst.cancel_pluck(i);
                    dampers[i].press();
                }
            }
        }

        // Note ons
        while note_cursor < notes.len() && t >= notes[note_cursor].start {
            let n = &notes[note_cursor];
            let pitch = midi_to_hz(n.midi);

            let mut busy = [false; 128];
            for (dst, h) in busy.iter_mut().zip(&held) {
                *dst = h.is_some();
            }
            let fingering = choose_free_string(&open_pitches, pitch, &busy);
            let string_idx = fingering.string;

            if held[string_idx].is_some() {
                dampers[string_idx].slap();
            }

            if inst.set_string_frequency(string_idx, fingering.pitch).is_ok() {
                dampers[string_idx].lift();
                inst.set_string_position(string_idx, beta);

                if technique == "pizz" {
                    inst.pluck(string_idx, beta, (n.vel / 127.0).clamp(0.1, 1.0));
                } else {
                    bow_dir = -bow_dir;
                    let z = inst.string_impedance(string_idx);
                    let force = force_in_band(z, speed, beta, press);
                    rides[string_idx].start(force, speed * bow_dir);
                }
                held[string_idx] = Some(note_cursor);
                held_pitch[string_idx] = fingering.pitch;
                held_elapsed[string_idx] = 0.0;
            }
            note_cursor += 1;
        }

        let t_sec = (s as f64) / fs;
        let dt_sec = 1.0 / fs;
        for (i, (g, ride)) in gestures.iter_mut().zip(rides.iter_mut()).enumerate() {
            *g = ride.tick();
            if held[i].is_some() && held_pitch[i] > 0.0 {
                held_elapsed[i] += dt_sec;
                let nt = held_elapsed[i];
                let vib_env = ((nt - 0.06) / 0.14).clamp(0.0, 1.0);
                let vib_rate = 5.45 + 0.35 * (2.0 * std::f64::consts::PI * 0.41 * t_sec).sin();
                let vib_cents = 14.0 * vib_env
                    * (2.0 * std::f64::consts::PI * vib_rate * nt + (i as f64) * 1.1).sin()
                    + 2.4 * (2.0 * std::f64::consts::PI * 0.68 * t_sec + (i as f64) * 0.9).sin()
                    + 1.0 * (2.0 * std::f64::consts::PI * 8.9 * t_sec).sin();
                let _ = inst.set_string_frequency(i, held_pitch[i] * (vib_cents / 1200.0).exp2());

                if technique != "pizz" && g.force > 0.0 {
                    let beta_mod = (beta
                        * (1.0 + 0.065 * (2.0 * std::f64::consts::PI * 0.58 * t_sec + (i as f64) * 0.7).sin()))
                        .clamp(0.02, 0.35);
                    inst.set_string_position(i, beta_mod);

                    let breath = 1.0
                        + 0.11 * (2.0 * std::f64::consts::PI * 0.85 * t_sec + (i as f64) * 0.5).sin()
                        + 0.045 * (2.0 * std::f64::consts::PI * 2.15 * t_sec).sin()
                        + 0.018 * (2.0 * std::f64::consts::PI * 6.3 * t_sec).sin();
                    let arch = 0.90 + 0.18 * (nt * 2.8).min(std::f64::consts::PI).sin();
                    g.force *= (breath * arch).clamp(0.76, 1.32);
                    g.velocity *= 1.0
                        + 0.075 * (2.0 * std::f64::consts::PI * 0.85 * t_sec + 0.4).sin()
                        + 0.025 * (2.0 * std::f64::consts::PI * 3.1 * t_sec).sin();
                }
            }
        }
        for (i, damper) in dampers.iter_mut().enumerate() {
            let level = damper.tick(fs);
            inst.set_string_damper(i, level);
        }

        let mid = inst.tick(&gestures) * OUTPUT_SCALE * gain;
        st_buf[st_idx] = mid;
        let tap = |d: usize| st_buf[(st_idx + STEREO_LEN - d) & STEREO_MASK];
        let near0 = tap(st_taps[0]);
        let near1 = tap(st_taps[1]);
        let er0 = tap(st_taps[2]);
        let er1 = tap(st_taps[3]);
        let er2 = tap(st_taps[4]);
        let er3 = tap(st_taps[5]);
        st_idx = (st_idx + 1) & STEREO_MASK;

        let bp = b0_bp * near0 + b2_bp * bp_x2 - a1_bp * bp_y1 - a2_bp * bp_y2;
        bp_x2 = bp_x1;
        bp_x1 = near0;
        bp_y2 = bp_y1;
        bp_y1 = bp;
        lp_mid_s += lp_mid_a * (bp - lp_mid_s);
        lp_low_s += lp_low_a * ((near0 - near1) - lp_low_s);
        let early_raw = 0.44 * er0 - 0.36 * er1 + 0.30 * er2 - 0.24 * er3;
        lp_air_s += lp_air_a * (early_raw - lp_air_s);

        let side = (lp_mid_s * 0.36 + lp_low_s * 0.30 + lp_air_s * 0.46) * 0.90;
        out_buffer[2 * s] = (mid + side).clamp(-1.0, 1.0) as f32;
        out_buffer[2 * s + 1] = (mid - side).clamp(-1.0, 1.0) as f32;
    }

    write_wav_float(Path::new(&out_path), &out_buffer, 2, fs as u32)?;
    let peak = out_buffer.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    println!(
        "Rendered {out_path}: {:.2} s, {} notes, peak {:.3} ({:+.1} dBFS)",
        total_samples as f64 / fs,
        notes.len(),
        peak,
        20.0 * (peak as f64).max(1e-12).log10()
    );

    Ok(())
}
