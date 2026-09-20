//! Офлайн-проигрыватель: образ инструмента плюс последовательность нот.
//!
//! Идёт ровно тем же путём, что и плагин — выбор струны, прижим по Шелленгу,
//! разгон и снятие смычка, — но без хоста. Нужен, чтобы слушать результат и
//! чтобы сверять полную цепочку.
//!
//! ```text
//! play image=contrabass.orchimg out=phrase.f64 notes=28,33,38,43 dur=1.2
//! ```

use std::collections::HashMap;
use std::io::Write;

use orch_core::performer::{choose_string, midi_to_hz, schelleng_force, BowRide};
use orch_core::{Instrument, InstrumentImage, Rosin, StringGesture, OUTPUT_SCALE};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| a.split_once('=').map(|(k, v)| (k.into(), v.into())))
        .collect();

    let get = |k: &str, d: f64| -> f64 { args.get(k).and_then(|v| v.parse().ok()).unwrap_or(d) };

    let image_path = args
        .get("image")
        .cloned()
        .unwrap_or_else(|| "instruments/contrabass.orchimg".into());
    let img = InstrumentImage::from_file(&image_path)?;
    let fs = img.fs;

    let notes: Vec<u8> = args
        .get("notes")
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![28, 33, 38, 43]);

    let dur = get("dur", 1.4);
    let beta = get("beta", 0.09);
    let speed = get("speed", 0.05);
    let press = get("press", 1.0);
    let attack = get("attack", 0.03);
    let release = get("release", 0.10);
    let tail = get("tail", 0.8);

    let mut inst = Instrument::from_image(&img, Rosin::default())?;
    let n_strings = inst.n_strings();
    let open: Vec<f64> = img.strings.iter().map(|s| s.f0).collect();

    let mut rides = vec![BowRide::new(fs, attack, release); n_strings];
    let mut gestures = vec![StringGesture::default(); n_strings];

    let per_note = (dur * fs) as usize;
    let total = per_note * notes.len() + (tail * fs) as usize;
    let mut out = vec![0.0f64; total];

    let mut cursor = 0usize;
    for (k, &note) in notes.iter().enumerate() {
        let pitch = midi_to_hz(note);
        let f = choose_string(&open, pitch);
        inst.set_string_frequency(f.string, f.pitch)?;
        inst.set_string_position(f.string, beta);

        let z = inst.string_impedance(f.string);
        // Смычок ведут то вниз, то вверх — как в настоящей фразе.
        let direction = if k % 2 == 0 { 1.0 } else { -1.0 };
        rides[f.string].start(schelleng_force(z, speed, beta) * press, speed * direction);

        // Нота звучит почти всю долю, последние 15 % — снятие смычка.
        let hold = (per_note as f64 * 0.85) as usize;
        for i in 0..per_note {
            if i == hold {
                rides[f.string].stop();
            }
            for (g, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
                *g = ride.tick();
            }
            out[cursor + i] = inst.tick(&gestures);
        }
        cursor += per_note;
    }

    // Хвост: смычок снят, звучит только корпус и симпатика открытых струн.
    for ride in rides.iter_mut() {
        ride.stop();
    }
    while cursor < total {
        for (g, ride) in gestures.iter_mut().zip(rides.iter_mut()) {
            *g = ride.tick();
        }
        out[cursor] = inst.tick(&gestures);
        cursor += 1;
    }

    // Нормировать по буферу нельзя: громкость стала бы зависеть от того, что
    // именно отрендерили, и рендер перестал бы отвечать на вопрос «а не рвёт ли».
    // Поэтому тот же перевод в полную шкалу, что и в плагине.
    let peak = out.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    out.iter_mut().for_each(|v| *v *= OUTPUT_SCALE);
    let fs_peak = peak * OUTPUT_SCALE;

    let out_path = args
        .get("out")
        .cloned()
        .unwrap_or_else(|| "phrase.f64".into());
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out_path)?);
    for v in &out {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()?;

    eprintln!(
        "{out_path}: {:.1} с, {} нот, пик {:.3} Па -> {:.3} полной шкалы ({:+.1} dBFS){}",
        total as f64 / fs,
        notes.len(),
        peak,
        fs_peak,
        20.0 * fs_peak.max(1e-12).log10(),
        if fs_peak > 1.0 {
            "  ПЕРЕГРУЗ"
        } else {
            ""
        }
    );
    Ok(())
}
