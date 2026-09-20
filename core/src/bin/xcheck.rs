//! Сверочный рендер: Rust-ядро пишет сырые f64 LE, а `lab/tests/test_xcheck.py`
//! сравнивает их с эталоном на Python отсчёт в отсчёт.
//!
//! Это и есть проверка порта. Пока два вывода совпадают, формулы можно менять
//! в лаборатории, а ядро подтягивать следом, не гадая, где разошлось.
//!
//! Вызов: `xcheck out=path.f64 mode=pluck seconds=2 mu=0.0401 ...`

use std::collections::HashMap;
use std::io::Write;

use orch_core::waveguide::{BowState, BowedWaveguide, Bridge, TorsionalLine};
use orch_core::{ModalString, Rosin, StringSpec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| {
            a.split_once('=')
                .map(|(k, v)| (k.to_string(), v.to_string()))
        })
        .collect();

    let get = |k: &str, default: f64| -> f64 {
        args.get(k).and_then(|v| v.parse().ok()).unwrap_or(default)
    };

    let spec = StringSpec {
        tuning_hz: get("tuning", 41.2),
        mu: get("mu", 0.0401),
        tension: get("tension", 300.0),
        ei: get("ei", 1.9e-3),
        damp_air: get("damp_air", 0.28),
        damp_int: get("damp_int", 2.8e-5),
        length: get("length", 1.05),
    };

    let fs = get("fs", 48000.0);
    let f_max = get("f_max", 10000.0);
    let max_modes = get("max_modes", 256.0) as usize;
    let seconds = get("seconds", 2.0);
    let mode = args.get("mode").map(String::as_str).unwrap_or("pluck");

    let mut s = ModalString::new(spec, fs, f_max, max_modes)?;
    s.pluck(
        get("beta", 0.12),
        get("width", 0.018),
        get("nail", 0.0),
        1.0,
    );

    let n = (seconds * fs) as usize;
    let mut buf = vec![0.0f64; n];

    if mode == "instrument" {
        let path = args
            .get("image")
            .ok_or("режиму instrument нужен image=<файл>")?;
        let img = orch_core::InstrumentImage::from_file(path)?;
        let rosin = Rosin {
            mu_s: get("mu_s", 0.85),
            mu_d: get("mu_d", 0.28),
            v0: get("v0", 0.02),
        };
        let mut inst = orch_core::Instrument::from_image_at_with_hair(
            &img,
            img.fs,
            rosin,
            get("hair_width", 0.0),
        )?;

        let bowed = get("string", 0.0) as usize;
        let mut gestures = vec![orch_core::StringGesture::default(); img.strings.len()];
        gestures[bowed] = orch_core::StringGesture {
            force: get("bow_force", 1.6),
            velocity: get("bow_velocity", 0.05),
        };

        let n = (seconds * img.fs) as usize;
        let mut buf = vec![0.0f64; n];
        inst.process(&mut buf, &gestures);

        let out_path = args
            .get("out")
            .cloned()
            .unwrap_or_else(|| "xcheck.f64".into());
        let mut f = std::io::BufWriter::new(std::fs::File::create(&out_path)?);
        for v in &buf {
            f.write_all(&v.to_le_bytes())?;
        }
        f.flush()?;
        eprintln!("{out_path}: {n} отсчётов, струн {}", img.strings.len());
        return Ok(());
    }

    if mode == "taps" {
        let taps = orch_core::design_loop_loss(
            fs,
            spec.f0(),
            spec.damp_air,
            spec.damp_int,
            if get("q_floor", 0.0) > 0.0 {
                Some(get("q_floor", 0.0))
            } else {
                None
            },
            get("numtaps", 65.0) as usize,
        )?;
        let path = args
            .get("out")
            .cloned()
            .unwrap_or_else(|| "taps.f64".into());
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
        for v in &taps {
            f.write_all(&v.to_le_bytes())?;
        }
        f.flush()?;
        eprintln!("{path}: {} коэффициентов", taps.len());
        return Ok(());
    }

    if mode == "bow" {
        // Коэффициенты фильтра потерь приходят из компилятора (lab), чтобы
        // сверка проверяла ИМЕННО волновод и решатель трения, а не совпадение
        // двух независимых реализаций проектирования КИХ.
        let taps_path = args.get("taps").ok_or("режиму bow нужен taps=<файл>")?;
        let raw = std::fs::read(taps_path)?;
        let taps: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();

        let z = (spec.tension * spec.mu).sqrt();
        let torsion = if get("torsion_f0", 0.0) > 0.0 {
            Some(TorsionalLine::new(
                fs,
                get("torsion_f0", 200.0),
                get("torsion_z", 8.0),
                get("torsion_q", 100.0),
                get("beta", 0.0909),
            ))
        } else {
            None
        };

        let mut wg = BowedWaveguide::new(fs, spec.f0(), z, get("beta", 0.0909), &taps, torsion)?;
        wg.set_hair_width(
            get("hair_width", 0.0),
            (spec.tension / spec.mu).sqrt(),
        );
        let rosin = Rosin {
            mu_s: get("mu_s", 0.85),
            mu_d: get("mu_d", 0.28),
            v0: get("v0", 0.02),
        };
        let bridge = Bridge {
            admittance: get("bridge_y", 0.0),
        };
        let bow = BowState {
            force: get("bow_force", 4.0),
            velocity: get("bow_velocity", 0.05),
        };

        for slot in buf.iter_mut() {
            let (f_bridge, _) = wg.tick(bow, &rosin, &bridge, 0.0);
            *slot = f_bridge;
        }

        let path = args
            .get("out")
            .cloned()
            .unwrap_or_else(|| "xcheck.f64".into());
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
        for v in &buf {
            f.write_all(&v.to_le_bytes())?;
        }
        f.flush()?;
        eprintln!(
            "{path}: {n} отсчётов, смычок, len_a={:.3} len_b={:.3}",
            wg.len_a(),
            wg.len_b()
        );
        return Ok(());
    }

    match mode {
        "glide" => s.render_glide_into(
            &mut buf,
            get("glide_to", spec.f0() * 2.0),
            get("block", 8.0) as usize,
        ),
        _ => s.render_into(&mut buf),
    }

    let path = args
        .get("out")
        .cloned()
        .unwrap_or_else(|| "xcheck.f64".into());
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    for v in &buf {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()?;
    eprintln!("{path}: {n} отсчётов, мод {}", s.n_modes());
    Ok(())
}
