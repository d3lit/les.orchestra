//! Замер тембра: спектр силы на подставке против спектра излучённого давления.
//!
//! У движения Гельмгольца сила на подставке — пила, то есть амплитуды партиалов
//! падают как 1/n. Если это так, а давление выходит ярким, значит яркость
//! добавляет корпус с излучением, а не струна.

use std::io::Write;

use orch_core::performer::{force_in_band, midi_to_hz};
use orch_core::{Instrument, InstrumentImage, Rosin, StringGesture};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = InstrumentImage::from_file("instruments/contrabass.orchimg")?;
    let fs = img.fs;
    let mut inst = Instrument::from_image(&img, Rosin::default())?;

    let beta = 0.09;
    let speed = 0.18;
    inst.set_string_frequency(3, midi_to_hz(28))?;
    inst.set_string_position(3, beta);
    let z = inst.string_impedance(3);
    let g = vec![
        StringGesture::default(),
        StringGesture::default(),
        StringGesture::default(),
        StringGesture {
            force: force_in_band(z, speed, beta, 0.5),
            velocity: speed,
        },
    ];

    let n = (fs * 4.0) as usize;
    let mut force = Vec::with_capacity(n);
    let mut press = Vec::with_capacity(n);
    for _ in 0..n {
        let p = inst.tick(&g);
        force.push(inst.bridge_force());
        press.push(p);
    }

    let mut f = std::io::BufWriter::new(std::fs::File::create(std::env::args().nth(1).unwrap())?);
    for (a, b) in force.iter().zip(&press) {
        f.write_all(&a.to_le_bytes())?;
        f.write_all(&b.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}
