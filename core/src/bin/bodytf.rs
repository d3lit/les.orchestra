//! Передаточная корпуса: импульс силы на подставке → давление в дальнем поле.
//!
//! Нужна, чтобы понять, чем задан наклон спектра — струной или корпусом.
//! Пишет три дорожки: объёмное смещение, скорость подставки, давление.

use std::io::Write;

use orch_core::{InstrumentImage, ModalBody, Radiation};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = InstrumentImage::from_file("instruments/contrabass.orchimg")?;
    let mut body = ModalBody::new(&img.body, img.fs)?;
    let mut rad = Radiation::new(img.fs, img.body_area);
    let mut rad_lo = Radiation::new(img.fs, img.body_area);
    let mut rad_hi = Radiation::new(img.fs, img.body_area);
    eprintln!("переход ka=1 на {:.1} Гц", rad.cutoff);

    let n = (img.fs * 4.0) as usize;
    let mut f = std::io::BufWriter::new(std::fs::File::create(std::env::args().nth(1).unwrap())?);
    for i in 0..n {
        body.advance();
        if i == 0 {
            body.drive(1.0);
        }
        let vol = body.volume();
        let bv = body.bridge_velocity();
        let p = rad.process(vol, bv);
        let p_lo = rad_lo.process(vol, 0.0);
        let p_hi = rad_hi.process(0.0, bv);
        for v in [vol, bv, p, p_lo, p_hi] {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    f.flush()?;
    Ok(())
}
