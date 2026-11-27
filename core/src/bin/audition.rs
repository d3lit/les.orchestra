//! Reproducible audition files for the current development milestones.
use std::{fs::File, io::{self, Write}, path::Path};
use orch_core::{Instrument, InstrumentImage, Rosin, StringGesture, OUTPUT_SCALE};
use orch_core::human_voice::{HumanVoice, VoiceParams};

fn wav(path: &Path, samples: &[f64]) -> io::Result<()> {
    let mut f = File::create(path)?;
    let bytes = (samples.len()*4) as u32;
    f.write_all(b"RIFF")?; f.write_all(&(bytes+36).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?; f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&3u16.to_le_bytes())?; f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&48000u32.to_le_bytes())?; f.write_all(&192000u32.to_le_bytes())?;
    f.write_all(&4u16.to_le_bytes())?; f.write_all(&32u16.to_le_bytes())?;
    f.write_all(b"data")?; f.write_all(&bytes.to_le_bytes())?;
    let mut peak = 0.0_f64;
    for &x in samples {
        assert!(x.is_finite() && x.abs() < 1.0, "invalid audition sample: {x}");
        peak = peak.max(x.abs()); f.write_all(&(x as f32).to_le_bytes())?;
    }
    println!("{}: {:.1}s, peak {:.4}", path.display(), samples.len() as f64/48000.0, peak);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "renders/milestones".into());
    std::fs::create_dir_all(&dir)?;
    let dir = Path::new(&dir);
    let image = InstrumentImage::from_file("instruments/contrabass.orchimg")?;
    let mut bass = Instrument::from_image(&image, Rosin::default())?;
    let silence = vec![StringGesture::default(); bass.n_strings()];
    let mut samples = Vec::new();
    for string in (0..bass.n_strings()).rev() {
        bass.reset(); bass.pluck(string, 0.2, 0.8);
        for _ in 0..144000 { samples.push(bass.tick(&silence)*OUTPUT_SCALE); }
    }
    wav(&dir.join("contrabass-pizzicato.wav"), &samples)?;
    samples.clear();
    for whisper in [0.0, 1.0] {
        let mut voice = HumanVoice::new(48000.0);
        voice.note_on(140.0, 0.85);
        for n in 0..240000 {
            let params = VoiceParams { vowel: n as f64/239999.0, whisper, ..VoiceParams::default() };
            if n == 216000 { voice.note_off(); }
            samples.push(voice.tick(&params));
        }
    }
    wav(&dir.join("human-voice-vowels-and-whisper.wav"), &samples)?;
    Ok(())
}
