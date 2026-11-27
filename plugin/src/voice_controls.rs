use nih_plug::prelude::*;
use orch_core::human_voice::VoiceParams;

#[derive(Params)]
pub struct VoiceControls {
    #[id = "vowel"]
    pub vowel: FloatParam,
    #[id = "tract"]
    pub tract: FloatParam,
    #[id = "breath"]
    pub breath: FloatParam,
    #[id = "whisper"]
    pub whisper: FloatParam,
    #[id = "register"]
    pub register: FloatParam,
    #[id = "vibrato"]
    pub vibrato: FloatParam,
    #[id = "tremor"]
    pub tremor: FloatParam,
    #[id = "roughness"]
    pub roughness: FloatParam,
    #[id = "nasality"]
    pub nasality: FloatParam,
    #[id = "focus"]
    pub focus: FloatParam,
    #[id = "consonant"]
    pub consonant: FloatParam,
    #[id = "folds"]
    pub folds: FloatParam,
    #[id = "fry"]
    pub fry: FloatParam,
    #[id = "kargyraa"]
    pub kargyraa: FloatParam,
}

impl Default for VoiceControls {
    fn default() -> Self {
        let unit =
            |name, value| FloatParam::new(name, value, FloatRange::Linear { min: 0.0, max: 1.0 });
        Self {
            vowel: unit("Vowel A E I O U", 0.0),
            tract: FloatParam::new(
                "Tract Scale",
                1.0,
                FloatRange::Linear { min: 0.6, max: 1.8 },
            ),
            breath: unit("Breath", 0.05),
            whisper: unit("Whisper", 0.0),
            register: unit("Register Shape", 0.0),
            vibrato: unit("Vibrato", 0.0),
            tremor: unit("Tremor", 0.0),
            roughness: unit("Roughness", 0.0),
            nasality: unit("Nasal Resonance", 0.0),
            focus: unit("Formant Focus", 0.0),
            consonant: unit("Consonant Burst", 0.0),
            folds: unit("False Folds", 0.0),
            fry: unit("Fry", 0.0),
            kargyraa: unit("Kargyraa", 0.0),
        }
    }
}

impl VoiceControls {
    pub fn read(&self, attack: f64, release: f64) -> VoiceParams {
        VoiceParams {
            vowel: self.vowel.value() as f64,
            tract: self.tract.value() as f64,
            breath: self.breath.value() as f64,
            whisper: self.whisper.value() as f64,
            register: self.register.value() as f64,
            vibrato: self.vibrato.value() as f64,
            tremor: self.tremor.value() as f64,
            roughness: self.roughness.value() as f64,
            nasality: self.nasality.value() as f64,
            focus: self.focus.value() as f64,
            consonant: self.consonant.value() as f64,
            folds: self.folds.value() as f64,
            fry: self.fry.value() as f64,
            kargyraa: self.kargyraa.value() as f64,
            attack,
            release,
        }
    }
}
