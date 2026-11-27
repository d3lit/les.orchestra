//! les.orchestra — realtime-ядро физического моделирования инструментов.
//!
//! Ядро не знает ни про хост, ни про файлы: на вход физический паспорт,
//! на выход отсчёты. Никаких аллокаций в пути рендера — буферы заводятся
//! при сборке голоса.
//!
//! Эталон, с которым сверяются формулы, — `lab/` на Python (см. `tests/xcheck.rs`).

#![forbid(unsafe_code)]

#[cfg(test)]
#[global_allocator]
static A: assert_no_alloc::AllocDisabler = assert_no_alloc::AllocDisabler;

pub mod body;
pub mod compile;
pub mod friction;
pub mod image;
pub mod instrument;
pub mod performer;
pub mod physics;
pub mod resonator;
pub mod string;
pub mod waveguide;
pub mod human_voice;

pub use body::{ModalBody, Radiation};
pub use compile::{design_loop_loss, firwin2};
pub use friction::{Contact, Rosin};
pub use image::InstrumentImage;
pub use instrument::{Instrument, StringGesture, OUTPUT_SCALE};
pub use performer::{
    choose_free_string, choose_string, force_in_band, midi_to_hz, schelleng_band, schelleng_force,
    BowRide, Fingering,
};
pub use resonator::{Cplx, ModalBank};
pub use string::{ModalString, StringSpec};
pub use waveguide::{
    hair_points, BowState, BowedWaveguide, Bridge, DelayLine, LoopLoss, TorsionalLine,
    BOW_HAIR_WIDTH, HAIR_STIFFNESS,
};
