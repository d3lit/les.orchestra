# LES.Orchestra — integration plan

Inspected 2026-09-27: C:/PROJECTS/les.media/les.orchestra and the open Ableton set contrabas.

## Verified current architecture

Rust workspace: orch-core (DSP) and orch-plugin (nih-plug VST3/CLAP, egui editor). Python lab supplies the reference model and instrument-image compiler. The loaded Ableton device is VST3 version 0.1.0, not a Max for Live device. Preserve its class ID, existing parameter IDs, and state. M4L/OSC are planned integrations, not verified implementations.

The live instrument uses four bowed waveguides, friction and hair compliance, torsional lines, one shared modal body, and radiation. MIDI assigns notes to physical strings. Arco, sul tasto, sul ponticello, and pizzicato are host parameters; pizzicato is a bounded pull/release on the waveguide, not a separate modal-string path. Each string still reflects from the bridge on its own; a shared bridge velocity is not implemented (docs/DECISIONS.md #22). Architectural documentation describes further techniques which must not be mistaken for completed features.

Existing uncommitted changes: Cargo.lock, docs/DECISIONS.md, docs/PLAN.md, lab/orch/waveguide.py, lab/tests/test_waveguide.py, plugin/Cargo.toml, plugin/src/lib.rs; untracked editor.rs and Ableton set. Preserve these as the development baseline.

## Milestones

Progress after continuation: milestone 1 implemented; milestone 2 has a force-driven
pull/release prototype connected to the shared-body plugin; milestone 3 has an
experimental prescribed-flow source/filter voice integrated behind Instrument selection.
Milestone 4 has a first false-fold lock (70 Hz oscillator pulled toward one cycle per two glottal pulses; the subharmonic is the gate, not a pitched-down layer). When that lock holds, the partial sits at F0/2. Fry is the irregular short-pulse approximation. Kargyraa is a separate drone at the played note divided by the integer nearest 70 Hz, with the played note added back as one phase-locked partial. On 200 Hz that drone is 66.7 Hz and the note is the 3rd partial; on 600 Hz the drone is again 66.7 Hz and the note is the 9th. The played note stays louder than the drone and its neighboring partials. Default 0 changes nothing. It is not tissue. This is not a full biomechanical kargyraa. Physical register transitions, tissue, and source-tract feedback stay open. Nasal work in this pass is a dip near 1120 Hz on top of the 280 Hz pole, not the full oral/nasal branch. Consonant keeps a highpassed hiss while the knob is up; that is not a place-of-articulation model. The rest of the tract in 5 stays open. Some acoustic controls from 5 are available as explicitly labelled approximations. See PLAYING.md for limitations.

1. Accessible existing bow techniques: host-automatable Technique selector, descriptive labels and tooltips, Arco / Sul tasto / Sul ponticello. Apply a documented position mapping while retaining pressure, speed and MPE control. Default Arco preserves existing patches. Verify default regression, technique-dependent position, automation and editor construction.
2. Pizzicato: connect physical displacement/release excitation to the shared-body realtime instrument; expose pluck position and strength. Verify decay, pitch, spectral dependence on position, sympathetic response, damping and sample-rate behavior. Do not advertise slap, col legno or harmonics until their contact models exist and pass tests.
3. Human Voice foundation: a separate voice model behind the common instrument/gesture/output interface; pressure-driven glottal excitation, tract resonators, air turbulence, articulation and independent pitch/tract controls. Implement a reference renderer and quantitative tests before host integration.
4. Vocal regimes: register transitions and fry; coupled false-fold oscillator for subharmonics; kargyraa as a drone near 70 Hz (played note divided by the integer nearest 70 Hz) with the played note kept as one locked partial; bounded instability. Distinguish physical emergent subharmonics from a pitched-down layer. Verify locking ranges, transitions, boundedness and release. False-fold lock exists and, when it holds, sits at F0/2. Fry is the irregular short-pulse approximation. The separate kargyraa approximation is this drone plus one partial, not the fold lock. Physical register transitions, tissue, and source-tract feedback remain open. This is not a full biomechanical kargyraa.
5. Tract and articulation: oral/nasal branches and resonant cavities, constriction turbulence for consonants and whisper, overtone emphasis, vibrato and tremor. Parameter smoothing and reproducible procedural control. Nasal work in this pass is a dip near 1120 Hz on top of the 280 Hz pole, not the full oral/nasal branch. Consonant now keeps a highpassed hiss while the knob is up; that is not a place-of-articulation model. The rest of the tract remains open.
6. Integration: instrument selector, grouped macros, saved state and Ableton automation, documented MIDI/MPE controls. Add a separate M4L/OSC bridge only after the native plugin interface is stable. Test old-set compatibility and compare baseline contrabass renders.

## Proposed macro contract

Common: Pitch, Gate, Intensity, Articulation, Motion, Instability, Output.
Contrabass: Technique, Contact Position, Pressure, Speed, Damping.
Human Voice: Breath Pressure, Vowel/Tract Shape, Tract Size, Register, Breathiness, False Folds, Harmonic Focus, Nasality, Roughness, Vibrato, Tremor, Consonant Amount.

Physical domains retain units internally. Automation macros use documented ranges and smoothing. No allocation or blocking work in the sample loop. Numerical instability is a test failure, not a vocal effect.

## Verification

Run the baseline Rust workspace suite and relevant Python reference comparisons. New DSP tests cover silence, finite output at parameter extremes, pitch and spectral changes, energy decay, 44.1/48/96 kHz, deterministic renders and no realtime allocation. Host validation must separately establish that the newly built binary is loaded, its editor is usable, automation saves, and old contrabass sets reopen. Passing unit tests alone does not establish acoustic realism or host validation.
