# Voice regimes implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add fry, a measurable register transition, and a nasal dip to the existing prescribed-flow voice without changing the default pitch path.

**Architecture:** `HumanVoice::tick` stays a prescribed glottal pulse into five oral resonances. `fry` stretches the pulse period and shortens the open/close fractions. Register keeps shaping those fractions and adds aspiration only while the knob is still moving. Nasality keeps its 280 Hz pole and subtracts a narrow band near 1120 Hz. False folds stay the 70 Hz lock; that lock is the kargyraa approximation, so there is no second knob.

**Tech Stack:** Rust `orch-core` / `orch-plugin`, nih-plug params, existing Goertzel helper in `core/src/human_voice.rs`.

**Spec:** `docs/PLAYING.md` Human Voice section and `docs/HUMAN-VOICE-AND-TECHNIQUES.md` milestones 4–5. Jev pass on 2026-10-03: fry, register transition, and nasal zero are in this change; tissue is out of this model (0.93); source–tract feedback is deferred by ruling (Jev 0.44, not confident).

## Global Constraints

- Do not commit.
- `VoiceParams::default().fry` is `0.0`. Register `0` stays the current modal pulse (`open = 0.40`, `close = 0.14` when fry is 0).
- Existing tests `voiced_output_repeats_at_the_commanded_pitch` and `false_folds_add_a_subharmonic_without_dropping_the_note` must keep passing with the new field at 0.
- No lung-pressure solver, no self-oscillating tissue, no source–tract pressure loop, no second kargyraa parameter.
- Output stays finite and `|x| < 1`. No allocation in `tick`.
- Package name is `orch-core`. On this Windows machine a sandboxed shell may fail to spawn; rerun the cargo command unrestricted if it does.

---

### Task 1: Fry

**Files:**
- Modify: `core/src/human_voice.rs`
- Test: `core/src/human_voice.rs` (`fry_wanders_and_keeps_a_short_pulse`)

**Interfaces:**
- Consumes: `VoiceParams`, `HumanVoice::tick`, `tone_energy`
- Produces: `VoiceParams.fry: f64`, smoothed in `tick`. At fry 0 the phase step is `f0/fs`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn fry_wanders_and_keeps_a_short_pulse() {
    let settle = |fry: f64| {
        let mut v = HumanVoice::new(48000.0);
        let p = VoiceParams { breath: 0.0, fry, ..VoiceParams::default() };
        v.note_on(140.0, 1.0);
        for _ in 0..24000 { v.tick(&p); }
        (0..4800).map(|_| v.tick(&p)).collect::<Vec<_>>()
    };
    let modal = settle(0.0);
    let fry = settle(1.0);
    let rough = |audio: &[f64]| {
        let energy: f64 = audio[..2400].iter().map(|x| x*x).sum();
        let period = (48000.0/140.0) as usize;
        let error: f64 = (0..2400).map(|i| (audio[i]-audio[i+period]).powi(2)).sum();
        let edge: f64 = audio.windows(2).map(|w| (w[1]-w[0]).powi(2)).sum();
        (error / energy, edge)
    };
    let (modal_err, modal_edge) = rough(&modal);
    let (fry_err, fry_edge) = rough(&fry);
    assert!(modal_err < 0.001, "ноль фрая сдвинул период: {modal_err}");
    assert!(fry_err > 0.02, "фрай остался периодическим: {fry_err}");
    assert!(fry_edge > modal_edge, "импульс фрая не стал короче");
    assert!(tone_energy(&fry, 48000.0, 140.0) > tone_energy(&fry, 48000.0, 70.0));
    assert!(fry.iter().all(|x| x.is_finite() && x.abs() < 1.0));
}
```

Add `fry: amount` to the struct literal in `controls_are_bounded_and_render_without_allocations`.

- [ ] **Step 2: Run the test and see it fail to compile**

Run: `cargo test -p orch-core fry_wanders_and_keeps_a_short_pulse -- --nocapture`

Expected: `fry` is not a field of `VoiceParams`.

- [ ] **Step 3: Implement**

`VoiceParams.fry`, default `0.0`. `HumanVoice.fry_mul: f64` starts at `1.0`. Smooth `fry` on 0..1. Before advancing phase, if the next step would wrap, set `fry_mul = 1.0 + fry * (0.2 + 0.9 * unit)` where `unit` is the smoothed jitter mapped from about −1..1 into 0..1. Phase step is `f0 / fs / fry_mul`. Open and close fractions are multiplied by `1.0 - 0.62 * fry` and clamped to at least `0.02`. The period multiplier is centred on 1: `1 + fry * 0.45 * (unit * 2 - 1)`, range about 0.55..1.45. A floor of `1 + fry * (0.2 + 0.9 * unit)` was rejected because it pulled the rate to about 85 Hz and made 70 Hz louder than the commanded pitch.

- [ ] **Step 4: Run `cargo test -p orch-core human_voice`**

Expected: the new test and the five existing voice tests pass.

### Task 2: Register transition

**Files:**
- Modify: `core/src/human_voice.rs`
- Test: `head_register_softens_the_closure`

**Interfaces:**
- Consumes: `p.register` after the existing smoother
- Produces: steadier register 1 has a smaller sample-to-sample difference than register 0. Aspiration uses the pre-smooth gap and is ~0 once the knob has settled.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn head_register_softens_the_closure() {
    let render = |register: f64| {
        let mut v = HumanVoice::new(48000.0);
        let p = VoiceParams { breath: 0.0, register, ..VoiceParams::default() };
        v.note_on(140.0, 1.0);
        for _ in 0..24000 { v.tick(&p); }
        (0..4800).map(|_| v.tick(&p)).collect::<Vec<_>>()
    };
    let edge = |audio: &[f64]| audio.windows(2).map(|w| (w[1]-w[0]).powi(2)).sum::<f64>();
    let modal = render(0.0);
    let head = render(1.0);
    assert!(edge(&head) < edge(&modal), "головной регистр не мягче");
    let energy: f64 = head[..2400].iter().map(|x| x*x).sum();
    let period = (48000.0/140.0) as usize;
    let error: f64 = (0..2400).map(|i| (head[i]-head[i+period]).powi(2)).sum();
    assert!(error < energy * 0.01, "регистр сбил высоту: {error}/{energy}");
}
```

- [ ] **Step 2: Run it**

The shape change may already make this pass before any new code. If it passes on current `open`/`close`, keep the test and do not add a second mechanism. If it fails, the open fraction at register 1 must lengthen, which the current formula `0.40 + 0.12*register` already does — then fix the assertion only if the measured edges are reversed for a physical reason you can state in the test comment.

Aspiration, only if the edge test is already green: capture `(clean(target.register) - shape.register).abs()` before the register smooth, and add `noise * 0.55 * gap` into the source. Settled tests keep a constant register, so the gap is ~0.

- [ ] **Step 3: Re-run `cargo test -p orch-core human_voice`**

### Task 3: Nasal dip

**Files:**
- Modify: `core/src/human_voice.rs`
- Test: `nasality_dips_near_1120_and_keeps_the_low_pole`

**Interfaces:**
- Consumes: oral `out` and `p.nasality`
- Produces: at nasality 0 the mix is unchanged. At nasality 1, energy near 1120 Hz drops and energy near 280 Hz does not drop.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn nasality_dips_near_1120_and_keeps_the_low_pole() {
    let render = |nasality: f64| {
        let mut v = HumanVoice::new(48000.0);
        let p = VoiceParams { breath: 0.0, nasality, ..VoiceParams::default() };
        v.note_on(140.0, 1.0);
        for _ in 0..24000 { v.tick(&p); }
        (0..48000).map(|_| v.tick(&p)).collect::<Vec<_>>()
    };
    let oral = render(0.0);
    let nasal = render(1.0);
    let band = |x: &[f64], hz| tone_energy(x, 48000.0, hz);
    assert!(band(&nasal, 1120.0) < 0.75 * band(&oral, 1120.0), "нет провала");
    assert!(band(&nasal, 280.0) > band(&oral, 280.0), "пропал низкий носовой полюс");
    assert!(nasal.iter().all(|x| x.is_finite() && x.abs() < 1.0));
}
```

- [ ] **Step 2: See it fail**

- [ ] **Step 3: Add `antinasal: Resonance`.** After the oral sum and the existing 280 Hz nasal mix, subtract `nasality * gain * antinasal.tick(out, 1120.0, 160.0, fs)`. Raise `gain` until the 0.75 ratio holds. Nasality 0 must not read that path into `out`.

- [ ] **Step 4: `cargo test -p orch-core human_voice` and `cargo check -p orch-plugin`**

### Task 4: Plugin knob

**Files:**
- Modify: `plugin/src/voice_controls.rs`
- Modify: `plugin/src/editor.rs` voice row list

**Interfaces:**
- Consumes: `VoiceParams.fry`
- Produces: param id `fry`, label `Fry`, default 0, wired in `read()`

- [ ] Add the param next to `folds`. Editor row after Register shape. Hint: `Irregular short pulses; not tissue and not a pitch drop`.
- [ ] `cargo check -p orch-plugin`

### Task 5: Docs

**Files:**
- Modify: `docs/PLAYING.md`
- Modify: `docs/HUMAN-VOICE-AND-TECHNIQUES.md`

- [ ] Fry bullet: irregular short pulses, default 0 stays modal, not tissue.
- [ ] Register bullet: pulse open/close plus a little noise only while the knob moves.
- [ ] Nasal bullet: 280 Hz pole plus a dip near 1120 Hz, still not a nasal branch.
- [ ] False folds stay the kargyraa-like 70 Hz lock. Do not claim a separate kargyraa model.
- [ ] The "not biomechanics" paragraph still lists lung pressure, tissue, source–tract feedback, and physical register transitions as absent. Fry in that list is replaced by the approximation above.

## Self-review

- Spec coverage: fry, register transition, nasal antiresonance. Kargyraa covered by the existing folds test, no new code. Tissue and source–tract feedback explicitly out.
- Default pitch path unchanged at fry 0, folds 0, nasality 0, register 0.

### Task 6: Kargyraa as every other pulse

Jev 2026-10-03, next pass: `kargyraa-half` is сейчас at 0.93. Nasal branch, constriction, source–tract feedback, and tissue stay out of this change (confidence under 0.6; tissue and the pressure loop are the same deferral as before).

False folds stay a 70 Hz lock. Kargyraa attenuates every other glottal pulse of the commanded note, so the new partial is exactly F0/2. On a 200 Hz note that is 100 Hz, not 70 Hz. Depth starts at 0.55. If the commanded tone becomes quieter than F0/2, lower the depth. Do not weaken the test.

- [ ] Param `kargyraa`, default 0, smoothed 0..1. Flip a 0/1 flag only when `phase` actually wraps. Voiced flow is multiplied by `1 - alt * 0.55 * kargyraa`.
- [ ] Test `kargyraa_halves_the_note_and_folds_stay_at_70` at 200 Hz, breath 0, fry 0.
- [ ] Plugin id `kargyraa`, label `Kargyraa`, editor hint that this is F0/2 and not the 70 Hz fold.

The F0/2 gate was replaced after a Tuvan kargyraa reference (drone near 67 Hz, melody on one higher partial). The pulse now runs at note/N with N chosen nearest 70 Hz, and the played note is added back as partial N. The test is `kargyraa_drones_near_70_and_lifts_the_played_note`.
