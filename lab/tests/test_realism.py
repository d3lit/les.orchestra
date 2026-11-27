"""Unit and integration tests for multi-axis realism validation (orch-realism/1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from harness import REALISM_SCHEMA, realism, targets, wav_io

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_static_tone(fs: int = 48000, dur_s: float = 2.0, f0_hz: float = 147.0) -> np.ndarray:
    t = np.arange(int(fs * dur_s), dtype=np.float64) / fs
    sig = np.zeros_like(t)
    for k in range(1, 9):
        sig += (1.0 / (k**1.2)) * np.sin(2.0 * np.pi * k * f0_hz * t)
    sig /= np.max(np.abs(sig)) + 1e-12
    return (0.25 * sig).astype(np.float64)


def _make_organic_tone(fs: int = 48000, dur_s: float = 2.0, f0_hz: float = 147.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.arange(int(fs * dur_s), dtype=np.float64) / fs
    # Vibrato (~5.2 Hz, +/- 15 cents) + slow drift + jitter.
    cents_mod = 15.0 * np.sin(2.0 * np.pi * 5.2 * t) + 5.0 * np.sin(2.0 * np.pi * 1.1 * t)
    jitter = np.cumsum(rng.normal(0.0, 0.35, size=t.size))
    jitter -= np.linspace(jitter[0], jitter[-1], t.size)
    freq = f0_hz * (2.0 ** ((cents_mod + 0.2 * jitter) / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(freq) / fs

    # Dynamic amplitude swell + low-frequency bow/breath envelope modulation.
    amp_env = 0.72 + 0.24 * np.sin(2.0 * np.pi * 1.4 * t) + 0.08 * np.sin(2.0 * np.pi * 3.1 * t)
    tilt_env = 0.5 + 0.4 * np.sin(2.0 * np.pi * 1.9 * t)

    sig = np.zeros_like(t)
    for k in range(1, 12):
        dyn_weight = (1.0 / (k**1.15)) * (1.0 + 0.35 * (k / 11.0) * tilt_env)
        sig += dyn_weight * np.sin(k * phase)
    noise = rng.normal(0.0, 0.015, size=t.size) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 2.3 * t))
    out = amp_env * sig + noise
    out /= np.max(np.abs(out)) + 1e-12
    return (0.3 * out).astype(np.float64)


def test_stack_models_catalog_complete():
    assert REALISM_SCHEMA == "orch-realism/1"
    assert targets.targets_for("unknown-thing").family == "bowed_string"
    assert targets.realism_targets_for("voice").family == "voice"

    catalog = realism.stack_models_catalog()
    assert len(catalog) == 12
    ids = {item["id"] for item in catalog}
    expected_ids = {
        "modal_string_valette",
        "digital_waveguide_bow",
        "friedlander_stribeck_friction",
        "rayleigh_ritz_orthotropic_plate",
        "craig_bampton_body",
        "two_band_radiation",
        "performer_schelleng",
        "human_voice_core",
        "coupled_bass_voice_v2",
        "spatial_stereo_stage",
        "psychoacoustic_mrstft_hpss_modulation",
        "reference_datasets_and_neural_asr",
    }
    missing = expected_ids - ids
    assert not missing, f"missing stack model entries: {missing}"

    required_keys = {
        "id",
        "layer",
        "name",
        "files",
        "architecture",
        "role_in_synthesis",
        "role_in_realism_validation",
        "status",
    }
    for entry in catalog:
        assert required_keys.issubset(entry.keys())
        assert isinstance(entry["files"], list) and len(entry["files"]) >= 1
        assert entry["status"]


def test_liveliness_distinguishes_robotic_vs_organic():
    fs = 48000
    robotic = _make_static_tone(fs=fs, dur_s=2.0)
    organic = _make_organic_tone(fs=fs, dur_s=2.0)

    m_robot = realism.liveliness_microdynamics(robotic, fs)
    m_org = realism.liveliness_microdynamics(organic, fs)

    assert m_org["sustain_mod_index"] > m_robot["sustain_mod_index"] * 3.0
    assert m_org["centroid_cv"] > m_robot["centroid_cv"] * 2.0
    assert m_org["pitch_jitter_cents"] > m_robot["pitch_jitter_cents"] * 2.0


def test_spatial_distinguishes_mono_narrow_ms_and_true_3d():
    fs = 48000
    rng = np.random.default_rng(7)
    dur_s = 1.2
    t = np.arange(int(fs * dur_s), dtype=np.float64) / fs

    # Broadband multitone note + transient bursts so all 3 zones (low/mid/high) carry energy.
    base_mono = np.zeros_like(t)
    for f in (110.0, 220.0, 380.0, 650.0, 1200.0, 2600.0, 4200.0):
        base_mono += 0.14 * np.sin(2.0 * np.pi * f * t)
    env = np.minimum(1.0, t / 0.025) * np.exp(-1.5 * np.maximum(0.0, t - 0.05))
    base_mono = base_mono * env + 0.03 * rng.normal(0.0, 1.0, size=t.size) * env

    # 1. Mono
    m_mono = realism.spatial_realism_metrics(base_mono, fs)
    assert m_mono["is_stereo"] is False
    assert m_mono["active_stereo_bands"] == 0

    # 2. Narrow M/S crossover around 340 Hz (StereoBodyStage approximation):
    # Mild LF/low-mid side difference, negligible side > 2 kHz, no early reflections.
    side_ms = 0.025 * np.sin(2.0 * np.pi * 220.0 * t) * env
    ms_stereo = np.stack([base_mono + side_ms, base_mono - side_ms], axis=-1)
    m_ms = realism.spatial_realism_metrics(ms_stereo, fs)
    assert m_ms["is_stereo"] is True
    assert m_ms["active_stereo_bands"] <= 2

    # 3. True 3D stereo: broadband inter-channel decorrelation (phase/modal scatter + distinct ERs).
    # Independent decorrelated reflections across L and R spread over all 3 frequency bands.
    noise_l = rng.normal(0.0, 0.04, size=t.size) * env
    noise_r = rng.normal(0.0, 0.04, size=t.size) * env
    refl_l = np.zeros_like(base_mono)
    refl_r = np.zeros_like(base_mono)
    for d_ms, gain in ((18, 0.28), (31, 0.22), (47, 0.16)):
        d = int(d_ms * 1e-3 * fs)
        refl_l[d:] += gain * base_mono[:-d]
    for d_ms, gain in ((23, 0.27), (41, 0.21), (59, 0.15)):
        d = int(d_ms * 1e-3 * fs)
        refl_r[d:] -= gain * base_mono[:-d]
    # Frequency-dependent stereo radiation scatter across bands.
    scatter = 0.08 * (np.sin(2.0 * np.pi * 140.0 * t) + np.sin(2.0 * np.pi * 880.0 * t) + np.sin(2.0 * np.pi * 3400.0 * t)) * env
    true_3d = np.stack(
        [base_mono + refl_l + scatter + noise_l, base_mono + refl_r - scatter + noise_r],
        axis=-1,
    )
    m_3d = realism.spatial_realism_metrics(true_3d, fs)

    assert m_3d["is_stereo"] is True
    assert m_3d["active_stereo_bands"] == 3
    assert m_3d["iacc"] < m_ms["iacc"]
    assert m_3d["iacc"] < 0.88


def test_kargyraa_click_detector_catches_synthetic_impulse():
    fs = 48000
    dur_s = 1.2
    t = np.arange(int(fs * dur_s), dtype=np.float64) / fs
    f0 = 140.0

    # Smooth subharmonic voice: rounded f0 + gentle f0/2 + smooth low-amplitude broadband breath texture.
    rng = np.random.default_rng(11)
    smooth = (
        0.55 * np.sin(2.0 * np.pi * f0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.35 * np.sin(2.0 * np.pi * (0.5 * f0) * t)
        + rng.normal(0.0, 0.008, size=t.size)
    ).astype(np.float64)

    # Synthetic impulse-click subharmonic: sharp glottal spike impulses at f0/2.
    clicks = smooth.copy()
    period_sub = int(fs / (0.5 * f0))
    for idx in range(100, t.size - 20, period_sub):
        clicks[idx : idx + 6] += np.array([1.2, -0.9, 0.6, -0.35, 0.18, -0.08])

    m_smooth = realism.kargyraa_subharmonic_metrics(smooth, fs, f0_hz=f0)
    m_clicks = realism.kargyraa_subharmonic_metrics(clicks, fs, f0_hz=f0)

    assert m_clicks["hf_click_crest_db"] > m_smooth["hf_click_crest_db"] + 3.0

    # Also check real project renders when present on disk.
    legacy_kargyraa = REPO_ROOT / "renders" / "voice-listen" / "05-kargyraa-200.wav"
    coupled_bass = REPO_ROOT / "renders" / "voice-low-experiments" / "05-b4-master-living-breath-throat-bass-73hz.wav"
    if legacy_kargyraa.is_file() and coupled_bass.is_file():
        s_leg, fs_leg = wav_io.read_wav(legacy_kargyraa)
        s_coup, fs_coup = wav_io.read_wav(coupled_bass)
        m_leg = realism.kargyraa_subharmonic_metrics(s_leg, fs_leg)
        m_coup = realism.kargyraa_subharmonic_metrics(s_coup, fs_coup)
        assert m_leg["hf_click_crest_db"] > m_coup["hf_click_crest_db"]


def test_validate_instrument_realism_cello_and_contrabass_quick(sandbox_tmp_path: Path):
    for inst_name in ("cello", "contrabass"):
        toml_path = REPO_ROOT / "instruments" / f"{inst_name}.orch.toml"
        assert toml_path.is_file()
        inst_out = sandbox_tmp_path / inst_name
        phrase_ref = REPO_ROOT / "lab" / "refs" / inst_name / "phrase_detache.wav"
        # Use renders/arco_v4_phrase.wav for contrabass and renders/plugin_demo_calibrated.wav for cello when present.
        phrase_candidate = (
            REPO_ROOT / "renders" / ("arco_v4_phrase.wav" if inst_name == "contrabass" else "plugin_demo_calibrated.wav")
        )
        report = realism.validate_instrument_realism(
            toml_path,
            run_rust=False,
            quick=True,
            phrase_wav=phrase_candidate if phrase_candidate.is_file() else None,
            out_dir=inst_out,
            write_reports=True,
        )
        assert report["schema"] == REALISM_SCHEMA
        assert report["target_type"] == "instrument"
        assert report["family"] == inst_name
        # Finite JSON serialization requirement from HARNESS-CONTRACT.
        dumped = json.dumps(report, allow_nan=False)
        assert len(dumped) > 100

        checks_by_id = {c["id"]: c for c in report["checks"]}
        assert "realism.timbre.radiation_hi_lo_ratio" in checks_by_id
        rad_val = checks_by_id["realism.timbre.radiation_hi_lo_ratio"]["value"]
        assert rad_val is not None and 0.45 <= rad_val <= 2.20
        assert checks_by_id["realism.timbre.radiation_hi_lo_ratio"]["status"] == "PASS"

        bad_rad_checks = [
            {**c, "value": 3.1, "status": "FAIL"} if c["id"] == "realism.timbre.radiation_hi_lo_ratio" else c
            for c in report["checks"]
        ]
        bad_causes = realism._diagnose_root_causes(
            {"radiation_hi_lo_ratio": 3.1},
            bad_rad_checks,
            targets.realism_targets_for(inst_name),
        )
        assert any(c["id"] == "radiation_bridge_area_bias" for c in bad_causes)

        if phrase_candidate.is_file() and phrase_ref.is_file():
            assert "realism.articulation.phrase_ref_bark_lsd" in checks_by_id
            assert checks_by_id["realism.articulation.phrase_ref_bark_lsd"]["status"] in {
                "PASS",
                "WARN",
                "FAIL",
            }

        assert Path(report["artifacts"]["report_json"]).is_file()
        assert Path(report["artifacts"]["report_md"]).is_file()


def test_validate_project_suite_writes_reports(sandbox_tmp_path: Path):
    report = realism.validate_project_suite(
        out_dir=sandbox_tmp_path,
        quick=True,
        run_neural=False,
        write_reports=True,
    )
    assert report["schema"] == REALISM_SCHEMA
    json.dumps(report, allow_nan=False)

    assert len(report["models_catalog"]) == 12
    assert isinstance(report["targets"], list)
    inst_targets = [t for t in report["targets"] if t.get("target_type") == "instrument"]
    assert len(inst_targets) >= 2
    assert report["mean_realism_score"] is not None
    assert 0.0 <= report["mean_realism_score"] <= 100.0

    json_path = sandbox_tmp_path / "realism_suite_report.json"
    md_path = sandbox_tmp_path / "realism_suite_report.md"
    assert json_path.is_file()
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "orch-realism/1" in md_text
