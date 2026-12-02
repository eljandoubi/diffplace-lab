"""Schema tests for SA tuning, study JSON dictionaries, and Markdown table rendering."""

import importlib.util
import json
from pathlib import Path

import pytest

from diffplace.placer import PlacerConfig
from diffplace.sa import SAParams
from diffplace.stats import paired_gain_ratio_ci, paired_ratio_ci
from diffplace.studies import (
    run_study_s1,
    run_study_s1b,
    run_study_s2,
    run_study_s3,
    run_study_s4,
    run_study_s4b,
    run_study_s5,
    tune_sa_on_validation,
)


def _load_report_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "report", root / "scripts" / "report.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_study_schemas_and_report_tables(tmp_path: Path) -> None:
    fast_cfg = PlacerConfig(max_iters=12)

    tune_out = tune_sa_on_validation(
        val_seeds=[101],
        val_sizes=[20],
        utilisations=[0.35],
        placer_cfg=fast_cfg,
    )
    assert tune_out["study"] == "sa_tuning"
    assert "c_t0" in tune_out["best_params"]
    assert len(tune_out["candidates"]) == 8

    s1_out, layout = run_study_s1(
        sizes=[20, 100],
        utilisations=[0.35],
        seeds=[1, 2],
        sa_params=SAParams(),
        placer_cfg=fast_cfg,
    )
    assert s1_out["study"] == "s1_equal_time"
    assert len(s1_out["cells"]) == 2
    assert layout is not None and "grad_hpwl" in layout
    for c in s1_out["cells"]:
        for m_name in ("random", "quadratic", "sa_1x", "sa_4x", "grad"):
            assert c["methods"][m_name]["geometrically_legal_rate"] == 1.0

    s1b_out = run_study_s1b(
        sizes=[20],
        utilisations=[0.35],
        seeds=[1, 2],
        sa_params=SAParams(),
        placer_cfg=fast_cfg,
    )
    assert s1b_out["study"] == "s1b_quadratic_equal_time"
    assert s1b_out["exploratory"] is True
    assert all(
        row["gradient_geometrically_legal"] and row["sa_geometrically_legal"]
        for row in s1b_out["cells"][0]["instances"]
    )
    for row in s1b_out["cells"][0]["instances"]:
        expected_overrun = (row["sa_sec"] - row["budget_sec"]) / row["budget_sec"]
        assert row["sa_overrun_fraction"] == pytest.approx(expected_overrun)

    # Exercise S2 schema on CPU so CI validates it without requiring a GPU.
    s2_out = run_study_s2(
        sizes=[20, 30],
        seeds=[1, 2],
        utilisation=0.35,
        fixed_iters=10,
        gpu_device="cpu",
    )
    assert s2_out["study"] == "s2_gpu_scaling"
    assert len(s2_out["rows"]) == 2

    s3_out = run_study_s3(n=20, utilisations=[0.35], seeds=[1, 2], max_iters=12)
    assert s3_out["study"] == "s3_ablations"
    assert len(s3_out["cells"][0]["variants"]) == 7
    assert all(
        row["geometrically_legal"]
        for variant in s3_out["cells"][0]["variants"]
        for row in variant["instances"]
    )
    base = s3_out["cells"][0]["variants"][0]
    for index, variant in enumerate(s3_out["cells"][0]["variants"]):
        recomputed = paired_ratio_ci(
            [row["hpwl"] for row in variant["instances"]],
            [row["hpwl"] for row in base["instances"]],
            seed=800 + index,
        )
        assert round(recomputed["pct_change"], 3) == variant["vs_default_pct"]
        assert round(recomputed["pct_lo"], 3) == variant["vs_default_pct_lo"]
        assert round(recomputed["pct_hi"], 3) == variant["vs_default_pct_hi"]

    s4_out = run_study_s4(n=20, utilisations=[0.35], seeds=[1, 2], max_iters=12)
    assert s4_out["study"] == "s4_constraints"
    assert len(s4_out["cells"][0]["modes"]) == 4
    for mode in s4_out["cells"][0]["modes"]:
        assert "mean_post_decoupling_excess" in mode
        assert all(row["geometrically_legal"] for row in mode["instances"])

    s4b_out = run_study_s4b(n=20, utilisations=[0.35], seeds=[1, 2], max_iters=12)
    assert s4b_out["study"] == "s4b_decoupling_repair"
    assert (
        s4b_out["cells"][0]["after_violation_rate"]
        <= s4b_out["cells"][0]["before_violation_rate"]
    )

    s5_out = run_study_s5(n=20, utilisations=[0.35], seeds=[1, 2], max_iters=12)
    assert s5_out["study"] == "s5_structure"
    assert "shuffled_over_structured_gain_ratio" in s5_out["cells"][0]
    s5_instances = s5_out["cells"][0]["instances"]
    recomputed = paired_gain_ratio_ci(
        [row["structured_random_hpwl"] for row in s5_instances],
        [row["structured_grad_hpwl"] for row in s5_instances],
        [row["shuffled_random_hpwl"] for row in s5_instances],
        [row["shuffled_grad_hpwl"] for row in s5_instances],
        seed=970,
    )
    assert (
        round(100.0 * recomputed["structured_gain"], 2)
        == s5_out["cells"][0]["structured_gain_pct"]
    )
    assert (
        round(recomputed["ratio"], 4)
        == s5_out["cells"][0]["shuffled_over_structured_gain_ratio"]
    )
    for row in s5_instances:
        assert all(row["geometrically_legal"].values())

    (tmp_path / "s1_equal_time.json").write_text(json.dumps(s1_out))
    (tmp_path / "s1b_quadratic_equal_time.json").write_text(json.dumps(s1b_out))
    (tmp_path / "s2_gpu_scaling.json").write_text(json.dumps(s2_out))
    (tmp_path / "s3_ablations.json").write_text(json.dumps(s3_out))
    (tmp_path / "s4_constraints.json").write_text(json.dumps(s4_out))
    (tmp_path / "s4b_decoupling_repair.json").write_text(json.dumps(s4b_out))
    (tmp_path / "s5_structure.json").write_text(json.dumps(s5_out))

    rep_mod = _load_report_module()
    md = rep_mod.render_all(tmp_path)
    assert "S1: Equal wall-clock quality" in md
    assert "S1b: Quadratic-start equal-time comparison" in md
    assert "S4b: Opt-in decoupling repair" in md
    assert "S5: Shuffled connectivity control" in md
    assert "\u2014" not in md and "\u2013" not in md


def test_s1_stops_when_a_method_returns_an_illegal_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "diffplace.studies.check_legality",
        lambda board, x, y: {"geometrically_legal": False},
    )
    with pytest.raises(RuntimeError, match="not geometrically legal"):
        run_study_s1(
            sizes=[20],
            utilisations=[0.35],
            seeds=[1],
            sa_params=SAParams(),
            placer_cfg=PlacerConfig(max_iters=12),
        )
