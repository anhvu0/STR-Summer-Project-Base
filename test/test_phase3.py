"""Unit and integration tests for Phase 3 Plan v3 (tools/phase3.py and tools/phase3_stats.py).

Strictly read-only with respect to all frozen files, Phase 1/2 directories, and production roots.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools import multimap_provenance as mp
from tools import multimap_runner as mr
from tools import multimap_stats as ms
from tools import phase3 as p3
from tools import phase3_stats as p3s


def test_disjoint_seed_registry_and_prohibited_blocks():
    # N and A production init seeds are strictly disjoint (10 each)
    assert len(p3.PROD_SEEDS_N) == 10 and len(p3.PROD_SEEDS_A) == 10
    assert set(p3.PROD_SEEDS_N).isdisjoint(set(p3.PROD_SEEDS_A))
    assert p3.SMOKE_INIT_SEED not in p3.PROD_SEEDS_N and p3.SMOKE_INIT_SEED not in p3.PROD_SEEDS_A

    # Positive allowlist passes on valid blocks
    assert p3.guard_phase3_seeds([160000, 160116], "p3_eval_a", "map_a_v1") == (160000, 160116)
    assert p3.guard_phase3_seeds([170000, 170284], "p3_eval_b", "map_b_v1") == (170000, 170284)

    # Prohibited blocks refused: spent TEST, reserved TEST, Phase 1, Phase 2, wrong map, bool/float/neg
    for bad in (40000, 44999, 50000, 59999, 60000, 101299, 110000, 149999, -1, 170000):
        with pytest.raises(p3.Phase3Error):
            p3.guard_phase3_seeds([bad], "p3_eval_a", "map_a_v1")
    for non_int in (True, False, 160000.5, "160000"):
        with pytest.raises(p3.Phase3Error):
            p3.guard_phase3_seeds([non_int], "p3_eval_a", "map_a_v1")
    with pytest.raises(p3.Phase3Error):
        p3.guard_phase3_seeds([160000], "unknown_purpose", "map_a_v1")


def test_frozen_pins_and_verified_rosters():
    pins = p3.verify_frozen_pins()
    assert len(pins) == len(p3.PINNED_FROZEN_FILES) + len(p3.ALLOWED_NETWORKS)

    rosters = p3.build_phase3_rosters()
    assert rosters["map_a_v1"]["list_sha256"] == p3.EXPECTED_ROSTER_SHAS["map_a_v1"]
    assert rosters["map_b_v1"]["list_sha256"] == p3.EXPECTED_ROSTER_SHAS["map_b_v1"]
    assert len(rosters["map_a_v1"]["seeds"]) == 100
    assert len(rosters["map_b_v1"]["seeds"]) == 100
    assert rosters["map_a_v1"]["cluster_counts"] == {"M": 45, "L_2f": 19, "L_1f": 12}
    assert rosters["map_b_v1"]["cluster_counts"] == {"M": 48, "L_2f": 17, "L_1f": 8}


def test_root_containment_and_retry_reason():
    assert p3.require_phase3_root(p3.DEFAULT_PHASE3_ROOT) == p3.DEFAULT_PHASE3_ROOT.resolve()
    for bad in (p3.REPO / "runs_multimap", p3.PHASE3_PARENT_ROOT, p3.PHASE3_PARENT_ROOT / "v2"):
        with pytest.raises((p3.Phase3Error, mp.MultimapContainmentError)):
            p3.require_phase3_root(bad)

    assert p3.require_retry_reason(1, None) is None
    assert p3.require_retry_reason(2, "os_crash") == "os_crash"
    with pytest.raises(p3.Phase3Error):
        p3.require_retry_reason(2, None)
    with pytest.raises(p3.Phase3Error):
        p3.require_retry_reason(2, "bad_cost")


def test_training_command_matches_plan_v3_exact_flags():
    import train_rl
    parser = train_rl.build_parser()
    attempt_root = p3.DEFAULT_PHASE3_ROOT / "train" / "attempt1"

    cmd_n = p3.build_training_command(recipe="P3_N_sd", train_seed=150001, attempt_root=attempt_root, production=True)
    args_n = parser.parse_args(cmd_n[3:])
    assert args_n.episodes == 150 and args_n.eval_every == 50
    assert args_n.num_target_vehicles == 450 and args_n.num_random_vehicles == 150
    assert args_n.spawn_interval == 0.5 and args_n.eval_spawn_interval == 0.5
    assert args_n.min_policy_decisions == 800 and args_n.max_episodes_per_update == 4
    assert args_n.minibatch_size == 512 and args_n.include_signal_delay is True
    assert args_n.eval_seeds is None  # Omitted in prod -> default 31000-31039

    cmd_a = p3.build_training_command(recipe="P3_A_sd", train_seed=150011, attempt_root=attempt_root, production=True)
    args_a = parser.parse_args(cmd_a[3:])
    assert args_a.episodes == 300 and args_a.eval_every == 100
    assert args_a.num_target_vehicles == 225 and args_a.num_random_vehicles == 150
    assert args_a.spawn_interval == 1.0 and args_a.eval_spawn_interval == 1.0
    assert args_a.min_policy_decisions == 1000000 and args_a.max_episodes_per_update == 2
    assert args_a.minibatch_size == 256 and args_a.include_signal_delay is True
    assert args_a.eval_seeds is None

    # Cross-seed mixup refused
    with pytest.raises(p3.Phase3Error):
        p3.build_training_command(recipe="P3_N_sd", train_seed=150011, attempt_root=attempt_root, production=True)
    with pytest.raises(p3.Phase3Error):
        p3.build_training_command(recipe="P3_A_sd", train_seed=150001, attempt_root=attempt_root, production=True)


def test_spec_contract_and_descriptor_adapter_negative_controls():
    # Native A -> A requires allow_net_mismatch=False; cross-map A -> B requires True
    spec_aa = p3._spec_for_arm(
        arm_label="P3_A_sd", map_key="map_a_v1", purpose="p3_eval_a", stage="p3_2_eval_a",
        scenario_seed=160000, stratum="M", sumo_replicate=0,
        source_recipe="P3_A_sd", checkpoint="dummy.pt", train_seed=150011,
    )
    assert spec_aa.allow_net_mismatch is False
    p3._check_spec_contract(spec_aa, source_recipe="P3_A_sd", net_sha256=p3.ALLOWED_NETWORKS["map_a_v1"]["sha256"])

    spec_ab = p3._spec_for_arm(
        arm_label="P3_A_sd", map_key="map_b_v1", purpose="p3_eval_b", stage="p3_3_eval_b",
        scenario_seed=170000, stratum="M", sumo_replicate=0,
        source_recipe="P3_A_sd", checkpoint="dummy.pt", train_seed=150011,
    )
    assert spec_ab.allow_net_mismatch is True
    p3._check_spec_contract(spec_ab, source_recipe="P3_A_sd", net_sha256=p3.ALLOWED_NETWORKS["map_b_v1"]["sha256"])

    # Reference arm returns None from _build_phase3_descriptor immediately
    spec_ref = p3._spec_for_arm(
        arm_label="A3-sd", map_key="map_a_v1", purpose="p3_eval_a", stage="p3_2_eval_a",
        scenario_seed=160000, stratum="M", sumo_replicate=0,
    )
    assert spec_ref.arm == "A3" and spec_ref.include_signal_delay is True and spec_ref.allow_net_mismatch is False
    assert p3._build_phase3_descriptor(spec_ref, str(p3.REPO / p3.ALLOWED_NETWORKS["map_a_v1"]["path"]), source_recipe=None) is None

    # Wrong mismatch flag rejected
    bad_spec = mr.MultimapRunSpec.from_dict({**spec_aa.to_dict(), "allow_net_mismatch": True})
    with pytest.raises(p3.Phase3Error, match="allow_net_mismatch"):
        p3._check_spec_contract(bad_spec, source_recipe="P3_A_sd", net_sha256=p3.ALLOWED_NETWORKS["map_a_v1"]["sha256"])


def _synthetic_arm_rows(seeds, meta, shift: float, seed_sd: float = 1.0, rng_seed: int = 1):
    rng = np.random.default_rng(rng_seed)
    out = {}
    for s in seeds:
        soff = float(rng.normal(0.0, seed_sd)) if seed_sd > 0 else 0.0
        rows = []
        for sc, (st, dest) in sorted(meta.items()):
            base = 500.0 + (sc % 7) * 2.0 + shift + soff
            rows.append({
                "scenario_seed": sc, "stratum": st, "destination": dest, "sumo_replicate": 0,
                "mean_cost": base, "mean_cost_ts1": base, "mean_cost_ts2": base,
                "p90": base + 100.0, "stalled_veh_s": 2000.0, "bg_delay": 40.0,
                "teleports": 0.5, "unfinished": 0.0, "yielding_teleport_per_1k": max(0.0, 1.0 + shift * 0.05),
            })
        out[s] = rows
    return out


def test_independent_contrast_welch_degenerate_and_holm_mixed_directions():
    meta = {i: ("M" if i < 18 else ("L_2f" if i < 26 else "L_1f"), "D{}".format(i % 15)) for i in range(30)}
    weights = {"M": 0.6, "L_2f": 0.25, "L_1f": 0.15}
    seeds_a = list(range(150011, 150021))
    seeds_n = list(range(150001, 150011))

    # 1. Mixed-direction confirmatory family: clear benefit on A (-20s), clear harm on B (+20s)
    a_good = _synthetic_arm_rows(seeds_a, meta, shift=-20.0, seed_sd=2.0, rng_seed=11)
    n_base = _synthetic_arm_rows(seeds_n, meta, shift=0.0, seed_sd=2.0, rng_seed=12)
    a_bad = _synthetic_arm_rows(seeds_a, meta, shift=+20.0, seed_sd=2.0, rng_seed=13)

    ca = p3s.evaluate_independent_arm_contrast(
        a_good, n_base, "mean_cost", expected_seeds_a=seeds_a, expected_seeds_n=seeds_n,
        expected_scenarios_meta=meta, stratum_weights=weights, draws=1000, require_p2_replicates=False,
    )
    cb = p3s.evaluate_independent_arm_contrast(
        a_bad, n_base, "mean_cost", expected_seeds_a=seeds_a, expected_seeds_n=seeds_n,
        expected_scenarios_meta=meta, stratum_weights=weights, draws=1000, require_p2_replicates=False,
    )
    fam = p3s.evaluate_phase3_confirmatory_family({"map_a_v1": ca, "map_b_v1": cb})
    assert fam["maps"]["map_a_v1"]["classification"] == p3s.OUTCOME_BENEFIT
    assert fam["maps"]["map_b_v1"]["classification"] == p3s.OUTCOME_HARM
    assert fam["joint_classification"] == "MIXED_BENEFIT_A_HARM_B"

    # 2. Degenerate zero seed variance (V_W == 0) uses bootstrap-only fallback cleanly without NaN/crash
    a_zero = _synthetic_arm_rows(seeds_a, meta, shift=-10.0, seed_sd=0.0, rng_seed=21)
    n_zero = _synthetic_arm_rows(seeds_n, meta, shift=0.0, seed_sd=0.0, rng_seed=22)
    cz = p3s.evaluate_independent_arm_contrast(
        a_zero, n_zero, "mean_cost", expected_seeds_a=seeds_a, expected_seeds_n=seeds_n,
        expected_scenarios_meta=meta, stratum_weights=weights, draws=500, require_p2_replicates=False,
    )
    assert cz["inference_mode"] == "bootstrap_only_zero_seed_variance"
    assert cz["welch_df"] is None and np.isfinite(cz["p_two_sided"])


def test_safety_5e7_rounding_tolerance_and_advancement_rule():
    nyc_limits = json.loads((p3.REPO / "configurations" / "multimap" / "nyc_gate_limits.json").read_text(encoding="utf-8"))
    # Construct 40 scenarios x 225 controlled = 9,000 controlled trips with 10 yielding teleports = 1.111111111.../1k
    # Stored R0 limit is 1.111111 -> should PASS with 5e-7 tolerance, while 11 events (1.222222/1k) MUST FAIL!
    def _make_recs(ytel_total: int):
        recs = []
        for i in range(40):
            y = 1 if i < ytel_total else 0
            recs.append({
                "scenario_seed": 160000 + i, "sumo_replicate": 0,
                "clean_arrival_rate": 0.998, "unfinished_rate": 0.0, "live_conflicting_greens": 0,
                "counts": {f: (y if f == "yielding_teleport" else 0) for f in ms.EVENT_FAMILIES},
                "denominators": {f: (375 if f in ("collision", "emergency_stop", "emergency_braking") else 225) for f in ms.EVENT_FAMILIES},
            })
        return recs

    s_pass = p3s.evaluate_phase3_arm_safety({150011: _make_recs(10)}, nyc_limits, nyc_cell="R0")
    assert s_pass["pooled"]["ok"] is True and s_pass["per_seed_pass_count"] == 1

    s_fail = p3s.evaluate_phase3_arm_safety({150011: _make_recs(11)}, nyc_limits, nyc_cell="R0")
    assert s_fail["pooled"]["ok"] is False and s_fail["per_seed_pass_count"] == 0

    # Advancement withholds if yielding_vs_a3_sd CI crosses 0 (unresolved)
    adv_block = p3s.evaluate_advancement_decision(
        safety_a=s_pass,
        guardrails_vs_a3_sd={"overall_guardrail_status": "PASSED"},
        guardrails_vs_n={"overall_guardrail_status": "PASSED"},
        yielding_equal_vs_a3_sd={"recipe_ci_95": [-0.3, 0.1]},
    )
    assert adv_block["advance"] is False and "yielding_vs_a3_sd_not_established_or_worse" in adv_block["reasons"]

    adv_ok = p3s.evaluate_advancement_decision(
        safety_a=s_pass,
        guardrails_vs_a3_sd={"overall_guardrail_status": "PASSED"},
        guardrails_vs_n={"overall_guardrail_status": "PASSED"},
        yielding_equal_vs_a3_sd={"recipe_ci_95": [-0.6, -0.05]},
    )
    assert adv_ok["advance"] is True and adv_ok["reasons"] == []


def test_preflight_fast_smoke_and_sd_variance_extractor():
    vparams = p3.extract_phase2_sd_variance_params()
    assert 5.0 < vparams["seed_sd_a"] < 6.0 and 5.0 < vparams["seed_sd_b"] < 6.0

    mults = {"M": [2] * 20, "L_2f": [2] * 10, "L_1f": [2] * 5}
    w = {"M": 0.7, "L_2f": 0.2, "L_1f": 0.1}
    pre = p3s.run_phase3_preflight(
        mults, mults, w, w, variance_params=vparams, n_seeds=10, trials=40, draws=100, rng_seed=200005,
    )
    assert pre["trials"] == 40 and pre["draws"] == 100
    assert "base_global_null" in pre["cases"] and "stress_asymmetric_var_null" in pre["cases"]
    assert "power_report_only" in pre and "single_target_10s_a" in pre["power_report_only"]


def test_f1_to_f9_regression_hardening(tmp_path):
    # F8: Off-roster production seed 162499 and smoke seed 150000 in production spec rejected pre-execution
    spec_off_roster = p3._spec_for_arm(
        arm_label="A3-sd", map_key="map_a_v1", purpose="p3_eval_a", stage="p3_2_eval_a",
        scenario_seed=162499, stratum="M", sumo_replicate=0,
    )
    with pytest.raises(p3.Phase3Error, match="outside the frozen N=100 roster"):
        p3._check_spec_contract(
            spec_off_roster, source_recipe=None, net_sha256=p3.ALLOWED_NETWORKS["map_a_v1"]["sha256"],
        )

    smoke_a_ckpt = p3.DEFAULT_PHASE3_ROOT / "smoke" / "train_r1" / "1ba1e6df" / "P3_A_sd" / "seed150000" / "policy.best.pt"
    if smoke_a_ckpt.is_file():
        spec_smoke_in_prod = p3._spec_for_arm(
            arm_label="P3_A_sd", map_key="map_a_v1", purpose="p3_eval_a", stage="p3_2_eval_a",
            scenario_seed=160000, stratum="M", sumo_replicate=0,
            source_recipe="P3_A_sd", checkpoint=str(smoke_a_ckpt.relative_to(p3.REPO)), train_seed=150000,
        )
        with pytest.raises(p3.Phase3Error, match="train_seed"):
            p3._build_phase3_descriptor(
                spec_smoke_in_prod, str(p3.REPO / p3.ALLOWED_NETWORKS["map_a_v1"]["path"]),
                source_recipe="P3_A_sd",
            )

        # F1: Real Audit C offline execution succeeds on actual smoke checkpoint (tuple unpack works!)
        fake_manifest = {
            "manifest_sha256": "deadbeef",
            "entries": {
                "P3_A_sd_s150000_smoke": {
                    "recipe": "P3_A_sd",
                    "train_seed": 150000,
                    "checkpoint_path": str(smoke_a_ckpt.relative_to(p3.REPO)),
                }
            },
        }
        old_seeds = dict(p3.AUDIT_C_SEEDS)
        try:
            # Score 1 seed/map to verify end-to-end Audit C generation & scoring cleanly in <3s
            p3.AUDIT_C_SEEDS = {mk: (s[0],) for mk, s in old_seeds.items()}
            out_dir = p3.DEFAULT_PHASE3_ROOT / "tmp" / "pytest_audit_c_smoke"
            if out_dir.exists():
                import shutil
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                rep = p3.run_offline_audit_c(fake_manifest, phase3_root=out_dir)
                assert rep["ok"] is True
                for mk in p3.ALLOWED_NETWORKS:
                    assert rep["audit_c_actor_sensitivity"][mk]["P3_A_sd_s150000_smoke"]["choice_decisions"] > 0
            finally:
                import shutil
                if out_dir.exists():
                    shutil.rmtree(out_dir)
        finally:
            p3.AUDIT_C_SEEDS = old_seeds

    # F2: Incident classification accepts collision (time) and estop (raw_line), filters exact SUMO summary line ("Emergency Stops: 1"), flags unexplained
    inc_res = p3._audit_and_classify_incidents([
        {"kind": "collision", "run_dir": "a/b", "time": 120.0},
        {"kind": "emergency_stop", "run_dir": "a/b", "raw_line": "Warning: Vehicle 'v1' performs emergency stop."},
        {"kind": "emergency_stop", "run_dir": "a/b", "raw_line": "Emergency Stops: 1"},
    ])
    assert inc_res["all_classified"] is True and inc_res["total"] == 2 and inc_res["unexplained_count"] == 0
    inc_bad = p3._audit_and_classify_incidents([{"kind": "collision", "run_dir": "a/b", "time": None}])
    assert inc_bad["all_classified"] is False and inc_bad["unexplained_count"] == 1

    # F4: Active clock cap enforcement refuses dispatch > 18h
    clock_dir = p3.DEFAULT_PHASE3_ROOT / "tmp" / "pytest_clock_check"
    if clock_dir.exists():
        import shutil
        shutil.rmtree(clock_dir)
    (clock_dir / "protocol").mkdir(parents=True, exist_ok=True)
    try:
        (clock_dir / "protocol" / "active_clock.json").write_text(json.dumps({"total_active_seconds": 18.5 * 3600.0}), encoding="utf-8")
        with pytest.raises(p3.Phase3Error, match="hard cap exceeded"):
            p3._check_active_clock_before_dispatch(clock_dir)
    finally:
        import shutil
        if clock_dir.exists():
            shutil.rmtree(clock_dir)

    # F7: Guardrails expose holm_adjusted_upper >= one_sided_upper_95 and gate PASSED on holm_adjusted_upper_within_margin
    meta = {i: ("M" if i < 18 else ("L_2f" if i < 26 else "L_1f"), "D{}".format(i % 15)) for i in range(30)}
    weights = {"M": 0.6, "L_2f": 0.25, "L_1f": 0.15}
    seeds_a = list(range(150011, 150021))
    seeds_n = list(range(150001, 150011))
    a_r = _synthetic_arm_rows(seeds_a, meta, shift=-5.0, seed_sd=1.0, rng_seed=31)
    n_r = _synthetic_arm_rows(seeds_n, meta, shift=0.0, seed_sd=1.0, rng_seed=32)
    gres = p3s.evaluate_independent_guardrails_one_sided(
        a_r, n_r, expected_seeds_a=seeds_a, expected_seeds_n=seeds_n,
        expected_scenarios_meta=meta, stratum_weights=weights, draws=500, require_p2_replicates=False,
    )
    for m, rec in gres["guardrails"].items():
        assert "holm_adjusted_upper" in rec and "holm_adjusted_upper_within_margin" in rec
        assert rec["holm_adjusted_upper"] >= rec["one_sided_upper_95"] - 1e-9

