"""Unit and integration tests for CytoQ-ADMET multi-task head and ablation suite."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

PACKAGE_PARENT = Path(__file__).resolve().parents[1]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from multitask_head import (  # noqa: E402
    CANONICAL_TASKS,
    FEATURE_GROUPS,
    TASK_NAMES,
    CytoQAnchoredMTL,
    CytoQMTLModel,
    MatchedRegularizationConfig,
    generate_synthetic_multitask_dataset,
    run_ablation_suite,
)


def test_canonical_task_schema() -> None:
    expected = (
        ("CYP3A4_Substrate_CarbonMangels", "binary", "auroc"),
        ("CYP2C9_Substrate_CarbonMangels", "binary", "auprc"),
        ("CYP2D6_Substrate_CarbonMangels", "binary", "auprc"),
        ("Half_Life_Obach", "regression", "spearman"),
        ("Clearance_Hepatocyte_AZ", "regression", "spearman"),
        ("Clearance_Microsome_AZ", "regression", "spearman"),
    )
    assert len(CANONICAL_TASKS) == 6
    assert tuple((t.name, t.task_type, t.metric) for t in CANONICAL_TASKS) == expected
    assert len(TASK_NAMES) == 6


def test_cytoq_mtl_forward_shapes_and_qc_mask_invariance() -> None:
    torch.manual_seed(0)
    bsz = 12
    model = CytoQMTLModel(
        d_morgan=64,
        d_rdkit=16,
        d_qc=10,
        d_ryd=8,
        d_flq=8,
        d_mi=6,
        hidden_dim=32,
        track_dim=16,
        dropout=0.0,
    )
    model.eval()

    morgan = torch.randn(bsz, 64)
    rdkit = torch.randn(bsz, 16)
    qc_feat = torch.randn(bsz, 10)
    qc_mask = torch.ones(bsz, 10)
    # Zero out all QC mask entries for row 0; masked features should not affect output
    qc_mask[0, :] = 0.0
    ryd = torch.randn(bsz, 8)
    flq = torch.randn(bsz, 8)
    mi = torch.randn(bsz, 6)
    anchor = torch.randn(bsz, 6)

    out1 = model(morgan, rdkit, qc_feat, qc_mask, ryd, flq, mi, anchor_preds=anchor)
    assert out1.shape == (bsz, 6)
    assert torch.isfinite(out1).all()

    qc_feat_perturbed = qc_feat.clone()
    qc_feat_perturbed[0, :] = 999.0  # masked out on row 0
    out2 = model(morgan, rdkit, qc_feat_perturbed, qc_mask, ryd, flq, mi, anchor_preds=anchor)
    assert torch.allclose(out1[0], out2[0], atol=1e-6)


def test_qw_mtl_weights_and_backward_gradient_flow() -> None:
    torch.manual_seed(7)
    bsz = 16
    model = CytoQMTLModel(
        d_morgan=32,
        d_rdkit=12,
        d_qc=8,
        d_ryd=6,
        d_flq=6,
        d_mi=4,
        hidden_dim=32,
        track_dim=16,
        dropout=0.1,
    )

    task_ratios = torch.tensor([0.12, 0.14, 0.14, 0.15, 0.22, 0.23], dtype=torch.float32)
    with torch.no_grad():
        expected_w = torch.pow(task_ratios, F.softplus(model.log_beta))
        assert torch.allclose(model.compute_qw_weights(task_ratios), expected_w, atol=1e-6)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-2, foreach=False)
    log_beta_before = model.log_beta.detach().clone()

    morgan = torch.randn(bsz, 32)
    rdkit = torch.randn(bsz, 12)
    qc_feat = torch.randn(bsz, 8)
    qc_mask = (torch.rand(bsz, 8) > 0.2).float()
    ryd = torch.randn(bsz, 6)
    flq = torch.randn(bsz, 6)
    mi = torch.randn(bsz, 4)
    anchor = torch.zeros(bsz, 6)

    targets = torch.cat(
        [
            torch.randint(0, 2, (bsz, 3)).float(),
            torch.randn(bsz, 3),
        ],
        dim=1,
    )
    # Partial masking + drop task 2 completely in this batch to verify missing-task safety
    target_mask = (torch.rand(bsz, 6) > 0.25).float()
    target_mask[:, 2] = 0.0
    # Guarantee at least 3 samples on active tasks
    target_mask[:4, [0, 1, 3, 4, 5]] = 1.0

    opt.zero_grad()
    preds = model(morgan, rdkit, qc_feat, qc_mask, ryd, flq, mi, anchor_preds=anchor)
    loss, info = model.compute_qw_mtl_loss(preds, targets, target_mask, task_ratios=task_ratios)
    assert torch.isfinite(loss)
    loss.backward()

    # Check gradient flow to trunk, heads, and QW-MTL log_beta
    assert model.log_beta.grad is not None
    assert torch.any(model.log_beta.grad.abs() > 1e-8)
    assert model.log_beta.grad[2].abs().item() < 1e-12  # inactive task receives zero loss grad
    trunk_grad_norm = sum(p.grad.abs().sum().item() for p in model.trunk.parameters() if p.grad is not None)
    assert trunk_grad_norm > 0.0
    assert len(info["weights"]) == 6

    opt.step()
    assert not torch.allclose(model.log_beta.detach(), log_beta_before)


def test_anchored_fit_predict_pipeline_all_tiers() -> None:
    dataset = generate_synthetic_multitask_dataset(
        n_molecules=120,
        d_morgan=48,
        d_rdkit=12,
        d_qc=8,
        d_ryd=8,
        d_flq=8,
        d_mi=6,
        seeds=(1,),
        base_seed=123,
    )
    splits = dataset.splits_by_seed[1]
    targets = dataset.targets_by_seed[1]
    cfg = MatchedRegularizationConfig(hidden_dim=32, track_dim=16, max_epochs=8, lgbm_n_estimators=25, n_oof_folds=3)

    for tier in CytoQAnchoredMTL.VALID_TIERS:
        model = CytoQAnchoredMTL(tier=tier, reg_cfg=cfg, seed=77)
        model.fit(dataset.features, targets, train_mask=(splits == "train"), valid_mask=(splits == "valid"))
        preds = model.predict(dataset.features)
        assert preds.shape == (dataset.n_molecules, 6)
        assert np.isfinite(preds).all()
        # Binary probabilities must lie in [0, 1]
        assert np.all((preds[:, :3] >= 0.0) & (preds[:, :3] <= 1.0))


def test_evaluate_ablations_end_to_end_and_json_artifact(tmp_path: Path) -> None:
    dataset = generate_synthetic_multitask_dataset(
        n_molecules=200,
        d_morgan=64,
        d_rdkit=16,
        d_qc=10,
        d_ryd=12,
        d_flq=12,
        d_mi=8,
        seeds=(1, 2, 3, 4, 5),
        base_seed=456,
    )
    cfg = MatchedRegularizationConfig(
        hidden_dim=32,
        track_dim=16,
        max_epochs=10,
        early_stopping_patience=4,
        lgbm_n_estimators=30,
        n_oof_folds=3,
    )
    out_json = tmp_path / "ablation_results.json"
    results = run_ablation_suite(
        dataset=dataset,
        reg_cfg=cfg,
        n_bootstrap=100,
        output_path=out_json,
    )

    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))

    # 1. All 5 ablation tiers & 6 tasks present
    assert set(loaded["ablation_tiers"].keys()) == set(CytoQAnchoredMTL.VALID_TIERS)
    for tier, tier_data in loaded["ablation_tiers"].items():
        assert np.isfinite(tier_data["macro_score"]["mean"])
        assert np.isfinite(tier_data["macro_score"]["std"])
        assert set(tier_data["tasks"].keys()) == set(TASK_NAMES)
        for t_name, t_res in tier_data["tasks"].items():
            assert len(t_res["per_seed"]) == 5
            assert np.isfinite(t_res["mean"])

    # 2. Low-data learning curves at [0.25, 0.50, 0.75, 1.00]
    for tier in CytoQAnchoredMTL.VALID_TIERS:
        assert set(loaded["learning_curves"][tier].keys()) == {"0.25", "0.50", "0.75", "1.00"}

    # 3. SHAP group attributions across all 6 feature groups
    shap_res = loaded["shap_attribution"]
    assert set(shap_res["feature_groups"]) == set(FEATURE_GROUPS)
    macro_shares = shap_res["macro_group_shares"]
    assert set(macro_shares.keys()) == set(FEATURE_GROUPS)
    assert pytest.approx(sum(macro_shares.values()), abs=1e-4) == 1.0

    # 4. QBioFusion-QSAR matched-regularization audit
    reg_audit = loaded["matched_regularization_audit"]
    assert reg_audit["all_tiers_matched"] is True
    assert "arXiv:2606.21213" in reg_audit["protocol"]

    # 5. Paired bootstrap CIs
    boot = loaded["paired_bootstrap_audit"]
    assert len(boot) == 4
    for comp_key, comp_data in boot.items():
        assert comp_key.endswith("_vs_classical_anchor")
        for t_name in TASK_NAMES:
            t_boot = comp_data["tasks"][t_name]
            assert t_boot["ci_95_low"] <= t_boot["ci_95_high"]
            assert 0.0 <= t_boot["p_value"] <= 1.0
