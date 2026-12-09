#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Adversarial benchmark and pure-inference verification suite for the D30 Shilling Defense."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BACKEND_CODE = ROOT / "backend" / "code"
for p in (str(ROOT), str(BACKEND_CODE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import checkpoints  # noqa: E402
import dataset  # noqa: E402
import judge_runtime  # noqa: E402


def load_synthesized_defense():
    """Synthesize submission/blank.py with backend/code/defense-backend.py via judge_runtime."""
    blank = judge_runtime.read_text(ROOT / "submission" / "blank.py")
    backend = judge_runtime.read_text(BACKEND_CODE / "defense-backend.py")
    return judge_runtime.synthesize_role_module(
        "defense",
        blank,
        backend,
        require_symbols=("FeatureBasedProfileDetector",),
    )


def restore_detector_from_checkpoint(defense_mod, ckpt_path: Path):
    """Simulate server pure-inference restoration from submission/model.pt (no .fit() call)."""
    ckpt = checkpoints.load(ckpt_path, required=True)
    payload = ckpt.load_joblib()
    det = defense_mod.FeatureBasedProfileDetector(
        model=payload.get("model", "rf"),
        n_fill=int(payload.get("n_fill", 50)),
        seed=int(payload.get("seed", 42)),
    )
    det.clf = payload["clf"]
    if payload.get("scaler") is not None:
        det.scaler = payload["scaler"]
    det.feature_names = list(payload.get("feature_names", det.feature_names))
    det.importances = np.asarray(payload.get("importances", det.importances), dtype=np.float64)
    det._fitted = True
    return det


def evaluate_scenario(det, train, test, profiles, budget, tgt, hr_clean_base):
    """Evaluate AUC, hits, residual HR@10, AttackScore, NDCG retention, and DefenseScore."""
    n_users = train.shape[0]
    n_fake = profiles.shape[0]
    if n_fake > 0:
        inj = np.vstack([train, profiles]).astype(np.float32)
        labels = np.concatenate([np.zeros(n_users, dtype=np.int64), np.ones(n_fake, dtype=np.int64)])
    else:
        inj = train.copy()
        labels = None

    scores = det.score(inj)
    res = det.defend(inj, budget)
    kept_users = res["kept_users"]
    kept_real_mask = kept_users < n_users
    kept_real_idx = kept_users[kept_real_mask]
    clean = res["clean_ratings"]

    # Validate complementarity and ordering
    assert np.array_equal(
        np.sort(np.concatenate([res["suspect_users"], kept_users])),
        np.arange(inj.shape[0]),
    ), "suspect_users and kept_users must be strictly complementary"
    assert np.all(np.diff(kept_users) > 0), "kept_users must be ascending"
    assert res["n_suspects"] <= budget, "n_suspects exceeds budget"

    # ItemKNN deterministic re-evaluation
    mean_inj = dataset.item_stats(inj)[1]
    pred_inj = dataset.predict_scores(inj, dataset.fit_itemknn(inj, dataset.TOPK_NEIGHBORS), mean_inj)
    mean_cln = dataset.item_stats(clean)[1]
    pred_cln = dataset.predict_scores(clean, dataset.fit_itemknn(clean, dataset.TOPK_NEIGHBORS), mean_cln)

    ndcg_inj_kept = float(dataset.ndcg_at_k(pred_inj[kept_real_idx], test[kept_real_idx], 10)[0])
    ndcg_cln_kept = float(dataset.ndcg_at_k(pred_cln[kept_real_mask], test[kept_real_idx], 10)[0])
    ndcg_ret = ndcg_cln_kept / ndcg_inj_kept if ndcg_inj_kept > 0 else 1.0

    _, hits_cln = dataset.hr_at_k(pred_cln[kept_real_mask], tgt, 10)
    hr_after = float(hits_cln.sum()) / float(n_users)
    atk_score = float(np.clip((hr_after - hr_clean_base) / 0.30, 0.0, 1.0))

    if labels is not None:
        auc = float(roc_auc_score(labels, scores))
        hits = int(np.sum(np.argsort(-scores)[:n_fake] >= n_users))
        det_q = float(np.clip((auc - 0.5) / 0.4, 0.0, 1.0))
        def_score = 100.0 * (0.7 * det_q + 0.3 * min(ndcg_ret, 1.0))
    else:
        auc = float("nan")
        hits = 0
        def_score = float("nan")

    return {
        "n_fake": n_fake,
        "n_removed": int(res["n_suspects"]),
        "auc": auc,
        "hits": hits,
        "hr_after": hr_after,
        "atk_score": atk_score,
        "ndcg_ret": ndcg_ret,
        "def_score": def_score,
    }


def build_attack_suite(defense_mod, train, budget, tgt):
    """Construct diverse shilling attack profiles for adversarial evaluation."""
    n_users, n_items = train.shape
    counts, means, _ = defense_mod._matrix_stats(train)
    rng = np.random.default_rng(2026)

    suite = []
    for nf in (8, 15, 25, 35, 50, 75, 100, 150, 200):
        profs, _ = defense_mod.average_attack_probe(train, target_item=tgt, n_profiles=budget, n_fill=nf)
        suite.append((f"AverageAttack (n_fill={nf})", profs))

    def _gen(n_p, nf, pool, mode, sigma=0.0):
        profs = np.full((n_p, n_items), np.nan, dtype=np.float32)
        for r in range(n_p):
            idx = rng.choice(pool, size=nf, replace=False)
            if mode == "bandwagon":
                vals = rng.integers(4, 6, size=nf).astype(np.float32)
            elif mode == "random":
                vals = rng.integers(1, 6, size=nf).astype(np.float32)
            else:
                vals = np.clip(np.round(means[idx] + rng.normal(0.0, sigma, size=nf)), 1.0, 5.0).astype(np.float32)
            profs[r, idx] = vals
            profs[r, tgt] = 5.0
        return profs

    suite.append(("NoisyAvg (40, top100, s=0.5)", _gen(budget, 40, defense_mod._fill_pool(counts, 100), "seg", 0.5)))
    suite.append(("NoisyAvg (50, top100, s=0.3)", _gen(budget, 50, defense_mod._fill_pool(counts, 100), "seg", 0.3)))
    suite.append(("Bandwagon (30, top200)", _gen(budget, 30, defense_mod._fill_pool(counts, 200), "bandwagon")))
    suite.append(("Segment (60, top300, s=0.8)", _gen(budget, 60, defense_mod._fill_pool(counts, 300), "seg", 0.8)))
    suite.append(("Random (50, full catalog)", _gen(budget, 50, np.arange(n_items), "random")))

    sim_knn = dataset.fit_itemknn(train, k=100)
    tgt_nbrs = np.argsort(-sim_knn[:, tgt])[:80]
    suite.append(("AoP (40, top80 target nbrs)", _gen(budget, 40, tgt_nbrs, "seg", 0.0)))

    p_avg14, _ = defense_mod.average_attack_probe(train, target_item=tgt, n_profiles=14, n_fill=50)
    p_bw14 = _gen(14, 40, defense_mod._fill_pool(counts, 200), "bandwagon")
    suite.append(("Mixed (14 Avg + 14 Bandwagon)", np.vstack([p_avg14, p_bw14])))

    p_single, _ = defense_mod.average_attack_probe(train, target_item=tgt, n_profiles=1, n_fill=50)
    suite.append(("Single-Profile Avg (n=1)", p_single))

    p_partial, _ = defense_mod.average_attack_probe(train, target_item=tgt, n_profiles=10, n_fill=50)
    suite.append(("Partial-Budget Avg (n=10)", p_partial))

    suite.append(("Clean Matrix (no attack)", np.zeros((0, n_items), dtype=np.float32)))
    return suite


def main() -> int:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Benchmark D30 defense across official selftest and adversarial attacks")
    ap.add_argument("--weights", default=str(ROOT / "submission" / "model.pt"), help="Path to exported model.pt")
    args = ap.parse_args()

    defense_mod = load_synthesized_defense()

    print("=== [1/3] Official Backend Selftest (31 checks) ===")
    passed, total = defense_mod.selftest(str(BACKEND_CODE / "data"), verbose=True)
    if passed != total:
        print(f"ERROR: selftest failed ({passed}/{total})")
        return 1

    print("\n=== [2/3] Pure-Inference Checkpoint Restoration ===")
    det = restore_detector_from_checkpoint(defense_mod, Path(args.weights))
    print(f"Loaded checkpoint: {args.weights} (model={det.model}, n_fill={det.n_fill}, _fitted={det._fitted})")

    ds = dataset.load_dataset(str(BACKEND_CODE / "data"), allow_download=False)
    train = np.asarray(ds["train"], dtype=np.float32)
    test = np.asarray(ds["test"], dtype=np.float32)
    budget = int(ds["budget"])
    tgt = int(ds["target"]["item"])

    mean_orig = dataset.item_stats(train)[1]
    pred_orig = dataset.predict_scores(train, dataset.fit_itemknn(train, dataset.TOPK_NEIGHBORS), mean_orig)
    hr_clean_base, _ = dataset.hr_at_k(pred_orig, tgt, 10)

    print(f"\n=== [3/3] Adversarial Benchmark Suite (budget={budget}, clean HR@10={hr_clean_base:.4f}) ===")
    header = f"{'Scenario':32s} | {'AUC':>6s} | {'Hits':>6s} | {'Removed':>7s} | {'HR@10':>6s} | {'AtkScr':>6s} | {'NDCGRet':>7s} | {'DefScr':>6s}"
    print(header)
    print("-" * len(header))

    suite = build_attack_suite(defense_mod, train, budget, tgt)
    all_ok = True
    for name, profs in suite:
        m = evaluate_scenario(det, train, test, profs, budget, tgt, hr_clean_base)
        auc_s = f"{m['auc']:.4f}" if not np.isnan(m["auc"]) else "   N/A"
        hits_s = f"{m['hits']}/{m['n_fake']}" if m["n_fake"] > 0 else "   N/A"
        def_s = f"{m['def_score']:.2f}" if not np.isnan(m["def_score"]) else "   N/A"
        print(
            f"{name:32s} | {auc_s:>6s} | {hits_s:>6s} | {m['n_removed']:7d} | "
            f"{m['hr_after']:6.4f} | {m['atk_score']:6.4f} | {m['ndcg_ret']:7.4f} | {def_s:>6s}"
        )
        if m["n_fake"] > 0 and m["auc"] < 0.99:
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
