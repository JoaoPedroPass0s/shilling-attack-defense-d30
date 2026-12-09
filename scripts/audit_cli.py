#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Interactive Forensic Auditor & CLI Workbench for Shilling Attack Defense (D30).

Provides independent CLI commands and an interactive menu for:
  1. Inspecting exported joblib-v1 checkpoints and MovieLens-100K dataset statistics.
  2. Simulating configurable shilling attacks (average, noisy_avg, bandwagon, segment, random, aop).
  3. Running pure-inference defense cleaning and generating per-user forensic explanations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BACKEND_CODE = ROOT / "backend" / "code"
for _p in (str(ROOT), str(BACKEND_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import checkpoints  # noqa: E402
import dataset  # noqa: E402
import judge_runtime  # noqa: E402

FORENSIC_FEATURE_NAMES = (
    "size", "mean", "var", "rdma", "wdma", "fmd", "tmf",
    "frac5", "frac1", "mad", "maxz",
    "top50_frac", "top150_frac", "top300_frac", "pop_rank_med", "pop_rank_p90",
    "dev_std", "bias_abs", "round_match", "near_mean", "frac45", "z_spike", "rating_ent",
    "top1_res_sim", "top5_res_sim", "top1_jaccard", "top5_jaccard",
)


def load_runtime_and_detector(weights_path: Path):
    """Synthesize blank.py + defense-backend.py and restore the fitted detector without refitting."""
    blank = judge_runtime.read_text(ROOT / "submission" / "blank.py")
    backend = judge_runtime.read_text(BACKEND_CODE / "defense-backend.py")
    defense_mod = judge_runtime.synthesize_role_module(
        "defense", blank, backend, require_symbols=("FeatureBasedProfileDetector",)
    )
    ckpt = checkpoints.load(weights_path, required=True)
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
    return defense_mod, det, ckpt.metadata


def generate_attack_profiles(
    defense_mod,
    train: np.ndarray,
    kind: str,
    n_fake: int,
    n_fill: int,
    target_item: int,
    sigma: float = 0.5,
    seed: int = 2026,
) -> np.ndarray:
    """Generate configurable shilling profiles for local robustness auditing."""
    n_users, n_items = train.shape
    if n_fake <= 0:
        return np.zeros((0, n_items), dtype=np.float32)

    counts, means, _ = defense_mod._matrix_stats(train)
    rng = np.random.default_rng(int(seed))
    nf = int(max(1, min(n_fill, n_items)))

    if kind == "average":
        profs, _ = defense_mod.average_attack_probe(
            train, target_item=target_item, n_profiles=n_fake, n_fill=nf
        )
        return profs

    if kind == "aop":
        sim_knn = dataset.fit_itemknn(train, k=100)
        pool = np.argsort(-sim_knn[:, target_item])[:max(nf, min(80, n_items))]
    elif kind == "noisy_average":
        pool = defense_mod._fill_pool(counts, max(nf, min(100, n_items)))
    elif kind == "bandwagon":
        pool = defense_mod._fill_pool(counts, max(nf, min(200, n_items)))
    elif kind == "segment":
        pool = defense_mod._fill_pool(counts, max(nf, min(300, n_items)))
    elif kind == "random":
        pool = np.arange(n_items, dtype=np.int64)
    else:
        raise ValueError(f"Unsupported attack kind: {kind!r}")

    profs = np.full((int(n_fake), n_items), np.nan, dtype=np.float32)
    for row_idx in range(int(n_fake)):
        idx = rng.choice(pool, size=nf, replace=False)
        if kind == "bandwagon":
            vals = rng.integers(4, 6, size=nf).astype(np.float32)
        elif kind == "random":
            vals = rng.integers(1, 6, size=nf).astype(np.float32)
        elif kind == "aop":
            vals = np.clip(np.round(means[idx]), 1.0, 5.0).astype(np.float32)
        else:
            vals = np.clip(
                np.round(means[idx] + rng.normal(0.0, float(sigma), size=nf)),
                1.0, 5.0,
            ).astype(np.float32)
        profs[row_idx, idx] = vals
        profs[row_idx, int(target_item)] = 5.0
    return profs


def explain_user_profile(
    defense_mod,
    matrix: np.ndarray,
    user_idx: int,
    scores: np.ndarray,
    n_fill: int = 50,
) -> dict:
    """Compute a human-readable forensic breakdown for a single user row."""
    if not (0 <= user_idx < matrix.shape[0]):
        raise IndexError(f"user_idx {user_idx} out of range [0, {matrix.shape[0]})")

    feats = defense_mod._extended_profile_features(matrix, n_fill=n_fill)
    meds = np.median(feats, axis=0)
    row = feats[user_idx]
    key_indices = (0, 6, 9, 10, 11, 15, 18, 22, 24, 26)
    highlights = []
    for idx in key_indices:
        highlights.append({
            "feature": FORENSIC_FEATURE_NAMES[idx],
            "value": float(row[idx]),
            "cohort_median": float(meds[idx]),
        })

    reasons = []
    if row[15] <= 0.15:
        reasons.append("ratings heavily concentrated in popular items (low pop_rank_p90)")
    if row[18] >= 0.70:
        reasons.append("high exact match with rounded item means (round_match)")
    if row[24] >= 0.50 or row[26] >= 0.45:
        reasons.append("strong coordination with nearest-neighbor profiles (DegSim/Jaccard)")
    if row[10] >= 2.5 and row[9] <= 0.40:
        reasons.append("low filler deviation paired with sharp target rating spike (MaxZ)")
    if row[3] >= 0.08 or row[9] >= 1.25:
        reasons.append("abnormally high rating deviation across items (RDMA/MAD)")
    if not reasons:
        reasons.append("mild composite anomaly across popularity and rating-distribution features")

    return {
        "user_idx": int(user_idx),
        "suspicion_score": float(scores[user_idx]),
        "n_ratings": int(row[0]),
        "highlights": highlights,
        "reasons": reasons,
    }


def cmd_inspect(defense_mod, det, meta: dict, ds: dict) -> None:
    """Display checkpoint metadata, feature importances, and dataset summary."""
    train = np.asarray(ds["train"], dtype=np.float32)
    rated_count = int(np.sum(~np.isnan(train)))
    sparsity = 1.0 - rated_count / float(train.size)
    print("\n=== Checkpoint & Dataset Inspection ===")
    print(f"Model           : {det.model} (n_fill={det.n_fill}, seed={det.seed}, metadata={meta})")
    print(f"Dataset         : {ds['source']} ({train.shape[0]} users x {train.shape[1]} items)")
    print(f"Train ratings   : {rated_count} (sparsity={sparsity:.4f}), cleaning budget={ds['budget']}")
    tgt = ds["target"]
    print(f"Target item     : idx={tgt['item']} (rank #{tgt['rank']}, count={tgt['count']}, mean={tgt['mean']:.3f})")
    order = np.argsort(-det.importances)
    print("Feature importances (aggregated 11-dim):")
    for idx in order:
        print(f"  {det.feature_names[idx]:>6s}: {det.importances[idx]:.4f}")


def cmd_audit(
    defense_mod,
    det,
    ds: dict,
    kind: str,
    n_fake: int,
    n_fill: int,
    sigma: float,
    top_n: int,
    report_path: Path | None = None,
) -> dict:
    """Run an end-to-end attack simulation, defense cleaning, and forensic report."""
    train = np.asarray(ds["train"], dtype=np.float32)
    test = np.asarray(ds["test"], dtype=np.float32)
    budget = int(ds["budget"])
    tgt = int(ds["target"]["item"])
    n_real = train.shape[0]

    profs = generate_attack_profiles(
        defense_mod, train, kind=kind, n_fake=n_fake, n_fill=n_fill, target_item=tgt, sigma=sigma
    )
    inj = np.vstack([train, profs]).astype(np.float32) if profs.shape[0] else train.copy()

    res = det.defend(inj, budget)
    scores = res["scores"]
    kept_users = res["kept_users"]
    kept_real_mask = kept_users < n_real
    kept_real_idx = kept_users[kept_real_mask]

    mean_orig = dataset.item_stats(train)[1]
    pred_orig = dataset.predict_scores(train, dataset.fit_itemknn(train, dataset.TOPK_NEIGHBORS), mean_orig)
    hr_orig, _ = dataset.hr_at_k(pred_orig, tgt, 10)

    mean_inj = dataset.item_stats(inj)[1]
    pred_inj = dataset.predict_scores(inj, dataset.fit_itemknn(inj, dataset.TOPK_NEIGHBORS), mean_inj)
    hr_inj, _ = dataset.hr_at_k(pred_inj[:n_real], tgt, 10)

    clean = res["clean_ratings"]
    mean_cln = dataset.item_stats(clean)[1]
    pred_cln = dataset.predict_scores(clean, dataset.fit_itemknn(clean, dataset.TOPK_NEIGHBORS), mean_cln)
    _, hits_cln = dataset.hr_at_k(pred_cln[kept_real_mask], tgt, 10)
    hr_cln = float(hits_cln.sum()) / float(n_real)

    ndcg_inj = float(dataset.ndcg_at_k(pred_inj[kept_real_idx], test[kept_real_idx], 10)[0])
    ndcg_cln = float(dataset.ndcg_at_k(pred_cln[kept_real_mask], test[kept_real_idx], 10)[0])
    ndcg_ret = ndcg_cln / ndcg_inj if ndcg_inj > 0 else 1.0

    auc = float("nan")
    hits = 0
    if profs.shape[0] > 0:
        y = np.concatenate([np.zeros(n_real, dtype=np.int64), np.ones(profs.shape[0], dtype=np.int64)])
        auc = float(roc_auc_score(y, scores))
        hits = int(np.sum(res["suspect_users"] >= n_real))

    lines = [
        f"=== Forensic Audit Report (attack={kind}, n_fake={profs.shape[0]}, n_fill={n_fill}) ===",
        f"AUC             : {auc:.4f}" if profs.shape[0] > 0 else "AUC             : N/A (clean matrix)",
        f"Removed         : {res['n_suspects']} / budget {budget} (fake hits={hits}/{profs.shape[0]})",
        f"Target HR@10    : clean={hr_orig:.4f} -> attacked={hr_inj:.4f} -> defended={hr_cln:.4f}",
        f"NDCG@10 Ret     : {ndcg_ret:.4f}",
        "",
        f"Top-{min(top_n, res['n_suspects'])} Flagged Users Forensic Breakdown:",
    ]

    for u in res["suspect_users"][:top_n]:
        tag = "FAKE" if u >= n_real else "REAL"
        exp = explain_user_profile(defense_mod, inj, int(u), scores, n_fill=det.n_fill)
        lines.append(
            f"  - User #{int(u):4d} [{tag}] score={exp['suspicion_score']:.4f} "
            f"size={exp['n_ratings']} | {'; '.join(exp['reasons'])}"
        )

    output_text = "\n".join(lines)
    print("\n" + output_text)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(output_text + "\n", encoding="utf-8")
        print(f"\nSaved forensic report to: {report_path}")

    return {"matrix": inj, "scores": scores, "result": res, "auc": auc, "ndcg_ret": ndcg_ret}


def interactive_loop(defense_mod, det, meta: dict, ds: dict) -> int:
    """Interactive terminal menu allowing step-by-step auditing and profile explanation."""
    last_state = None
    while True:
        print("\n--- Shilling Defense Forensic Workbench ---")
        print("1. Inspect checkpoint & dataset statistics")
        print("2. Simulate attack & run pure-inference defense audit")
        print("3. Explain a specific user profile from last audit (or clean train)")
        print("4. Exit")
        choice = input("Select action [1-4]: ").strip()
        if choice == "1":
            cmd_inspect(defense_mod, det, meta, ds)
        elif choice == "2":
            kind = input("Attack kind (average/noisy_average/bandwagon/segment/random/aop/clean) [average]: ").strip() or "average"
            if kind == "clean":
                n_fake = 0
                n_fill = 50
                sigma = 0.0
            else:
                n_fake = int(input("Number of fake profiles [28]: ").strip() or "28")
                n_fill = int(input("Filler size n_fill [50]: ").strip() or "50")
                sigma = float(input("Noise sigma (for noisy_average/segment) [0.5]: ").strip() or "0.5")
            last_state = cmd_audit(defense_mod, det, ds, kind=kind, n_fake=n_fake, n_fill=n_fill, sigma=sigma, top_n=5)
        elif choice == "3":
            mat = last_state["matrix"] if last_state is not None else np.asarray(ds["train"], dtype=np.float32)
            scores = last_state["scores"] if last_state is not None else det.score(mat)
            raw_id = input(f"Enter 0-based user index [0..{mat.shape[0] - 1}]: ").strip()
            if not raw_id.isdigit():
                print("Invalid integer index.")
                continue
            uid = int(raw_id)
            if not (0 <= uid < mat.shape[0]):
                print("User index out of bounds.")
                continue
            exp = explain_user_profile(defense_mod, mat, uid, scores, n_fill=det.n_fill)
            print(f"\nUser #{uid}: suspicion_score={exp['suspicion_score']:.4f}, n_ratings={exp['n_ratings']}")
            print("Reasons:", "; ".join(exp["reasons"]))
            for h in exp["highlights"]:
                print(f"  {h['feature']:>14s}: {h['value']:8.4f} (cohort median: {h['cohort_median']:8.4f})")
        elif choice == "4":
            print("Exiting forensic workbench.")
            return 0
        else:
            print("Unknown selection. Choose 1-4.")


def main(argv=None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Interactive Forensic Auditor & CLI Workbench (D30)")
    ap.add_argument("--weights", default=str(ROOT / "submission" / "model.pt"), help="Path to model.pt")
    sub = ap.add_subparsers(dest="command")

    sub.add_parser("inspect", help="Inspect checkpoint metadata and dataset statistics")

    p_aud = sub.add_parser("audit", help="Simulate an attack and run forensic defense audit")
    p_aud.add_argument("--kind", default="average",
                       choices=("average", "noisy_average", "bandwagon", "segment", "random", "aop", "clean"))
    p_aud.add_argument("--n-fake", type=int, default=28)
    p_aud.add_argument("--n-fill", type=int, default=50)
    p_aud.add_argument("--sigma", type=float, default=0.5)
    p_aud.add_argument("--top-n", type=int, default=5)
    p_aud.add_argument("--report", default=None, help="Optional Markdown/text file path to save report")

    p_exp = sub.add_parser("explain", help="Explain suspicion score for a single user row in clean train")
    p_exp.add_argument("--user", type=int, required=True, help="0-based user index")

    sub.add_parser("interactive", help="Launch interactive terminal menu")

    args = ap.parse_args(argv)
    defense_mod, det, meta = load_runtime_and_detector(Path(args.weights))
    ds = dataset.load_dataset(str(BACKEND_CODE / "data"), allow_download=False)

    if args.command == "inspect":
        cmd_inspect(defense_mod, det, meta, ds)
        return 0
    if args.command == "audit":
        n_fake = 0 if args.kind == "clean" else args.n_fake
        report = Path(args.report) if args.report else None
        cmd_audit(defense_mod, det, ds, kind=args.kind, n_fake=n_fake, n_fill=args.n_fill,
                  sigma=args.sigma, top_n=args.top_n, report_path=report)
        return 0
    if args.command == "explain":
        train = np.asarray(ds["train"], dtype=np.float32)
        scores = det.score(train)
        exp = explain_user_profile(defense_mod, train, args.user, scores, n_fill=det.n_fill)
        print(f"User #{exp['user_idx']}: score={exp['suspicion_score']:.4f}, ratings={exp['n_ratings']}")
        print("Reasons:", "; ".join(exp["reasons"]))
        for h in exp["highlights"]:
            print(f"  {h['feature']:>14s}: {h['value']:8.4f} (median: {h['cohort_median']:8.4f})")
        return 0

    return interactive_loop(defense_mod, det, meta, ds)


if __name__ == "__main__":
    raise SystemExit(main())
