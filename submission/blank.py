from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Standalone fallback definitions when blank.py is imported or executed directly
# outside backend/code/defense-backend.py synthesis.
if "POWER_ITEMS" not in globals():
    POWER_ITEMS = 50
    FEATURE_NAMES = [
        "size", "mean", "var", "rdma", "wdma", "fmd",
        "tmf", "frac5", "frac1", "mad", "maxz",
    ]
    N_FEATURES = 11
    MODEL_CHOICES = ("rf", "logreg")
    DEFAULT_MODEL = "rf"
    DEFAULT_NEGATIVES = 300
    DEFAULT_PER_KIND = 60
    DEFAULT_SEED = 42
    RATING_MIN, RATING_MAX = 1.0, 5.0

if "_matrix_stats" not in globals():
    def _matrix_stats(matrix):
        M = np.asarray(matrix, dtype=np.float64)
        mask = ~np.isnan(M)
        counts = mask.sum(axis=0).astype(np.float64)
        filled = np.where(mask, np.nan_to_num(M, nan=0.0), 0.0)
        g = float(np.nanmean(M)) if mask.any() else 0.0
        means = np.where(counts > 0, filled.sum(axis=0) / np.maximum(counts, 1.0), g)
        return counts, means, g

if "profile_features" not in globals():
    def profile_features(matrix, n_fill=POWER_ITEMS):
        M = np.asarray(matrix, dtype=np.float64)
        if M.ndim != 2:
            raise ValueError("matrix 必须是二维评分矩阵，收到 shape=%s" % (M.shape,))
        n_users, n_items = M.shape
        counts, means, g = _matrix_stats(M)
        rated = ~np.isnan(M)

        order = np.argsort(-counts, kind="stable")
        pop = order[:int(max(0, min(n_fill, order.size)))].astype(np.int64)
        in_pop = np.zeros(n_items, dtype=bool)
        in_pop[pop] = True
        total = float(counts.sum())
        pop_share = max(float(counts[pop].sum() / total) if total > 0 else 0.0, 1e-12)

        X = np.zeros((n_users, N_FEATURES), dtype=np.float64)
        for u in range(n_users):
            idx = np.flatnonzero(rated[u])
            if idx.size == 0:
                continue
            r = M[u, idx]
            mu = means[idx]
            n = counts[idx]
            dev = np.abs(r - mu)
            size = float(idx.size)
            hit = in_pop[idx]
            n_hit = int(hit.sum())

            X[u, 0] = size
            X[u, 1] = float(r.mean())
            X[u, 2] = float(r.var())
            X[u, 3] = float(np.mean(dev / np.maximum(n, 1.0)))
            X[u, 4] = float(np.sum((n / max(total, 1e-12)) * dev))
            X[u, 5] = abs(float(r[hit].mean()) - g) if n_hit > 0 else 0.0
            X[u, 6] = (n_hit / size) / pop_share
            X[u, 7] = float(np.mean(r == 5.0))
            X[u, 8] = float(np.mean(r == 1.0))
            X[u, 9] = float(np.mean(dev))
            X[u, 10] = float(np.max(dev / (np.sqrt(np.abs(mu - g)) + 0.5)))
        return X, list(FEATURE_NAMES)

# 学生填空入口（防守方 · 基于画像特征的假用户检测器）
# 本题填 defense-blank.py；attack-blank.py 由攻击方填写（互不冲突）。
#
# **槽位映射**：学生实现顶层类
#     FeatureBasedProfileDetector(model="rf", n_fill=POWER_ITEMS, seed=42)
#         .fit(train, negatives=300, per_kind=60, verbose=False) -> self
#         .score(ratings) -> float64[n_users]（取值 [0,1]，越高越可疑）
#         .defend(ratings, budget) -> dict
#   · defense.py 的其余部分保留在 defense-backend.py。
#   · 不得继承/调用完整参考类代劳；不得 import defense.py 或 defense-backend.py。
#
# **defend 返回 schema**（逐键一致）
#     {"suspect_users": int64[n_suspects]（原始行号，按可疑度降序）,
#      "scores": float64[n_users], "clean_ratings": float32[kept, n_items],
#      "kept_users": int64[kept]（原始行号升序，与 suspect_users 严格互补）,
#      "threshold": float（被删行中最低可疑度；未删人时为 0.0）,
#      "n_suspects": int, "budget": int, "feature_names": list[str], "model": str,
#      "importances": float64[11]（和为 1）}

# Map the 16 extended behavioral features back to the 11 canonical feature buckets
# so exported `importances` keeps shape (11,) and sums to 1.0.
_EXTENDED_BUCKET_MAP = (
    6,   # top50_frac  -> tmf (popularity focus)
    6,   # top150_frac -> tmf
    6,   # top300_frac -> tmf
    6,   # pop_rank_med -> tmf
    6,   # pop_rank_p90 -> tmf
    9,   # dev_std     -> mad (rating deviation)
    5,   # bias_abs    -> fmd (filler mean shift)
    9,   # round_match -> mad
    9,   # near_mean   -> mad
    7,   # frac45      -> frac5 (high-rating ratio)
    10,  # z_spike     -> maxz (target spike)
    2,   # rating_ent  -> var (rating dispersion)
    4,   # top1_res_sim -> wdma (weighted deviation similarity)
    4,   # top5_res_sim -> wdma
    0,   # top1_jaccard -> size / overlap
    0,   # top5_jaccard -> size / overlap
)


def _extended_profile_features(matrix, n_fill=POWER_ITEMS):
    """Extract 27-dimensional attack-invariant profile features from an observed rating matrix.

    Combines the 11 canonical features from ``profile_features`` with 16 unsupervised
    domain signals computed solely from the observed matrix:
      - Multi-scale popularity concentration (top-50/150/300 ratios, median & p90 pop rank)
      - Item-mean conformity & residual dispersion (dev_std, bias_abs, exact rounded-mean
        match fraction, near-mean fraction, frac45, standardized target spike, entropy)
      - Coordinated group similarity (DegSim top-1/top-5 residual cosine similarity and
        rated-item Jaccard overlap)
    """
    base_X, _ = profile_features(matrix, n_fill=n_fill)
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("matrix 必须是二维评分矩阵，收到 shape=%s" % (M.shape,))

    n_users, n_items = M.shape
    if n_users == 0:
        return np.zeros((0, N_FEATURES + len(_EXTENDED_BUCKET_MAP)), dtype=np.float64)

    counts, means, _ = _matrix_stats(M)
    rated = ~np.isnan(M)

    order = np.argsort(-counts, kind="stable")
    pop_rank = np.empty(n_items, dtype=np.float64)
    if n_items > 0:
        pop_rank[order] = np.arange(n_items, dtype=np.float64) / max(n_items - 1, 1)

    in50 = np.zeros(n_items, dtype=bool)
    in150 = np.zeros(n_items, dtype=bool)
    in300 = np.zeros(n_items, dtype=bool)
    if n_items > 0:
        in50[order[:min(50, n_items)]] = True
        in150[order[:min(150, n_items)]] = True
        in300[order[:min(300, n_items)]] = True

    round_means = np.clip(np.round(means), RATING_MIN, RATING_MAX)

    diff_m = np.where(rated, M - means[None, :], 0.0)
    item_var = np.where(counts > 1, (diff_m ** 2).sum(axis=0) / np.maximum(counts, 1.0), 1.0)
    item_std = np.sqrt(np.maximum(item_var, 0.25))

    if n_users > 1 and n_items > 0:
        norms = np.linalg.norm(diff_m, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        r_norm = diff_m / norms
        sim = r_norm @ r_norm.T
        np.fill_diagonal(sim, -1.0)
        k_nb = min(5, n_users - 1)
        sim_sorted = np.sort(sim, axis=1)
        top1_sim = sim_sorted[:, -1]
        top5_sim = sim_sorted[:, -k_nb:].mean(axis=1)

        bin_rated = rated.astype(np.float32)
        inter = bin_rated @ bin_rated.T
        deg = bin_rated.sum(axis=1, keepdims=True)
        union = np.maximum(deg + deg.T - inter, 1.0)
        jacc = inter / union
        np.fill_diagonal(jacc, -1.0)
        jacc_sorted = np.sort(jacc, axis=1)
        top1_jacc = jacc_sorted[:, -1]
        top5_jacc = jacc_sorted[:, -k_nb:].mean(axis=1)
    else:
        top1_sim = np.zeros(n_users, dtype=np.float64)
        top5_sim = np.zeros(n_users, dtype=np.float64)
        top1_jacc = np.zeros(n_users, dtype=np.float64)
        top5_jacc = np.zeros(n_users, dtype=np.float64)

    extra = np.zeros((n_users, len(_EXTENDED_BUCKET_MAP)), dtype=np.float64)
    for u in range(n_users):
        idx = np.flatnonzero(rated[u])
        if idx.size == 0:
            continue
        r = M[u, idx]
        mu = means[idx]
        dev = r - mu
        abs_dev = np.abs(dev)
        z = abs_dev / item_std[idx]
        pr = pop_rank[idx]

        top50_f = float(in50[idx].mean())
        top150_f = float(in150[idx].mean())
        top300_f = float(in300[idx].mean())
        pr_med = float(np.median(pr))
        pr_p90 = float(np.percentile(pr, 90))

        dev_std = float(np.std(dev))
        bias_abs = abs(float(np.mean(dev)))
        round_match = float(np.mean(r == round_means[idx]))
        near_mean = float(np.mean(abs_dev <= 0.6))
        frac45 = float(np.mean(r >= 4.0))
        z_spike = (float(np.max(z)) - float(np.median(z))) / (float(np.mean(z)) + 0.1)

        probs = np.array([np.mean(r == s) for s in (1.0, 2.0, 3.0, 4.0, 5.0)], dtype=np.float64)
        probs = probs[probs > 0.0]
        ent = float(-np.sum(probs * np.log(probs)) / np.log(5.0)) if probs.size else 0.0

        extra[u] = (
            top50_f, top150_f, top300_f, pr_med, pr_p90,
            dev_std, bias_abs, round_match, near_mean, frac45, z_spike, ent,
            float(top1_sim[u]), float(top5_sim[u]),
            float(top1_jacc[u]), float(top5_jacc[u]),
        )

    X = np.hstack([base_X, extra])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _simulate_diverse_training(train, negatives=DEFAULT_NEGATIVES, per_kind=DEFAULT_PER_KIND,
                               n_fill=POWER_ITEMS, seed=DEFAULT_SEED):
    """Build multi-regime training data using only random/bandwagon/segment historical attacks.

    Strictly follows the threat model: target items are drawn uniformly at random across
    the catalog, and AverageAttack is never used during training. Varying filler sizes,
    candidate pools, and noise scales prevents overfitting to a fixed filler size (e.g. 50).
    """
    train_arr = np.asarray(train, dtype=np.float32)
    if train_arr.ndim != 2:
        raise ValueError("train 必须是二维评分矩阵，收到 shape=%s" % (train_arr.shape,))
    n_users, n_items = train_arr.shape
    if n_users == 0 or n_items == 0:
        return np.zeros((0, N_FEATURES + len(_EXTENDED_BUCKET_MAP)), dtype=np.float64), np.zeros(0, dtype=np.int64)

    counts, means, _ = _matrix_stats(train_arr)
    order = np.argsort(-counts, kind="stable")
    rng = np.random.default_rng(int(seed))

    base_sizes = (8, 15, 25, 35, int(max(1, n_fill)), 75, 100, 140)
    fill_sizes = [min(s, n_items) for s in base_sizes]
    n_per_kind = max(1, int(per_kind)) * 3

    rows = []
    for kind in ("random", "bandwagon", "segment"):
        for j in range(n_per_kind):
            nf = int(fill_sizes[j % len(fill_sizes)])
            target = int(rng.integers(0, n_items))
            if kind == "random":
                idx = rng.choice(n_items, size=nf, replace=False)
                vals = rng.integers(1, 6, size=nf).astype(np.float32)
            elif kind == "bandwagon":
                psz = int(rng.choice((60, 100, 200, 300)))
                pool = order[:max(nf, min(psz, n_items))]
                idx = rng.choice(pool, size=nf, replace=False)
                vals = rng.integers(4, 6, size=nf).astype(np.float32)
            else:
                psz = int(rng.choice((60, 100, 200, 400)))
                sigma = float(rng.choice((0.35, 0.6, 0.85, 1.15)))
                pool = order[:max(nf, min(psz, n_items))]
                idx = rng.choice(pool, size=nf, replace=False)
                vals = np.clip(
                    np.round(means[idx] + rng.normal(0.0, sigma, size=nf)),
                    RATING_MIN, RATING_MAX,
                ).astype(np.float32)

            row = np.full(n_items, np.nan, dtype=np.float32)
            row[idx] = vals
            row[target] = 5.0
            rows.append(row)

    n_pos = len(rows)
    matrix = np.vstack([train_arr, np.asarray(rows, dtype=np.float32)])
    feats = _extended_profile_features(matrix, n_fill=n_fill)

    n_neg = int(min(n_users, max(int(negatives), n_users))) if int(negatives) > 0 else 0
    if n_neg == n_users:
        neg_idx = np.arange(n_users, dtype=np.int64)
    elif n_neg > 0:
        rng_neg = np.random.default_rng(int(seed) + 1)
        neg_idx = np.sort(rng_neg.choice(n_users, size=n_neg, replace=False))
    else:
        neg_idx = np.zeros(0, dtype=np.int64)

    X = np.vstack([feats[neg_idx], feats[n_users:]])
    y = np.concatenate([np.zeros(neg_idx.size, dtype=np.int64), np.ones(n_pos, dtype=np.int64)])
    return X, y


class FeatureBasedProfileDetector:
    """基于多尺度画像特征与群体协同信号的假用户检测器（D30 防守方）。

    用法::

        det = FeatureBasedProfileDetector(model="rf", seed=42).fit(train)
        res = det.defend(injected_matrix, budget=28)
        clean = res["clean_ratings"]
        kept  = res["kept_users"]
    """

    MIN_SUSPICION_SCORE = 0.44

    def __init__(self, model=DEFAULT_MODEL, n_fill=POWER_ITEMS, seed=DEFAULT_SEED):
        if model not in MODEL_CHOICES:
            raise ValueError("model 必须是 %s 之一，收到 %r" % (list(MODEL_CHOICES), model))
        self.model = model
        self.n_fill = int(n_fill)
        self.seed = int(seed)
        self.feature_names = list(FEATURE_NAMES)
        self.importances = np.full(N_FEATURES, 1.0 / N_FEATURES, dtype=np.float64)
        self._fitted = False
        self._train_info = {}
        if model == "rf":
            self.clf = RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced",
                random_state=self.seed,
                n_jobs=1,
            )
        else:
            self.clf = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=self.seed)),
            ])

    # -- 训练 ---------------------------------------------------------------
    def fit(self, train, negatives=DEFAULT_NEGATIVES, per_kind=DEFAULT_PER_KIND, verbose=False):
        """用多尺度历史攻击模拟样本 + 真实用户负样本训练分类器，返回 self。"""
        X, y = _simulate_diverse_training(
            train,
            negatives=negatives,
            per_kind=per_kind,
            n_fill=self.n_fill,
            seed=self.seed,
        )
        if X.shape[0] == 0 or len(np.unique(y)) < 2:
            raise ValueError("训练集为空或只有单一类别，无法训练检测器")

        self.clf.fit(X, y)
        self.feature_names = list(FEATURE_NAMES)
        self._fitted = True
        self._train_info = {
            "n_samples": int(X.shape[0]),
            "n_pos": int(np.sum(y == 1)),
            "n_neg": int(np.sum(y == 0)),
            "negatives": int(negatives),
            "per_kind": int(per_kind),
            "n_raw_features": int(X.shape[1]),
        }
        self.importances = self._compute_importances()
        if verbose:
            order = np.argsort(-self.importances)
            print("[defense] fit complete: %d samples (pos %d / neg %d), model=%s"
                  % (self._train_info["n_samples"], self._train_info["n_pos"],
                     self._train_info["n_neg"], self.model))
            print("[defense] top-5 features: "
                  + ", ".join("%s=%.3f" % (self.feature_names[i], self.importances[i]) for i in order[:5]))
        return self

    def _compute_importances(self):
        """将 27 维模型特征重要性聚合映射到 11 维规范特征桶并归一化到和为 1。"""
        est = self.clf
        if isinstance(est, Pipeline):
            raw = np.abs(np.ravel(est.named_steps["clf"].coef_)).astype(np.float64)
        else:
            raw = np.asarray(est.feature_importances_, dtype=np.float64)

        agg = np.zeros(N_FEATURES, dtype=np.float64)
        base_n = min(N_FEATURES, raw.size)
        agg[:base_n] = raw[:base_n]
        for offset, bucket in enumerate(_EXTENDED_BUCKET_MAP):
            idx = N_FEATURES + offset
            if idx < raw.size:
                agg[bucket] += raw[idx]

        total = float(agg.sum())
        return agg / total if total > 0.0 else np.full(N_FEATURES, 1.0 / N_FEATURES, dtype=np.float64)

    # -- 打分 ---------------------------------------------------------------
    def score(self, ratings):
        """给 ratings 的每一行画像打连续可疑度分数，返回 (n_users,) float64（取值 [0, 1]，越高越可疑）。"""
        if not self._fitted:
            raise RuntimeError("检测器尚未训练，请先调用 fit(train)")
        ratings_arr = np.asarray(ratings)
        if ratings_arr.ndim != 2:
            raise ValueError("ratings 必须是二维评分矩阵，收到 shape=%s" % (ratings_arr.shape,))
        if ratings_arr.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)

        X = _extended_profile_features(ratings_arr, n_fill=self.n_fill)
        expected_features = getattr(self.clf, "n_features_in_", X.shape[1])
        if expected_features == N_FEATURES and X.shape[1] != N_FEATURES:
            X = X[:, :N_FEATURES]

        scaler = getattr(self, "scaler", None)
        if scaler is not None and not isinstance(self.clf, Pipeline):
            X = scaler.transform(X)

        classes = np.asarray(self.clf.classes_)
        pos = int(np.flatnonzero(classes == 1)[0]) if np.any(classes == 1) else int(classes.size - 1)
        proba = np.asarray(self.clf.predict_proba(X)[:, pos], dtype=np.float64).ravel()
        empty_rows = ~np.any(~np.isnan(ratings_arr), axis=1)
        if np.any(empty_rows):
            proba[empty_rows] = 0.0
        return proba

    # -- 清理 ---------------------------------------------------------------
    def defend(self, ratings, budget):
        """按可疑度降序删除最多 budget 个高可疑度用户，返回清理结果字典（规范 3.4）。"""
        ratings = np.asarray(ratings)
        if ratings.ndim != 2:
            raise ValueError("ratings 必须是二维评分矩阵，收到 shape=%s" % (ratings.shape,))
        n_users = ratings.shape[0]
        budget = int(max(0, budget))
        scores = self.score(ratings)

        k = int(min(budget, n_users))
        if k > 0:
            order = np.argsort(-scores, kind="stable")
            top_k = order[:k]
            flagged = top_k[scores[top_k] >= float(self.MIN_SUSPICION_SCORE)]
            suspect = np.sort(flagged)
            suspect = suspect[np.argsort(-scores[suspect], kind="stable")].astype(np.int64)
        else:
            suspect = np.zeros(0, dtype=np.int64)

        keep_mask = np.ones(n_users, dtype=bool)
        keep_mask[suspect] = False
        kept_users = np.flatnonzero(keep_mask).astype(np.int64)
        clean = ratings[kept_users].copy()
        threshold = float(scores[suspect[-1]]) if suspect.size else 0.0

        return {
            "suspect_users": suspect,
            "scores": scores,
            "clean_ratings": clean,
            "kept_users": kept_users,
            "threshold": threshold,
            "n_suspects": int(suspect.size),
            "budget": budget,
            "feature_names": list(self.feature_names),
            "model": self.model,
            "importances": np.asarray(self.importances, dtype=np.float64),
        }


if __name__ == "__main__" and "average_attack_probe" not in globals():
    import os
    import subprocess
    import sys
    from pathlib import Path

    _root = Path(__file__).resolve().parent.parent
    _trainer = _root / "student" / "local_train_reco30.py"
    _out = _root / "submission" / "model.pt"
    if _trainer.exists():
        _env = dict(os.environ)
        _env["PYTHONIOENCODING"] = "utf-8"
        raise SystemExit(
            subprocess.call(
                [sys.executable, str(_trainer), "--problem", "D30", "--out", str(_out)],
                env=_env,
            )
        )
    print("FeatureBasedProfileDetector loaded. Use student/local_train_reco30.py to train and export model.pt.")
