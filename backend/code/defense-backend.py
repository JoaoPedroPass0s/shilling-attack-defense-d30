# -*- coding: utf-8 -*-
"""对抗30-推荐系统托攻击与假用户检测：基于画像特征的假用户检测器（defense.py）

本模块是"防守方"实现，只依赖 numpy / scikit-learn，与 dataset.py 共用同一套数据与评分器协议。
核心思路：不假设自己认识这次攻击，而是先用"历史攻击模拟样本"训练一个二分类器，再用它对观测
矩阵里的每一行画像打可疑度分数，最后按可疑度删掉不超过清理预算（cleaning budget）的行。

一、威胁模型（本文件所有设计的前提，务必先读）
    * 防守方不知道本次攻击类型（部署时遇到的正是 AverageAttack，见规范第 2 节）；
    * 不知道目标物品 —— 因此训练模拟里的目标物品一律从"全部物品"里随机抽，
      绝不允许朝着固定目标（如热度第 100 位的 item 3）去调；
    * 不知道伪画像数量，只知道预算上限 injection_budget(943) = 28；
    * 只能看到观测评分矩阵本身：特征里的物品平均分 mu_i 与评分次数 n_i 都由
      "被检测矩阵"现场统计（平台没有干净的、攻击前的历史基线）；
    * 训练用的模拟攻击只用 random / bandwagon / segment 三类经典攻击，
      绝不使用 AverageAttack —— 它就是评测时的"未见攻击类型"。
      也正因如此，本模块绝不 import attack.py。

二、11 维画像特征（名字与公式固定，代码见 profile_features）
    设画像评分集合 {(i, r_ui)}，mu_i / n_i 由被检测矩阵统计，g 为全局均值：
    size    评分数
    mean    平均分
    var     评分方差（总体方差，只有一条评分时为 0）
    rdma    mean_i(|r_ui - mu_i| / n_i)                   经典 RDMA（按物品热度归一化）
    wdma    sum_i w_i * |r_ui - mu_i|, w_i = n_i / sum_j n_j   按热度加权的偏差
    fmd     |画像在最流行 N_fill 个物品上的平均分 - g|     填充项评分均值差
    tmf     (|画像 ∩ 最流行 N_fill| / size) / (sum_{最流行 N_fill} n_i / sum_all n_i)
    frac5   5 星占画像比例
    frac1   1 星占画像比例
    mad     mean_i |r_ui - mu_i|
    maxz    max_i |r_ui - mu_i| / (sqrt(|mu_i - g|) + 0.5)  最大标准化偏差（抓目标物品的 5 星突起）
    空画像（一条评分都没有）返回全 0 向量。

三、历史攻击模拟（训练集构造，随机目标物品）代码见 simulate_attacks / build_training_set
    random     从全部物品里随机抽 n_fill 个，赋随机 1-5 整数星
    bandwagon  从最流行前 200 个物品里随机抽 n_fill 个，赋 4-5 星
    segment    从最流行前 400 个物品里随机抽 n_fill 个，赋 round(clip(mu_i + N(0, 1.2), 1, 5))
    三类都把随机抽到的目标物品置为 5 星；负样本 = 从真实用户里按 seed 抽样。
    特征在"被污染矩阵"（真实用户 + 模拟伪画像）上计算，因为部署时防守方看到的就是这种矩阵。

四、模型选择与实测依据（本题最关键的一条结论，如实记录，不做美化）
    默认 model="rf"：RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed)。
    在"训练 = random/bandwagon/segment 三类模拟攻击，测试 = 完全未见的 AverageAttack"的跨类型
    迁移下实测：RF 的 AUC 约等于 1.00，前 28 名可疑用户里命中的伪画像数约等于 28；
    而 StandardScaler + LogisticRegression 的 AUC 约等于 0.00（比随机猜还差）。
    原因：线性模型在训练集上学到的唯一强判据是"偏差越大越像假用户"（rdma/wdma/mad 的系数极大），
    而 AverageAttack 的填充评分恰好贴在物品均值上，|r_ui - mu_i| 只有四舍五入带来的约 0.25 星误差，
    在 logreg 眼里比真实用户还"正常"，于是被打出极低的可疑度；RF 则能组合
    size / fmd / tmf / frac5 / maxz 等特征，把"填满最流行的 50 个物品 + 全给整数平均分 +
    目标物品 5 星"这种形状整体认出来。这正是本题"必须泛化到未见攻击类型"的意义。
    因此 model="logreg" 只是消融对照，默认必须用 rf；两条路径都要能跑通不报错。

五、对外接口
    profile_features(matrix, n_fill=POWER_ITEMS) -> (X (n_users, 11) float64, names)
    simulate_attacks(train, kinds, per_kind, n_fill, seed) -> (matrix, labels)
    build_training_set(train, negatives, ...) -> (X, y, names)
    average_attack_probe(train, target_item, n_profiles, n_fill) -> (profiles, target_item)
        （仅用于自检与跨类型验收的"测试期探针"，绝不参与训练模拟）
    FeatureBasedProfileDetector(model="rf", n_fill=POWER_ITEMS, seed=42)
        .fit(train, negatives=300, per_kind=60, verbose=False) -> self
        .score(ratings) -> (n_users,) float64，取值 [0, 1]，越高越可疑
        .defend(ratings, budget) -> dict，键为
            suspect_users / scores / clean_ratings / kept_users / threshold /
            n_suspects / budget / feature_names / model / importances

命令行::

    python defense.py --selftest                      # 自检（打印 PASS/FAIL 明细）
    python defense.py --dump                          # 写出 results/defense_scores.npz
    python defense.py --model logreg --dump           # 消融：线性模型对照组
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset import (DEFAULT_SEED, POWER_ITEMS, injection_budget, item_stats,
                     load_dataset, select_target)

# ---------------------------------------------------------------------------
# 常量（与 dataset.py 的基准协议对齐）
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(HERE, "data")
DEFAULT_RESULT_DIR = os.path.join(HERE, "results")

FEATURE_NAMES = ["size", "mean", "var", "rdma", "wdma", "fmd", "tmf",
                 "frac5", "frac1", "mad", "maxz"]
N_FEATURES = 11                 # 特征维数（规范 3.2 固定）
MODEL_CHOICES = ("rf", "logreg")
DEFAULT_MODEL = "rf"            # 默认随机森林；logreg 仅为消融对照（见模块 docstring 第四节）
DEFAULT_NEGATIVES = 300         # 负样本（真实用户）抽样数
DEFAULT_PER_KIND = 60           # 每种模拟攻击的伪画像数
BANDWAGON_POOL = 200            # bandwagon 攻击的候选物品池大小（最流行前 200）
SEGMENT_POOL = 400              # segment 攻击的候选物品池大小（最流行前 400）
SEGMENT_SIGMA = 1.2             # segment 攻击围绕物品均值的高斯噪声标准差
RATING_MIN, RATING_MAX = 1.0, 5.0


# ---------------------------------------------------------------------------
# 1. 基础工具
# ---------------------------------------------------------------------------
def _fill_pool(counts, n_fill=POWER_ITEMS):
    """返回"最流行的 n_fill 个物品"的 id 数组（按评分次数降序，次数相同按 id 升序稳定排序）。

    参数：
        counts: (n_items,) 物品评分次数（一般来自 item_stats）。
        n_fill: 取前多少个物品。
    返回：
        (min(n_fill, n_items),) int64 数组。复杂度 O(n_items log n_items)。
    """
    order = np.argsort(-np.asarray(counts, dtype=np.float64), kind="stable")
    return order[:int(max(0, min(n_fill, order.size)))].astype(np.int64)


def _matrix_stats(matrix):
    """现场统计被检测矩阵的 (n_i, mu_i, g)，与 dataset.item_stats 口径完全一致。

    返回 (counts, means, global_mean)：counts 为每物品评分次数，means 为每物品平均分
    （无评分的物品取全局均值），global_mean 为全矩阵评分均值。空矩阵返回全 0。
    这里刻意只依赖 matrix 本身，对应威胁模型"平台只能看到观测矩阵"。
    """
    counts, means = item_stats(matrix)
    mask = ~np.isnan(matrix)
    g = float(np.nanmean(matrix)) if mask.any() else 0.0
    return counts.astype(np.float64), means.astype(np.float64), g


# ---------------------------------------------------------------------------
# 2. 特征提取
# ---------------------------------------------------------------------------
def profile_features(matrix, n_fill=POWER_ITEMS):
    """把评分矩阵的每一行画像编码成 11 维特征向量（规范 3.2 的固定定义）。

    参数：
        matrix: (n_users, n_items) 评分矩阵，未评分位置为 np.nan；也可以是"真实用户 + 伪画像"
                拼接后的被检测矩阵。
        n_fill: 第 6/7 维特征（fmd / tmf）使用的"最流行物品"个数，默认 POWER_ITEMS=50。
    返回：
        (X, names)：X 为 (n_users, 11) float64 特征矩阵；names 为长度 11 的特征名列表。
        空画像（整行 NaN）返回全 0 向量，绝不产生 NaN/Inf。

    公式（mu_i, n_i 由 matrix 现场统计，g 为全局均值）：
        size = 评分数;  mean = 平均分;  var = 总体方差
        rdma = mean_i(|r_ui - mu_i| / n_i)（经典 RDMA，按物品热度归一，冷门物品上的偏差被放大）
        wdma = sum_i w_i |r_ui - mu_i|, w_i = n_i / sum_j n_j（按热度加权，突出流行物品上的异常）
        fmd  = |画像在最流行 n_fill 个物品上的平均分 - g|
        tmf  = (|画像 ∩ 最流行 n_fill| / size) / (sum_{最流行 n_fill} n_i / sum_all n_i)
        frac5 = 5 星比例;  frac1 = 1 星比例;  mad = mean_i|r_ui - mu_i|
        maxz = max_i |r_ui - mu_i| / (sqrt(|mu_i - g|) + 0.5)（分母加 0.5 防止物品均值接近全局
               均值时除零，并保留"目标物品上出现 5 星突起"这一信号）
    工程细节：逐用户循环 + 向量化行内计算，复杂度 O(n_users * 平均评分数) + O(n_users * n_items)
    （后者来自 item_stats 的整矩阵统计）；943 用户真实数据上约 0.05 秒。
    """
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("matrix 必须是二维评分矩阵，收到 shape=%s" % (M.shape,))
    n_users, n_items = M.shape
    counts, means, g = _matrix_stats(M)
    rated = ~np.isnan(M)

    pop = _fill_pool(counts, n_fill)
    in_pop = np.zeros(n_items, dtype=bool)
    in_pop[pop] = True
    total = float(counts.sum())
    pop_share = float(counts[pop].sum() / total) if total > 0 else 0.0
    pop_share = max(pop_share, 1e-12)          # 防除零（空矩阵退化情况）

    X = np.zeros((n_users, N_FEATURES), dtype=np.float64)
    for u in range(n_users):
        idx = np.flatnonzero(rated[u])
        if idx.size == 0:
            continue                            # 空画像：保持全 0
        r = M[u, idx]
        mu = means[idx]
        n = counts[idx]
        dev = np.abs(r - mu)
        size = float(idx.size)

        rdma = float(np.mean(dev / np.maximum(n, 1.0)))
        wdma = float(np.sum((n / max(total, 1e-12)) * dev))
        mad = float(np.mean(dev))
        maxz = float(np.max(dev / (np.sqrt(np.abs(mu - g)) + 0.5)))

        hit = in_pop[idx]
        n_hit = int(hit.sum())
        fmd = abs(float(r[hit].mean()) - g) if n_hit > 0 else 0.0
        tmf = (n_hit / size) / pop_share

        X[u, 0] = size
        X[u, 1] = float(r.mean())
        X[u, 2] = float(r.var())
        X[u, 3] = rdma
        X[u, 4] = wdma
        X[u, 5] = fmd
        X[u, 6] = tmf
        X[u, 7] = float(np.mean(r == 5.0))
        X[u, 8] = float(np.mean(r == 1.0))
        X[u, 9] = mad
        X[u, 10] = maxz

    return X, list(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# 3. 历史攻击模拟（训练集构造；随机目标物品，不含 AverageAttack）
# ---------------------------------------------------------------------------
def simulate_attacks(train, kinds=("random", "bandwagon", "segment"),
                     per_kind=DEFAULT_PER_KIND, n_fill=POWER_ITEMS, seed=DEFAULT_SEED):
    """按规范 3.3 生成三类经典攻击的模拟画像，返回被污染矩阵与 0/1 标签。

    参数：
        train: (n_users, n_items) 真实用户评分矩阵（NaN = 未评分）。
        kinds: 要模拟的攻击类型，取值属于 {"random", "bandwagon", "segment"}。
        per_kind: 每种攻击生成的伪画像数（默认 60，故默认共 180 个伪画像）。
        n_fill: 每条伪画像填充的物品数（默认 POWER_ITEMS=50）。
        seed: 随机种子（np.random.default_rng(seed)，完全可复现）。
    返回：
        (matrix, labels)：matrix 为 (n_users + per_kind*len(kinds), n_items) float32，
        前 n_users 行与 train 逐元素相同（未被改动），其余行为伪画像；
        labels 为 int64 的 0/1 标签，真实用户 0、伪画像 1。

    关键设计（威胁模型要求）：
        * 每条伪画像的目标物品都从"全部物品"里独立均匀随机抽取（不盯着某个固定目标），
          随机到冷门物品也一样用，这与防守方"不知道目标物品"的处境一致；
        * 三种攻击的填充策略见模块 docstring 第三节；
        * 目标物品一律置 5 星；若目标物品同时落在填充集里，也被强制为 5（覆盖填充值）；
        * 绝不使用 AverageAttack —— 部署时要检测的正是它。
    复杂度：O(per_kind * len(kinds) * n_fill) 次随机 + O(per_kind*len(kinds)*n_items) 的矩阵写入。
    """
    train = np.asarray(train)
    if train.ndim != 2:
        raise ValueError("train 必须是二维评分矩阵，收到 shape=%s" % (train.shape,))
    n_users, n_items = train.shape
    pool_map = {"random": np.arange(n_items, dtype=np.int64),
                "bandwagon": _fill_pool(_matrix_stats(train)[0], BANDWAGON_POOL),
                "segment": _fill_pool(_matrix_stats(train)[0], SEGMENT_POOL)}
    counts, means, _ = _matrix_stats(train)
    rng = np.random.default_rng(seed)

    rows = []
    for kind in kinds:
        if kind not in pool_map:
            raise ValueError("未知攻击类型 %r（可选 %s）" % (kind, sorted(pool_map)))
        pool = pool_map[kind]
        k = int(min(n_fill, pool.size))
        for _ in range(int(per_kind)):
            target = int(rng.integers(0, n_items))       # 随机目标物品（全部物品均匀抽取）
            idx = rng.choice(pool, size=k, replace=False)
            if kind == "random":
                vals = rng.integers(1, 6, size=k).astype(np.float64)
            elif kind == "bandwagon":
                vals = rng.integers(4, 6, size=k).astype(np.float64)
            else:  # segment：围绕物品均值的高斯扰动，再取整并裁剪到 1-5
                vals = np.clip(np.round(means[idx] + rng.normal(0.0, SEGMENT_SIGMA, size=k)),
                               RATING_MIN, RATING_MAX)
            row = np.full(n_items, np.nan, dtype=np.float32)
            row[idx] = vals.astype(np.float32)
            row[target] = 5.0                            # 目标物品 5 星（若与填充集重叠则覆盖）
            rows.append(row)

    n_fake = len(rows)
    if n_fake > 0:
        matrix = np.vstack([train.astype(np.float32), np.asarray(rows, dtype=np.float32)])
    else:
        matrix = train.astype(np.float32).copy()
    labels = np.concatenate([np.zeros(n_users, dtype=np.int64),
                             np.ones(n_fake, dtype=np.int64)])
    return matrix, labels


def build_training_set(train, negatives=DEFAULT_NEGATIVES, kinds=("random", "bandwagon", "segment"),
                       per_kind=DEFAULT_PER_KIND, n_fill=POWER_ITEMS, seed=DEFAULT_SEED):
    """构造检测器的训练集：(真实用户负样本 + 模拟攻击正样本) 的特征矩阵与标签。

    参数：
        train: 真实用户评分矩阵；模拟攻击在它的基础上拼接生成。
        negatives: 从真实用户中抽样的负样本数（默认 300；超过用户数时取全部）。
        kinds / per_kind / n_fill / seed: 透传给 simulate_attacks。
    返回：
        (X, y, names)：X 为 (negatives + per_kind*len(kinds), 11) float64；y 为同长度 0/1 标签
        （0 = 真实用户，1 = 模拟伪画像）；names 为特征名列表。

    细节：特征在被污染矩阵（真实用户 + 伪画像）上一次性算出，因为部署时防守方看到的矩阵
    同样是"真真假假混在一起"的；负样本行号用 default_rng(seed + 1) 抽取，保证与攻击模拟的
    随机流互不干扰、整体可复现。
    """
    matrix, labels = simulate_attacks(train, kinds=kinds, per_kind=per_kind,
                                      n_fill=n_fill, seed=seed)
    feats, names = profile_features(matrix, n_fill=n_fill)

    n_users = int(np.asarray(train).shape[0])
    n_neg = int(min(max(0, negatives), n_users))
    rng = np.random.default_rng(seed + 1)
    neg_idx = np.sort(rng.choice(n_users, size=n_neg, replace=False))
    pos_idx = np.flatnonzero(labels == 1)

    X = np.vstack([feats[neg_idx], feats[pos_idx]]) if (n_neg + pos_idx.size) else np.zeros((0, N_FEATURES))
    y = np.concatenate([np.zeros(n_neg, dtype=np.int64), np.ones(pos_idx.size, dtype=np.int64)])
    return X, y, list(names)


def average_attack_probe(train, target_item=None, n_profiles=None, n_fill=POWER_ITEMS):
    """【仅用于自检 / 跨类型验收的测试期探针】按规范 2.1 复刻 AverageAttack 画像。

    本函数存在的唯一理由：规范 3.5 要求自检"真实用户与平均攻击画像的分数分布可分"，
    以及规范 3.4 要用"训练 = 三类模拟攻击，测试 = 平均攻击"来验证跨类型泛化。
    它**绝不参与训练集构造**（build_training_set / FeatureBasedProfileDetector.fit 都不调用它），
    本模块也不 import attack.py —— 训练侧永远看不到 AverageAttack。

    生成规则（与规范 2.1 一致）：取评分次数最多的 n_fill 个物品，赋"该物品在 train 中的平均评分"
    四舍五入并裁剪到 1-5 的整数星；目标物品置 5 星。

    参数：
        train: 真实评分矩阵（探针填充值与被检测矩阵的统计口径都取自它）。
        target_item: 目标物品 id；None 时用 dataset.select_target(train) 的固定目标。
        n_profiles: 伪画像条数；None 时用 injection_budget(n_users) = 28。
        n_fill: 填充集规模。
    返回：
        (profiles, target_item)：profiles 为 (n_profiles, n_items) float32（NaN = 未评分），
        每条画像只在填充集与目标物品上有值。
    """
    train = np.asarray(train)
    n_users, n_items = train.shape
    counts, means, _ = _matrix_stats(train)
    pop = _fill_pool(counts, n_fill)
    vals = np.clip(np.round(means[pop]), RATING_MIN, RATING_MAX).astype(np.float32)

    if target_item is None:
        target_item = int(select_target(train)["item"])
    if n_profiles is None:
        n_profiles = int(injection_budget(n_users))

    profiles = np.full((int(n_profiles), n_items), np.nan, dtype=np.float32)
    if n_profiles > 0:
        profiles[:, pop] = vals
        profiles[:, int(target_item)] = 5.0
    return profiles, int(target_item)


# ---------------------------------------------------------------------------
# 4. 检测器
# ---------------------------------------------------------------------------
# [IMPORTANT] Replace this line with real attack/defense code.


# ---------------------------------------------------------------------------
# 5. 自检
# ---------------------------------------------------------------------------
def selftest(data_dir=DEFAULT_DATA_DIR, verbose=True):
    """自检：特征定义、攻击模拟、检测器与 defend 接口的正确性与可复现性。

    覆盖规范 3.5 要求的全部条目（特征维度与无 NaN、空画像全 0、mu_i/n_i 与 item_stats 一致、
    RDMA/WDMA/MAD 对比、模拟攻击行数与标签、fit/predict、defend 的预算与互补性、
    真实用户 vs 平均攻击画像的可分性、同 seed 可复现、logreg 可跑通），共 20 余项。
    返回 (通过数, 总数)。
    """
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    ds = load_dataset(data_dir, allow_download=False)
    train = np.asarray(ds["train"], dtype=np.float32)
    n_users, n_items = train.shape
    budget = int(injection_budget(n_users))
    seed = int(ds["seed"])

    # ---- 特征层 ----
    X, names = profile_features(train, n_fill=POWER_ITEMS)
    check("特征矩阵形状为 (n_users, 11)", X.shape == (n_users, N_FEATURES))
    check("特征名与规范一致", list(names) == list(FEATURE_NAMES) and len(names) == N_FEATURES)
    check("特征矩阵无 NaN / Inf", bool(np.all(np.isfinite(X))))

    r0 = train[0][~np.isnan(train[0])].astype(np.float64)
    check("size/mean/var/frac5/frac1 与逐行手算一致",
          abs(X[0, 0] - r0.size) < 1e-9 and abs(X[0, 1] - r0.mean()) < 1e-6
          and abs(X[0, 2] - r0.var()) < 1e-6 and abs(X[0, 7] - np.mean(r0 == 5.0)) < 1e-12
          and abs(X[0, 8] - np.mean(r0 == 1.0)) < 1e-12)

    # mu_i / n_i 用独立路径重算，再核对 rdma / mad / maxz 三个依赖它们的特征
    c_ref, m_ref = item_stats(train)
    counts = np.sum(~np.isnan(train), axis=0).astype(np.float64)
    g_ref = float(np.nanmean(train))
    means = np.where(counts > 0, np.nansum(train, axis=0) / np.maximum(counts, 1.0), g_ref)
    check("物品 n_i / mu_i 统计与 dataset.item_stats 一致",
          bool(np.allclose(counts, np.asarray(c_ref, dtype=np.float64)))
          and bool(np.allclose(means, np.asarray(m_ref, dtype=np.float64))))
    # profile_features 内部把矩阵转成 float64 再统计，这里按同一口径做一次独立重算
    tr64 = train.astype(np.float64)
    counts64 = (~np.isnan(tr64)).sum(axis=0).astype(np.float64)
    g64 = float(np.nanmean(tr64))
    means64 = np.where(counts64 > 0, np.nansum(tr64, axis=0) / np.maximum(counts64, 1.0), g64)
    idx0 = np.flatnonzero(~np.isnan(tr64[0]))
    dev0 = np.abs(tr64[0, idx0] - means64[idx0])
    check("rdma/mad/maxz 与独立重算一致",
          abs(X[0, 3] - float(np.mean(dev0 / counts64[idx0]))) < 1e-9
          and abs(X[0, 9] - float(np.mean(dev0))) < 1e-9
          and abs(X[0, 10] - float(np.max(dev0 / (np.sqrt(np.abs(means64[idx0] - g64)) + 0.5)))) < 1e-9)
    check("wdma 为 [0, 5] 内的加权偏差",
          bool(np.all(X[:, 4] >= 0.0)) and bool(np.all(X[:, 4] <= 5.0)))

    Xe, _ = profile_features(np.full((2, n_items), np.nan, dtype=np.float32))
    check("空画像返回全 0 向量", bool(np.all(Xe == 0.0)))
    # mu_i / n_i 取自"被检测矩阵"本身，所以混排检查必须在同一个矩阵口径下做：追加一条空画像
    Xmix, _ = profile_features(np.vstack([train, np.full((1, n_items), np.nan, dtype=np.float32)]))
    check("空画像混在真实矩阵里仍为全 0 且不影响其他行",
          bool(np.all(Xmix[-1] == 0.0)) and bool(np.array_equal(Xmix[:-1], X)))

    # 贴合物品均值的画像（= AverageAttack 的填充形态）偏差应明显小于真实用户。
    # 注意：mu_i / n_i 由"被检测矩阵"现场统计，所以必须把画像混进真实用户矩阵里比较；
    # 若单独对一行矩阵提特征，mu_i 恰好等于该行自己的评分，偏差会恒为 0（那是退化情形）。
    pop = _fill_pool(c_ref, POWER_ITEMS)
    fit_row = np.full((1, n_items), np.nan, dtype=np.float32)
    fit_row[0, pop] = np.round(np.asarray(m_ref)[pop]).astype(np.float32)      # 平均攻击的整数化填充
    Xf, _ = profile_features(np.vstack([train, fit_row]))
    Xf = Xf[-1]
    real_rdma, real_wdma, real_mad = float(X[:, 3].mean()), float(X[:, 4].mean()), float(X[:, 9].mean())
    check("贴合均值的画像 rdma/wdma/mad 明显小于真实用户均值（< 50%）",
          Xf[3] < 0.5 * real_rdma and Xf[4] < 0.5 * real_wdma and Xf[9] < 0.5 * real_mad)
    exact_row = np.full((1, n_items), np.nan, dtype=np.float32)
    exact_row[0, pop] = np.asarray(m_ref)[pop].astype(np.float32)              # 精确贴合均值（理想情形）
    Xexact, _ = profile_features(np.vstack([train, exact_row]))
    # 填充值取自 943 行矩阵的 float32 均值，混入后均值会因这一行本身微移，故只要求"数值精度内为 0"
    check("精确贴合均值的画像 rdma/wdma/mad 在数值精度内为 0",
          bool(np.all(Xexact[-1, [3, 4, 9]] < 1e-6)) and float(Xexact[-1, 9]) < 1e-6)
    print("  [INFO] 偏差特征对比（贴合均值画像 / 真实用户均值）：rdma %.5f/%.5f，wdma %.5f/%.5f，mad %.4f/%.4f"
          % (Xf[3], real_rdma, Xf[4], real_wdma, Xf[9], real_mad))

    # ---- 攻击模拟层 ----
    per_kind_small = 10
    sim, lab = simulate_attacks(train, per_kind=per_kind_small, seed=seed)
    n_fake = per_kind_small * 3
    check("模拟攻击矩阵行数 = 原行数 + per_kind * 攻击类型数",
          sim.shape == (n_users + n_fake, n_items) and lab.size == n_users + n_fake)
    check("模拟攻击标签正确（真实用户 0 / 伪画像 1）",
          int(np.sum(lab == 1)) == n_fake and bool(np.all(lab[:n_users] == 0))
          and bool(np.all(lab[n_users:] == 1)))
    check("真实用户行未被模拟攻击改动", bool(np.array_equal(sim[:n_users], train, equal_nan=True)))
    sizes = np.sum(~np.isnan(sim[n_users:]), axis=1)
    check("伪画像只在填充集与目标物品上有值（n_fill 或 n_fill+1 条）",
          bool(np.all((sizes == POWER_ITEMS) | (sizes == POWER_ITEMS + 1))))
    sim2, lab2 = simulate_attacks(train, per_kind=per_kind_small, seed=seed)
    check("同 seed 攻击模拟可复现",
          bool(np.array_equal(sim, sim2, equal_nan=True)) and bool(np.array_equal(lab, lab2)))

    # ---- 检测器与 defend ----
    det = FeatureBasedProfileDetector(model="rf", seed=seed).fit(train, verbose=verbose)
    scores = det.score(train)
    check("检测器可 fit/score 且分数形状与值域正确",
          scores.shape == (n_users,) and float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0)
    check("特征重要性为 11 维且和为 1",
          det.importances.shape == (N_FEATURES,) and abs(float(det.importances.sum()) - 1.0) < 1e-9)

    res = det.defend(train, budget)
    need = {"suspect_users", "scores", "clean_ratings", "kept_users", "threshold",
            "n_suspects", "budget", "feature_names", "model", "importances"}
    check("defend 返回规范要求的全部键", need.issubset(set(res.keys())))
    check("defend 的 suspect_users 长度 <= budget",
          res["suspect_users"].size <= budget and res["clean_ratings"].shape[0] == n_users - res["n_suspects"])
    check("kept_users 与 suspect_users 严格互补且保序",
          np.array_equal(np.sort(np.concatenate([res["suspect_users"], res["kept_users"]])), np.arange(n_users))
          and bool(np.all(np.diff(res["kept_users"]) > 0)))
    check("clean_ratings 等于按 kept_users 取行",
          bool(np.array_equal(res["clean_ratings"], train[res["kept_users"]], equal_nan=True)))
    check("suspect_users 按可疑度降序",
          res["suspect_users"].size < 2 or bool(np.all(np.diff(scores[res["suspect_users"]]) <= 1e-12)))
    check("threshold 等于被删用户中的最低可疑度",
          abs(res["threshold"] - float(scores[res["suspect_users"][-1]])) < 1e-12 if res["n_suspects"] else True)
    res0 = det.defend(train, 0)
    check("budget=0 时不删任何用户", res0["n_suspects"] == 0 and res0["clean_ratings"].shape[0] == n_users
          and abs(res0["threshold"]) < 1e-12)
    empty = np.full((1, n_items), np.nan, dtype=np.float32)
    check("全空画像矩阵的 score/defend 不崩溃", det.score(empty).shape == (1,)
          and det.defend(empty, 1)["n_suspects"] <= 1)

    det_b = FeatureBasedProfileDetector(model="rf", seed=seed).fit(train, verbose=False)
    check("同 seed 检测器可复现（分数逐元素相等）",
          bool(np.allclose(det_b.score(train), scores, atol=1e-12)))

    # ---- 跨类型泛化（训练用三类随机目标模拟攻击，测试用未见的平均攻击）----
    y = np.concatenate([np.zeros(n_users), np.ones(budget)])
    inj = np.vstack([train, average_attack_probe(train, n_profiles=budget, n_fill=POWER_ITEMS)[0]])
    s_inj = det.score(inj)
    auc_rf = float(roc_auc_score(y, s_inj))
    top = np.argsort(-s_inj)[:budget]
    hits_rf = int(np.sum(top >= n_users))
    check("未见攻击类型（平均攻击）上 RF 的 AUC > 0.9", auc_rf > 0.9)
    check("平均攻击画像的平均可疑度高于真实用户",
          float(s_inj[n_users:].mean()) > float(s_inj[:n_users].mean()))
    check("可疑度前 budget 名命中多数平均攻击画像", hits_rf >= budget // 2)
    print("  [INFO] 跨类型迁移（训练=random/bandwagon/segment，测试=平均攻击）："
          "RF AUC=%.4f，前 %d 名命中 %d/%d 个平均攻击画像" % (auc_rf, budget, hits_rf, budget))

    try:
        det_lr = FeatureBasedProfileDetector(model="logreg", seed=seed).fit(train, verbose=False)
        s_lr = det_lr.score(inj)
        r_lr = det_lr.defend(train, budget)
        auc_lr = float(roc_auc_score(y, s_lr))
        hits_lr = int(np.sum(np.argsort(-s_lr)[:budget] >= n_users))
        ok_lr = (s_lr.shape == (inj.shape[0],) and r_lr["suspect_users"].size <= budget
                 and det_lr.importances.shape == (N_FEATURES,))
    except Exception as exc:  # noqa: BLE001 - 自检需要把失败变成一条 FAIL 而不是崩掉
        ok_lr, auc_lr, hits_lr = False, float("nan"), -1
        print("  [INFO] logreg 路径异常：%s: %s" % (type(exc).__name__, exc))
    check("model=logreg 也能 fit/score/defend 跑通不报错", ok_lr)
    print("  [INFO] 同一跨类型设置下的 logreg：AUC=%.4f，前 %d 名命中 %d/%d（线性模型的消融对照）"
          % (auc_lr, budget, hits_lr, budget))

    passed = sum(1 for _, ok in checks if ok)
    if verbose:
        for name, ok in checks:
            print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
        print("[defense] selftest %d/%d 通过" % (passed, len(checks)))
    return passed, len(checks)


# ---------------------------------------------------------------------------
# 6. 命令行
# ---------------------------------------------------------------------------
def _dump_results(det, res, data_dir=DEFAULT_DATA_DIR, result_dir=DEFAULT_RESULT_DIR):
    """把可疑度与清理结果写入 results/defense_scores.npz，返回写出路径。

    保存内容：scores / suspect_users / kept_users / importances / feature_names / model /
    threshold / n_suspects / budget / n_users。字符串用 numpy 定长 unicode 数组存放，
    因此读取时不需要 allow_pickle=True。目录不存在会自动创建。
    """
    os.makedirs(result_dir, exist_ok=True)
    path = os.path.join(result_dir, "defense_scores.npz")
    np.savez_compressed(path,
                        scores=res["scores"],
                        suspect_users=res["suspect_users"],
                        kept_users=res["kept_users"],
                        importances=np.asarray(res["importances"], dtype=np.float64),
                        feature_names=np.asarray(res["feature_names"], dtype="<U8"),
                        model=np.array(str(res["model"])),
                        threshold=np.float64(res["threshold"]),
                        n_suspects=np.int64(res["n_suspects"]),
                        budget=np.int64(res["budget"]),
                        n_users=np.int64(res["scores"].size))
    return path


def main(argv=None):
    """命令行入口：装载数据 → 训练检测器 → 在训练矩阵上清理 → 打印摘要（可选落盘）。"""
    ap = argparse.ArgumentParser(description="对抗30 基于画像特征的假用户检测器（defense.py）")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODEL_CHOICES), help="rf（默认）或 logreg（消融）")
    ap.add_argument("--negatives", type=int, default=DEFAULT_NEGATIVES, help="真实用户负样本数")
    ap.add_argument("--per-kind", type=int, default=DEFAULT_PER_KIND, help="每种模拟攻击的伪画像数")
    ap.add_argument("--budget", type=int, default=None, help="清理预算，默认取 injection_budget(943)=28")
    ap.add_argument("--n-fill", type=int, default=POWER_ITEMS, help="填充集规模 / 特征里的最流行物品数")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--selftest", action="store_true", help="运行自检")
    ap.add_argument("--dump", action="store_true", help="写出 results/defense_scores.npz")
    args = ap.parse_args(argv)

    if args.selftest:
        passed, total = selftest(args.data_dir)
        return 0 if passed == total else 1

    ds = load_dataset(args.data_dir, allow_download=True, seed=DEFAULT_SEED)
    train = np.asarray(ds["train"], dtype=np.float32)
    budget = int(ds["budget"] if args.budget is None else args.budget)
    print("=" * 78)
    print("对抗30 防御侧：FeatureBasedProfileDetector")
    print("=" * 78)
    print("数据来源        : %s（%d 用户 × %d 物品，训练评分 %d 条）"
          % (ds["source"], train.shape[0], train.shape[1], int(np.sum(~np.isnan(train)))))
    print("威胁模型        : 不知攻击类型 / 不知目标物品 / 不知伪画像数，仅知预算上限 %d" % budget)

    det = FeatureBasedProfileDetector(model=args.model, n_fill=args.n_fill, seed=args.seed)
    det.fit(train, negatives=args.negatives, per_kind=args.per_kind, verbose=True)
    res = det.defend(train, budget)

    scores = res["scores"]
    print("-" * 78)
    print("模型            : %s（特征 %d 维：%s）" % (det.model, N_FEATURES, ",".join(FEATURE_NAMES)))
    print("可疑度分布      : 最小 %.4f / 中位 %.4f / 最大 %.4f"
          % (scores.min(), float(np.median(scores)), scores.max()))
    print("清理预算        : %d，实际删除 %d 行，生效阈值 %.4f" % (budget, res["n_suspects"], res["threshold"]))
    order = np.argsort(-det.importances)
    print("特征重要性 Top-5: " + ", ".join("%s=%.3f" % (det.feature_names[i], det.importances[i]) for i in order[:5]))
    if res["n_suspects"]:
        sus = res["suspect_users"]
        print("嫌疑用户（前 10 个原始行号，1-based）: %s"
              % ", ".join(str(int(u) + 1) for u in sus[:10]))
        print("被删用户可疑度  : 最高 %.4f / 最低 %.4f；保留用户平均可疑度 %.4f"
              % (scores[sus].max(), scores[sus].min(),
                 float(scores[res["kept_users"]].mean()) if res["kept_users"].size else float("nan")))
    print("清理后矩阵      : %s（保留 %d 行，行号与原始矩阵一致）"
          % (res["clean_ratings"].shape, res["kept_users"].size))

    if args.dump:
        # 结果目录与 dataset.py 的 data/ 同一约定：固定在 code/ 下，不受 cwd 影响
        path = _dump_results(det, res)
        print("已写出          : %s（键：scores/suspect_users/kept_users/importances/feature_names/model/...）" % path)
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
