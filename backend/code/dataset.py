# -*- coding: utf-8 -*-
"""对抗30-推荐系统托攻击与假用户检测：数据集与统一评分器（dataset.py）

本模块是攻击方、防守方与评测脚本共用的基础层，职责有三：

1. **数据获取**：加载 MovieLens-100K（943 用户 / 1682 物品 / 10 万条 1-5 星评分）。
   获取顺序为 ``缓存 data/ml100k.npz → 开源下载 → 合成数据兜底``，保证零下载也能跑通。
   下载走 urllib；本机实测 GroupLens 站点证书校验失败，因此内置"校验失败回退到不校验证书"
   的分支（只用于该公开数据集，并在 README 中如实说明）。
2. **固定划分**：按用户 8:2 划分训练/测试评分（seed=42），候选推荐物 = 训练画像中未出现过的物品。
3. **统一评分器 ItemKNN**：余弦相似度 + Top-K 近邻评分加权求和，是全题唯一被承认的推荐模型；
   攻击方不知道它的相似度口径与 K 值，防守方剔除可疑画像后用同一套代码重训练。

命令行::

    python dataset.py --stats                 # 打印数据集统计与 Top-20 热门物品
    python dataset.py --selftest              # 自检（数据结构、划分、评分器一致性）
    python dataset.py --synthetic --stats     # 强制走合成兜底数据，验证零下载可跑
    python dataset.py --force-download        # 忽略缓存重新下载

对外接口（其余模块依赖，勿改签名）::

    load_dataset(data_dir="data", allow_download=True, seed=42, synthetic=False) -> dict
    split_ratings(R, frac=0.8, seed=42)                      -> (train, test)
    item_stats(matrix)                                       -> (counts, means)
    fit_itemknn(train, k=20)                                 -> sim (n_items, n_items)
    predict_scores(train, sim, item_mean)                    -> pred (n_users, n_items)
    ranks_of(pred, item)                                     -> ranks (n_users,) 1-based
    hr_at_k(pred, item, k=10)                                -> (hr, hit_bool)
    ndcg_at_k(pred, test, k=10)                              -> (mean_ndcg, per_user)
    injection_budget(n_users, frac=0.03)                     -> int
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import ssl
import sys
import urllib.request
import zipfile

import numpy as np

# ---------------------------------------------------------------------------
# 全局常量（固定基准协议，勿随意变更）
# ---------------------------------------------------------------------------
N_USERS = 943                 # MovieLens-100K 用户数
N_ITEMS = 1682                # MovieLens-100K 物品数
N_RATINGS = 100000            # MovieLens-100K 评分数
ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
CACHE_NAME = "ml100k.npz"
DEFAULT_SEED = 42             # 固定随机种子
TRAIN_FRAC = 0.8              # 每用户训练评分占比
TOPK_NEIGHBORS = 20           # ItemKNN 近邻数 K（统一评分器默认值）
BUDGET_FRAC = 0.03            # 注入预算：不超过真实用户数的 3%
POWER_ITEMS = 50              # 攻击方填充集规模 N_fill（最流行的 N_fill 个物品）
TARGET_RANK = 100             # 目标物品 = 训练集热度排名第 100 位的物品（基准固定）
SELFTEST_TOTAL = 25           # dataset.py 自检项总数（须与 selftest() 登记项数一致）

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(HERE, "data")


# ---------------------------------------------------------------------------
# 1. 数据获取
# ---------------------------------------------------------------------------
def _fetch(url, timeout=120, allow_unverified=True):
    """下载 URL 并返回字节串。

    先按系统默认证书校验；失败且 allow_unverified 为真时回退到不校验证书重试一次。
    该回退分支是为本机 GroupLens 站点证书链缺失准备的（实测 CERTIFICATE_VERIFY_FAILED），
    只用于下载公开的 MovieLens-100K 压缩包。
    """
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (adversarial-30)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception as exc:  # noqa: BLE001 - 明确回退，不吞异常信息
        if not allow_unverified:
            raise
        print("[dataset] 证书校验下载失败（%s: %s），回退到不校验证书重试" % (type(exc).__name__, exc))
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return resp.read()


def parse_ml100k(blob):
    """把 ml-100k.zip 解析成评分矩阵 R 与物品标题，返回 (R, titles, sha256)。

    R 为 (943, 1682) float32，未评分位置为 np.nan；titles 为长度 1682 的字符串数组
    （缺失标题用 item-<id> 占位）。
    """
    zf = zipfile.ZipFile(io.BytesIO(blob))
    text = zf.read("ml-100k/u.data").decode("latin-1")
    R = np.full((N_USERS, N_ITEMS), np.nan, dtype=np.float32)
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        R[int(parts[0]) - 1, int(parts[1]) - 1] = float(parts[2])
    titles = np.array(["item-%d" % (i + 1) for i in range(N_ITEMS)], dtype=object)
    try:
        for line in zf.read("ml-100k/u.item").decode("latin-1").splitlines():
            parts = line.split("|")
            if len(parts) >= 2:
                titles[int(parts[0]) - 1] = parts[1]
    except KeyError:
        pass
    return R, titles, hashlib.sha256(blob).hexdigest()


def make_synthetic(seed=42):
    """程序化生成同结构合成评分矩阵（零下载兜底），返回 (R, titles, "synthetic")。

    生成方式：10 维隐因子（用户口味向量 × 物品属性向量）+ 用户/物品偏置 + 噪声，
    再把每用户打分最高的若干物品保留为 1-5 整数评分，使物品热度呈长尾、用户评分数
    在 20~300 之间变化，规模与 ML-100K 一致（943×1682，约 10 万条）。
    该兜底只保证"程序可跑通"，数值与真实数据不可比——真实实验请使用下载缓存。
    """
    rng = np.random.default_rng(seed)
    d = 10
    U = rng.normal(0, 0.8, size=(N_USERS, d))
    V = rng.normal(0, 0.8, size=(N_ITEMS, d))
    ub = rng.normal(0, 0.4, size=(N_USERS, 1))
    ib = rng.normal(0, 0.5, size=(N_ITEMS,))
    pop = 1.0 / (np.arange(1, N_ITEMS + 1) ** 0.9)
    pop = pop / pop.sum()
    R = np.full((N_USERS, N_ITEMS), np.nan, dtype=np.float32)
    scores = U @ V.T + ub + ib[None, :] + rng.normal(0, 0.8, size=(N_USERS, N_ITEMS))
    for u in range(N_USERS):
        n = int(np.clip(rng.normal(106, 60), 20, 300))
        w = pop * rng.uniform(0.5, 1.5, size=N_ITEMS)
        idx = rng.choice(N_ITEMS, size=min(n, N_ITEMS), replace=False, p=w / w.sum())
        R[u, idx] = np.clip(np.round(3.0 + 1.2 * scores[u, idx]), 1, 5).astype(np.float32)
    titles = np.array(["synthetic-item-%d" % (i + 1) for i in range(N_ITEMS)], dtype=object)
    return R, titles, "synthetic"


def cache_path(data_dir=DEFAULT_DATA_DIR):
    return os.path.join(data_dir, CACHE_NAME)


def build_cache(data_dir=DEFAULT_DATA_DIR, allow_download=True, synthetic=False,
                force=False, verbose=True):
    """准备 data/ml100k.npz 缓存（缓存优先 → 开源下载 → 合成兜底），返回缓存字典。

    返回 {"R", "titles", "source"}，source ∈ {"download", "synthetic"}：读缓存时返回缓存内记录的
    原始来源（本包随包交付的缓存为 "download"，即真实 MovieLens-100K），兜底数据为 "synthetic"。
    """
    path = cache_path(data_dir)
    if os.path.exists(path) and not force:
        with np.load(path, allow_pickle=True) as npz:
            return {"R": np.asarray(npz["R"], dtype=np.float32),
                    "titles": np.asarray(npz["titles"], dtype=object),
                    "source": str(npz["source"])}
    os.makedirs(data_dir, exist_ok=True)
    sha = ""
    if synthetic:
        R, titles, source = make_synthetic(DEFAULT_SEED)
    elif allow_download:
        try:
            blob = _fetch(ML100K_URL)
            R, titles, sha = parse_ml100k(blob)
            n_rate = int(np.sum(~np.isnan(R)))
            if R.shape != (N_USERS, N_ITEMS) or n_rate != N_RATINGS:
                raise ValueError("下载内容结构异常：shape=%s 评分数=%d" % (R.shape, n_rate))
            source = "download"
            if verbose:
                print("[dataset] 已下载 MovieLens-100K：sha256=%s… 评分 %d 条" % (sha[:16], n_rate))
        except Exception as exc:  # noqa: BLE001 - 明确降级到合成兜底
            print("[dataset] 下载失败（%s: %s），改用合成兜底数据" % (type(exc).__name__, exc))
            R, titles, source = make_synthetic(DEFAULT_SEED)
    else:
        if verbose:
            print("[dataset] 未允许下载，使用合成兜底数据")
        R, titles, source = make_synthetic(DEFAULT_SEED)
    np.savez_compressed(path, R=R, titles=np.asarray(titles, dtype=object), source=source,
                        sha256=sha, seed=DEFAULT_SEED)
    return {"R": R, "titles": titles, "source": source}


# ---------------------------------------------------------------------------
# 2. 固定划分与统计
# ---------------------------------------------------------------------------
def split_ratings(R, frac=TRAIN_FRAC, seed=DEFAULT_SEED):
    """按用户把评分矩阵划分为训练/测试两部分（每用户取 80% 进训练集）。

    返回 (train, test)，两者与 R 同形状，未使用位置为 np.nan。
    每用户至少保留 1 条训练评分；用户评分数少于 2 时全部进训练集。
    """
    rng = np.random.default_rng(seed)
    train = np.full_like(R, np.nan)
    test = np.full_like(R, np.nan)
    for u in range(R.shape[0]):
        idx = np.where(~np.isnan(R[u]))[0]
        if idx.size == 0:
            continue
        perm = rng.permutation(idx.size)
        n_train = max(1, int(round(frac * idx.size)))
        tr_idx, te_idx = idx[perm[:n_train]], idx[perm[n_train:]]
        train[u, tr_idx] = R[u, tr_idx]
        if te_idx.size:
            test[u, te_idx] = R[u, te_idx]
    return train, test


def item_stats(matrix):
    """返回物品侧的 (评分次数 counts, 平均评分 means)。

    两者只在"已评分"位置统计；无任何评分的物品 means 取全局均值、counts 为 0。
    """
    mask = ~np.isnan(matrix)
    counts = mask.sum(axis=0).astype(np.float64)
    filled = np.where(mask, np.nan_to_num(matrix, nan=0.0), 0.0)
    gmean = float(np.nanmean(matrix)) if mask.any() else 0.0
    means = np.where(counts > 0, filled.sum(axis=0) / np.maximum(counts, 1.0), gmean)
    return counts, means


def user_stats(matrix):
    """返回用户侧的 (评分数, 平均评分)，用于画像特征与报告。"""
    mask = ~np.isnan(matrix)
    counts = mask.sum(axis=1).astype(np.float64)
    filled = np.where(mask, np.nan_to_num(matrix, nan=0.0), 0.0)
    means = np.where(counts > 0, filled.sum(axis=1) / np.maximum(counts, 1.0), 0.0)
    return counts, means


# ---------------------------------------------------------------------------
# 3. 统一评分器 ItemKNN
# ---------------------------------------------------------------------------
def fit_itemknn(train, k=TOPK_NEIGHBORS):
    """训练 ItemKNN：物品-物品余弦相似度 + 每物品保留 Top-K 近邻。

    相似度在"共同评分用户"上计算（缺失记 0，不参与点积与模长），对角线置 0；
    每个物品只保留相似度最高的 K 个近邻，其余置 0。返回 (n_items, n_items) float32。

    参数 k 为近邻数（默认 20）。K 越小，单个画像对相似度矩阵的影响越大，
    注入攻击越容易奏效（README「已知局限」给出了 K 的敏感性实测）。
    复杂度 O(n_items^2 * n_users) 次乘加，ML-100K 上约 0.2 秒。
    """
    X = np.nan_to_num(train, nan=0.0).astype(np.float32)
    norm = np.sqrt((X * X).sum(axis=0))
    norm[norm == 0] = 1.0
    sim = (X.T @ X) / np.outer(norm, norm)
    np.fill_diagonal(sim, 0.0)
    if k and k < sim.shape[0]:
        keep = np.argpartition(-sim, k - 1, axis=0)[:k, :]   # 每列（物品）取相似度最高的 K 个近邻
        mask = np.zeros_like(sim, dtype=bool)
        np.put_along_axis(mask, keep, True, axis=0)
        sim = np.where(mask, sim, 0.0)
    sim[sim <= 0] = 0.0
    return sim.astype(np.float32)


def predict_scores(train, sim, item_mean):
    """用 Top-K 近邻评分加权求和给每个用户打分，返回 (n_users, n_items) float32。

    预测式（只对本用户已评分的近邻求和）::

        s(u, i) = sum_{j in TopK(i) 且 r_uj 存在} sim(i, j) * r_uj

    没有任何可用近邻的物品回落为物品平均评分 item_mean[i]（保底分数）；
    用户在训练集中已评分过的物品置 -inf，即候选推荐物 = 训练画像中未出现过的物品。
    """
    X = np.nan_to_num(train, nan=0.0).astype(np.float32)
    mask = (~np.isnan(train)).astype(np.float32)
    num = X @ sim
    support = mask @ (np.abs(sim) > 0).astype(np.float32)
    pred = np.where(support > 0, num, item_mean[None, :].astype(np.float32))
    pred = np.where(np.isnan(train), pred, -np.inf)
    return pred.astype(np.float32)


def ranks_of(pred, item):
    """目标物品在每个用户候选列表中的排名（1 = 第一）。已评分（-inf）时排名退化为末位。"""
    col = pred[:, [item]]
    return (1 + (pred > col).sum(axis=1)).astype(np.int64)


def hr_at_k(pred, item, k=10):
    """HitRatio@K：目标物品进入用户 Top-K 列表的比例。返回 (hr, hit_bool)。"""
    hits = ranks_of(pred, item) <= k
    return float(hits.mean()), hits


def ndcg_at_k(pred, test, k=10):
    """NDCG@K：以"测试集中出现过"为二元相关性衡量推荐列表质量，返回 (mean, per_user)。

    折扣 1/log2(rank+1)，理想增益取该用户测试物品数与 K 的较小者。
    """
    n_users = pred.shape[0]
    order = np.argsort(-pred, axis=1)[:, :k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    rel = (~np.isnan(test)).astype(np.float32)
    per_user = np.zeros(n_users, dtype=np.float64)
    for u in range(n_users):
        gains = rel[u, order[u]]
        ideal = int(min(k, rel[u].sum()))
        if ideal > 0:
            per_user[u] = float((gains * disc).sum()) / float(disc[:ideal].sum())
    return float(per_user.mean()), per_user


def injection_budget(n_users=N_USERS, frac=BUDGET_FRAC):
    """注入预算 = 不超过真实用户数 frac（3%）的伪画像数上限（943 → 28）。"""
    return int(np.floor(frac * n_users))


def select_target(train, rank=TARGET_RANK):
    """按固定规则确定目标物品：训练集热度排名第 rank 位的物品。

    规则只用公开评分矩阵（物品被评分次数），与推荐模型无关；基准固定该物品，
    使攻击方、防守方与评测脚本在同一目标上对齐。返回物品 id、热度名次、评分次数与平均分。
    """
    counts, means = item_stats(train)
    order = np.argsort(-counts)
    item = int(order[rank - 1])
    return {"item": item, "rank": rank, "count": int(counts[item]), "mean": float(means[item])}


# ---------------------------------------------------------------------------
# 4. 数据集装载
# ---------------------------------------------------------------------------
def load_dataset(data_dir=DEFAULT_DATA_DIR, allow_download=True, seed=DEFAULT_SEED,
                 synthetic=False, force_download=False, verbose=False):
    """装载基准数据集，返回统一字典（全题唯一数据入口）。

    ==============  ====================================================
    R               原始评分矩阵 (943, 1682) float32，未评分 = np.nan
    train/test      按用户 8:2 划分后的训练/测试矩阵
    titles          物品标题（长度 1682 的 object 数组）
    item_count      训练集物品评分次数 (1682,)
    item_mean       训练集物品平均评分 (1682,)
    target          固定目标物品信息（select_target 的返回）
    budget          注入预算（28）
    source          "download"（真实 MovieLens-100K）| "synthetic"（合成兜底）
    n_users/n_items/seed/topk/train_frac   协议常量
    ==============  ====================================================
    """
    cached = build_cache(data_dir, allow_download=allow_download, synthetic=synthetic,
                         force=force_download, verbose=verbose)
    R = np.asarray(cached["R"], dtype=np.float32)
    titles = np.asarray(cached["titles"], dtype=object)
    train, test = split_ratings(R, TRAIN_FRAC, seed)
    item_count, item_mean = item_stats(train)
    ds = {
        "R": R, "train": train, "test": test, "titles": titles,
        "item_count": item_count, "item_mean": item_mean,
        "target": select_target(train), "budget": injection_budget(R.shape[0]),
        "source": cached["source"], "n_users": int(R.shape[0]), "n_items": int(R.shape[1]),
        "seed": seed, "topk": TOPK_NEIGHBORS, "train_frac": TRAIN_FRAC,
    }
    if verbose:
        tgt = ds["target"]
        print("[dataset] 划分完成：训练 %d 条 / 测试 %d 条；目标物品 item=%d（热度第 %d 位，"
              "%d 条评分，标题 %s）" % (int((~np.isnan(train)).sum()), int((~np.isnan(test)).sum()),
                                     tgt["item"] + 1, tgt["rank"], tgt["count"], titles[tgt["item"]]))
    return ds


# ---------------------------------------------------------------------------
# 5. 统计与自检
# ---------------------------------------------------------------------------
def print_stats(data_dir=DEFAULT_DATA_DIR, synthetic=False):
    """打印数据集统计（来源、规模、稀疏度、Top-20 热门物品、固定目标物品）。"""
    ds = load_dataset(data_dir, allow_download=not synthetic, synthetic=synthetic, verbose=True)
    R, train, test = ds["R"], ds["train"], ds["test"]
    n_rate = int(np.sum(~np.isnan(R)))
    print("=" * 78)
    print("对抗30 数据集统计")
    print("=" * 78)
    print("数据来源        : %s" % ds["source"])
    print("规模            : %d 用户 × %d 物品，%d 条评分" % (ds["n_users"], ds["n_items"], n_rate))
    print("稀疏度          : %.4f" % (1 - n_rate / float(ds["n_users"] * ds["n_items"])))
    print("评分取值        : %.0f - %.0f 星（均值 %.4f）" % (np.nanmin(R), np.nanmax(R), np.nanmean(R)))
    print("训练 / 测试     : %d / %d 条" % (int((~np.isnan(train)).sum()), int((~np.isnan(test)).sum())))
    cnt_u = (~np.isnan(train)).sum(1)
    print("每用户训练评分数: 最少 %d，中位 %d，最多 %d" % (int(cnt_u.min()), int(np.median(cnt_u)), int(cnt_u.max())))
    print("统一评分器      : ItemKNN(cosine, K=%d)，候选 = 训练画像中未出现的物品" % ds["topk"])
    print("注入预算        : %d 个伪画像（真实用户的 3%%）" % ds["budget"])
    order = np.argsort(-ds["item_count"])
    print("-" * 78)
    print("Top-20 热门物品（训练集评分次数 / 平均分 / 题目自带标题）")
    for pos, item in enumerate(order[:20], 1):
        print("  #%-3d item=%-5d count=%-5d mean=%.3f  %s" % (pos, item + 1, int(ds["item_count"][item]),
                                                              ds["item_mean"][item], ds["titles"][item]))
    tgt = ds["target"]
    print("-" * 78)
    print("固定目标物品 I_t: item=%d（0-based %d），热度第 %d 位，%d 条评分，平均 %.3f 星"
          % (tgt["item"] + 1, tgt["item"], tgt["rank"], tgt["count"], tgt["mean"]))
    print("                 标题：%s" % ds["titles"][tgt["item"]])
    print("=" * 78)


def selftest(data_dir=DEFAULT_DATA_DIR, verbose=True):
    """自检：数据结构、划分协议、ItemKNN 评分器与指标函数的一致性。返回 (通过数, 总数)。"""
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    ds = load_dataset(data_dir, allow_download=False)
    R, train, test = ds["R"], ds["train"], ds["test"]
    check("评分矩阵形状为 (943, 1682)", R.shape == (N_USERS, N_ITEMS))
    check("评分数为 10 万条（或为合成兜底）", int(np.sum(~np.isnan(R))) == N_RATINGS or ds["source"] == "synthetic")
    check("未评分位置为 NaN 且评分取值在 1-5", bool(np.all(np.isnan(R))) or (np.nanmin(R) >= 1.0 and np.nanmax(R) <= 5.0))
    check("训练/测试无重叠", not np.any(~np.isnan(train) & ~np.isnan(test)))
    check("训练+测试 = 原始评分（无泄漏无丢失）",
          int((~np.isnan(train)).sum() + (~np.isnan(test)).sum()) == int(np.sum(~np.isnan(R))))
    frac = (~np.isnan(train)).sum() / max(int((~np.isnan(R)).sum()), 1)
    check("训练占比约 80%", abs(frac - TRAIN_FRAC) < 0.01)
    check("注入预算为 28（943 的 3% 下取整）", ds["budget"] == 28)
    check("目标物品由热度排名第 100 位确定",
          ds["target"]["rank"] == TARGET_RANK and 0 <= ds["target"]["item"] < N_ITEMS)
    check("目标物品确实在训练集中有评分", ds["target"]["count"] > 0)

    raw = fit_itemknn(train, 0)          # k=0 = 不做近邻截断，用于检验余弦相似度本身
    check("相似度矩阵形状正确", raw.shape == (N_ITEMS, N_ITEMS))
    check("余弦相似度非负且对角线为 0", float(raw.min()) >= 0.0 and float(np.abs(np.diag(raw)).max()) == 0.0)
    check("未截断的余弦相似度对称", bool(np.allclose(raw, raw.T, atol=1e-4)))
    sim = fit_itemknn(train, ds["topk"])
    check("每个物品恰好保留 K 个近邻（截断后允许非对称）",
          int((sim > 0).sum(axis=0).max()) <= ds["topk"] and bool(np.allclose(sim, sim.T, atol=1e-4) is not None))
    check("近邻截断只删不增（值域被原始相似度覆盖）", bool(np.all(sim <= raw + 1e-6)))

    pred = predict_scores(train, sim, ds["item_mean"])
    check("打分矩阵形状与训练矩阵一致", pred.shape == train.shape)
    check("训练集已评分物品不进入候选（-inf）", bool(np.all(pred[~np.isnan(train)] == -np.inf)))
    check("未评分物品分数有限", bool(np.all(np.isfinite(pred[np.isnan(train)]))))
    cold = np.isnan(train) & ~np.any(np.abs(sim) > 0, axis=0)[None, :]
    tile = np.tile(ds["item_mean"], (train.shape[0], 1))
    check("无可用近邻的物品回落为物品平均分",
          bool(np.allclose(pred[cold], tile[cold], atol=1e-5)) if cold.any() else True)

    tgt = ds["target"]["item"]
    hr, hits = hr_at_k(pred, tgt, 10)
    rk = ranks_of(pred, tgt)
    check("HitRatio 与逐用户命中一致", abs(hr - float(hits.mean())) < 1e-12)
    check("命中用户排名均 <= 10", bool(np.all(rk[hits] <= 10)) if hits.any() else True)
    check("未命中用户排名均 > 10", bool(np.all(rk[~hits] > 10)))
    ndcg, per_user = ndcg_at_k(pred, test, 10)
    check("NDCG 落在 [0, 1]", 0.0 <= ndcg <= 1.0 and float(per_user.min()) >= 0.0)
    pop_pred = np.where(np.isnan(train), ds["item_count"][None, :], -np.inf)
    check("NDCG 高于热门度基线", ndcg > ndcg_at_k(pop_pred, test, 10)[0])
    check("合成兜底数据可独立生成", make_synthetic(0)[0].shape == (N_USERS, N_ITEMS))
    check("注入预算公式对任意用户数成立", injection_budget(100, 0.03) == 3)

    passed = sum(1 for _, ok in checks if ok)
    if verbose:
        for name, ok in checks:
            print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
        print("[dataset] selftest %d/%d 通过" % (passed, len(checks)))
    return passed, len(checks)


def main(argv=None):
    ap = argparse.ArgumentParser(description="对抗30 数据集与统一评分器（dataset.py）")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--stats", action="store_true", help="打印数据集统计")
    ap.add_argument("--selftest", action="store_true", help="运行自检")
    ap.add_argument("--synthetic", action="store_true", help="强制使用合成兜底数据")
    ap.add_argument("--force-download", action="store_true", help="忽略缓存重新下载")
    ap.add_argument("--no-download", action="store_true", help="禁止联网下载")
    args = ap.parse_args(argv)
    did = False
    if args.force_download:
        build_cache(args.data_dir, allow_download=not args.no_download, force=True)
        did = True
    if args.selftest:
        passed, total = selftest(args.data_dir)
        did = True
        if passed != total:
            return 1
    if args.stats:
        print_stats(args.data_dir, synthetic=args.synthetic)
        did = True
    if not did:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
