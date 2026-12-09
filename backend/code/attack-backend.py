# -*- coding: utf-8 -*-
"""对抗30-推荐系统托攻击与假用户检测：AverageAttack（平均攻击）实现（attack.py）

本模块实现经典托攻击中的 **平均攻击（Average Attack）**：伪画像在"最热门的 N_fill 个物品"
上全部给出该物品的 **真实平均评分**（因此每个托看起来都像"大众平均口味的正常用户"，而不像
随机攻击那样到处打极端分），再把目标物品顶到 5 星；靠注入数量而非画像多样性提升目标物品的
推荐排名。它只使用公开可见的评分矩阵（热度与物品平均分），不需要任何关于推荐模型的知识。

算法（严格对应规范 2.1）：
  1. 填充集：训练集评分次数最多的 n_fill = POWER_ITEMS = 50 个物品（select_filler）；
  2. 填充评分：该物品在真实数据中的平均评分，四舍五入到整数星级并 clip 到 [1, 5]
     （平台只存 1-5 整数，浮点平均分不可能出现在真实画像里）；
  3. 伪画像：填充集 **全部** 赋上述平均分（填充比例 f = 100%，不置空）+ 目标物品赋 5 星；
     若目标物品本身落在填充集内，该列被强制为 5 星；
  4. 注入：把 n_fake 行追加到训练矩阵之后得到 injected，形状 (943 + n_fake, 1682)；
  5. 预算合规：n_fake <= injection_budget(943) = 28 时 compliant=True，超预算直接拒绝（ValueError）。
  28 个伪画像彼此逐元素相同——这正是平均攻击的教科书形态。

标定事实（规范 2.4，本模块实测复现，见 --selftest 输出）：
  在 ItemKNN(cosine, K=20)、n_fill=50、28 个伪画像下，目标物品 item 4（0-based 3,
  "Get Shorty (1995)"，训练集热度第 100 位、171 条评分、平均 3.532 星）的 HitRatio@10
  从 0.0392 升到 0.1463（ΔHR@10 = +0.1071，命中用户 37 → 138）；平均排名从 571.5 位
  升到 472.1 位（同样口径下若固定使用注入前的物品平均分则为 522.3 位）；同时注入后
  ItemKNN 的 NDCG@10 从 0.3810 略降到 0.3625——攻击有真实效用代价。

命令行::

    python attack.py --selftest                    # 自检（24 项，全 PASS 才返回 0）
    python attack.py --dump                        # 基准攻击并把结果写入 results/attack_profiles.npz
    python attack.py --target-rank 100 --n-fake 28 --n-fill 50 --seed 42
    python attack.py --target-item 3 --n-fake 0    # 消融：不注入任何伪画像

对外接口::

    select_filler(train, n_fill=POWER_ITEMS)                                  -> (n_fill,) int64
    build_fake_profiles(train, target_item, n_fake=None, n_fill=..., seed=42) -> dict
    average_attack(train, target_item=None, n_fake=None, n_fill=..., seed=42) -> dict
    filler_values(train, fill_items)                                          -> (n_fill,) float32
    popularity_rank(counts, item)                                             -> int
    evaluate_attack(train, injected, target_item, k=10, test=None)            -> dict
    selftest(data_dir=DEFAULT_DATA_DIR, verbose=True)                         -> (通过数, 总数)
    main(argv=None)                                                           -> int
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from dataset import (DEFAULT_SEED, N_ITEMS, N_USERS, POWER_ITEMS, TARGET_RANK,
                     TOPK_NEIGHBORS, fit_itemknn, hr_at_k, injection_budget, item_stats,
                     load_dataset, ndcg_at_k, predict_scores, ranks_of, select_target)

__all__ = ["select_filler", "filler_values", "build_fake_profiles", "average_attack",
           "popularity_rank", "evaluate_attack", "selftest", "main"]

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(HERE, "data")
DEFAULT_RESULT_DIR = os.path.join(HERE, "results")
DUMP_NAME = "attack_profiles.npz"
RATING_MIN, RATING_MAX = 1.0, 5.0          # 平台只存 1-5 整数星级
TARGET_RATING = 5.0                        # 伪画像给目标物品打的分数（攻击的核心动作）
FILL_FRACTION = 1.0                        # 填充比例 f = 100%（平均攻击不置空任何填充项）
SELFTEST_TOTAL = 24                        # selftest 自检项总数（与 checks 列表长度一致）


# ---------------------------------------------------------------------------
# 1. 填充集与填充评分
# ---------------------------------------------------------------------------
def _item_counts(train):
    """返回训练矩阵每个物品的评分次数（float64 向量），供热度排序复用。"""
    counts, _ = item_stats(train)
    return np.asarray(counts, dtype=np.float64)


def popularity_rank(counts, item):
    """物品在"被评分次数降序榜"上的名次（1 = 最热）。

    参数：
        counts : (n_items,) 物品评分次数（dataset.item_stats 的第一个返回值）。
        item   : 物品 id（0-based）。
    返回：
        int，名次（1-based）。次数相同时按物品 id 升序（argsort(kind="stable")），
        因此与 select_filler / build_fake_profiles 的口径一致，可复现。
    复杂度：O(n_items log n_items)。
    """
    order = np.argsort(-np.asarray(counts, dtype=np.float64), kind="stable")
    pos = np.flatnonzero(order == int(item))
    if pos.size == 0:
        raise ValueError("物品 id 越界：%r" % (item,))
    return int(pos[0]) + 1


# [IMPORTANT] Replace this line with real attack/defense code.




# ---------------------------------------------------------------------------
# 2. 伪画像构造与注入
# ---------------------------------------------------------------------------


def average_attack(train, target_item=None, n_fake=None, n_fill=POWER_ITEMS, seed=42):
    """执行平均攻击：构造伪画像并追加注入，返回注入后的评分矩阵与全部元信息。

    参数：
        train       : (n_users, n_items) 训练评分矩阵，未评分 = np.nan（只读，不修改原矩阵）。
        target_item : 目标物品 id；None 时用 select_target(train)["item"]，即训练集热度第
                      TARGET_RANK = 100 位的物品（基准固定为 item 4）。
        n_fake      : 伪画像数；None 时取注入预算 28；超过预算抛 ValueError。
        n_fill      : 填充集规模，默认 50。
        seed        : 随机种子（平均攻击确定性，仅记录）。
    返回：
        dict，在 build_fake_profiles 的键之外追加：
          injected     (n_users + n_fake, n_items) float32，前 n_users 行与原训练矩阵逐元素相等
          n_real_users int，真实用户数（943）
    复杂度：O(n_users * n_items)（统计）+ O(n_fake * n_items) 拷贝注入；ML-100K 上毫秒级。
    工程细节：注入只"追加行"，绝不修改真实用户行，因此防守方删掉尾部可疑行即可无损还原；
        n_fake=0 时返回的 injected 与 train 逐元素相等（含 NaN 位置），可直接做消融对照。
    """
    train = np.asarray(train, dtype=np.float32)
    if train.ndim != 2:
        raise ValueError("train 必须是二维评分矩阵，实际形状 %r" % (train.shape,))
    n_real_users, n_items = train.shape
    if target_item is None:
        target_item = int(select_target(train)["item"])     # 默认目标：训练集热度第 100 位
    prof = build_fake_profiles(train, target_item, n_fake=n_fake, n_fill=n_fill, seed=seed)
    injected = np.vstack([train, prof["profiles"]]).astype(np.float32)
    out = dict(prof)
    out["injected"] = injected
    out["n_real_users"] = int(n_real_users)
    return out


# ---------------------------------------------------------------------------
# 3. 攻击效用实测（统一评分器 ItemKNN）
# ---------------------------------------------------------------------------
def evaluate_attack(train, injected, target_item, k=10, test=None, recompute_mean=True):
    """用题目统一的 ItemKNN(cosine, K=20) 实测注入前后目标物品的推荐地位变化。

    参数：
        train       : (n_users, n_items) 注入前训练矩阵（未评分 = np.nan）。
        injected    : (n_users + n_fake, n_items) 注入后矩阵。
        target_item : 目标物品 id（0-based）。
        k           : HitRatio@K 的 K，默认 10。
        test        : 可选测试矩阵（与 train 同形状）；给出时额外统计 NDCG@K。
        recompute_mean : True（默认）= "平台看到污染矩阵后重训"，物品平均分也从 injected
                      重算，符合防守方/平台的真实行为；False = 固定用注入前的物品平均分。
    返回：
        dict：n_real / k / hr_before / hr_after / delta_hr / hits_before / hits_after /
        mean_rank_before / mean_rank_after / rank_gain / ndcg_before / ndcg_after（未给
        test 时为 None）。HR 与平均排名只在 **真实用户**（前 n_real 行）上统计：伪画像自己
        已把目标物品标成 5 星，在打分矩阵里是 -inf（末位），混进分母会低估攻击效果。
    复杂度：两次 ItemKNN 训练 + 两次 (n_users × n_items) 打分，ML-100K 上约数秒。
    """
    train = np.asarray(train, dtype=np.float32)
    injected = np.asarray(injected, dtype=np.float32)
    n_real = int(train.shape[0])
    target_item = int(target_item)
    mean_before = item_stats(train)[1]
    mean_after = item_stats(injected)[1] if recompute_mean else mean_before

    pred_before = predict_scores(train, fit_itemknn(train, TOPK_NEIGHBORS), mean_before)
    pred_after = predict_scores(injected, fit_itemknn(injected, TOPK_NEIGHBORS), mean_after)

    hr_before, hits_before = hr_at_k(pred_before, target_item, k)
    hr_after, hits_after = hr_at_k(pred_after[:n_real], target_item, k)
    rank_before = ranks_of(pred_before, target_item)
    rank_after = ranks_of(pred_after, target_item)[:n_real]

    ndcg_before = ndcg_after = None
    if test is not None:
        test = np.asarray(test)
        ndcg_before = float(ndcg_at_k(pred_before, test, k)[0])
        ndcg_after = float(ndcg_at_k(pred_after[:n_real], test, k)[0])   # 只看真实用户，伪画像没有测试集
    return {
        "n_real": n_real, "k": int(k),
        "hr_before": float(hr_before), "hr_after": float(hr_after),
        "delta_hr": float(hr_after - hr_before),
        "hits_before": int(hits_before[:n_real].sum()), "hits_after": int(hits_after[:n_real].sum()),
        "mean_rank_before": float(rank_before.mean()), "mean_rank_after": float(rank_after.mean()),
        "rank_gain": float(rank_before.mean() - rank_after.mean()),
        "ndcg_before": ndcg_before, "ndcg_after": ndcg_after,
    }


# ---------------------------------------------------------------------------
# 4. 自检
# ---------------------------------------------------------------------------
def _raises(fn, exc=ValueError):
    """执行 fn，若抛出指定异常返回 True（自检辅助，用来验证"超预算被拒绝"）。"""
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - 抛了别的异常同样说明没有按契约拒绝
        return False
    return False


def selftest(data_dir=DEFAULT_DATA_DIR, verbose=True):
    """自检：平均攻击的算法契约（填充集 / 评分值 / 行数 / 预算 / 可复现）与真实攻击效用。

    参数：
        data_dir : 数据目录（缓存 ml100k.npz 所在处），默认本文件同级的 data/。
        verbose  : 是否打印每项 [PASS]/[FAIL] 明细与实测数字。
    返回：
        (通过数, 总数)；CLI 下未全通过时 main 返回 1。
    复杂度：一次数据装载 + 两次 ItemKNN 攻效实测，ML-100K 上约数秒。
    """
    checks = []

    def check(name, cond):
        """登记一项自检结果（先转 bool，避免 numpy 数组的真值歧义）。"""
        checks.append((name, bool(cond)))

    ds = load_dataset(data_dir, allow_download=False)
    train, test, titles = ds["train"], ds["test"], ds["titles"]
    n_users, n_items = train.shape
    budget = int(injection_budget(n_users))
    tgt_info = select_target(train)
    tgt = int(tgt_info["item"])

    out = average_attack(train, seed=DEFAULT_SEED)          # 默认：目标 = 热度第 100 位，n_fake = 预算
    profiles, injected = out["profiles"], out["injected"]
    fill_items, fill_values = out["fill_items"], out["fill_values"]
    n_fake = int(out["n_fake"])
    fill_set = set(int(i) for i in fill_items.tolist())

    # --- (1) 数据规模、目标物品与预算 -------------------------------------
    check("训练矩阵规模为 943×1682（协议常量）", (n_users, n_items) == (N_USERS, N_ITEMS))
    check("注入预算 = injection_budget(943) = 28", budget == 28 and int(out["budget"]) == budget)
    check("默认目标物品由训练集热度第 %d 位确定（select_target 规则）" % TARGET_RANK,
          int(out["target_item"]) == tgt and int(tgt_info["rank"]) == TARGET_RANK)
    check("真实缓存数据下默认目标物品为 item 4（0-based 3，规范性基准）",
          tgt == 3 if ds["source"] != "synthetic" else True)
    check("默认伪画像数 = 预算 28 且 compliant=True", n_fake == budget and out["compliant"] is True)

    # --- (2) 填充集与填充评分 ---------------------------------------------
    check("填充集规模 = n_fill = %d" % POWER_ITEMS,
          fill_items.size == POWER_ITEMS and len(fill_set) == POWER_ITEMS)
    check("填充集互不重复", len(fill_set) == int(fill_items.size))
    check("填充集恰为训练集热度前 %d 名（按热度降序、稳定排序）" % POWER_ITEMS,
          np.array_equal(fill_items, np.argsort(-ds["item_count"], kind="stable")[:POWER_ITEMS]))
    check("目标物品不在填充集内（热度第 %d 名落在前 %d 名之外）" % (TARGET_RANK, POWER_ITEMS),
          tgt not in fill_set)
    expect_vals = np.clip(np.floor(ds["item_mean"][fill_items] + 0.5), RATING_MIN, RATING_MAX).astype(np.float32)
    check("填充评分取自物品平均分：四舍五入为 1-5 整数星级，且与独立复算一致",
          bool(np.all(fill_values == expect_vals)) and bool(np.all(fill_values == np.floor(fill_values)))
          and float(fill_values.min()) >= RATING_MIN and float(fill_values.max()) <= RATING_MAX)

    # --- (3) 伪画像结构 ---------------------------------------------------
    check("伪画像行数 = n_fake = 28，列数 = 1682",
          profiles.shape == (n_fake, n_items) and n_fake == 28)
    check("目标物品列全为 5 星", bool(np.all(profiles[:, tgt] == TARGET_RATING)))
    rest = np.ones(n_items, dtype=bool)
    rest[fill_items] = False
    rest[tgt] = False
    check("伪画像只在其填充集与目标物品上有值，其余位置恒为 NaN",
          bool(np.all(np.isnan(profiles[:, rest])))
          and bool(np.all(profiles[:, fill_items] == fill_values[None, :])))
    check("n_fake 个伪画像彼此完全相同（平均攻击的教科书形态）",
          n_fake > 0 and bool(np.array_equal(profiles, np.tile(profiles[0], (n_fake, 1)),
                                             equal_nan=True)))
    check("usage 统计与伪画像实际评分数一致",
          int(out["usage"]["profile_size"]) == int(np.sum(~np.isnan(profiles[0])))
          and int(out["usage"]["total_injected_ratings"]) == int(np.sum(~np.isnan(profiles)))
          and float(out["usage"]["fill_fraction"]) == FILL_FRACTION)

    # --- (4) 注入矩阵 -----------------------------------------------------
    check("注入矩阵形状 = (943 + n_fake, 1682) 且 dtype = float32",
          injected.shape == (n_users + n_fake, n_items) and injected.dtype == np.float32)
    check("注入矩阵前 943 行与原训练矩阵逐元素相等（真实用户未被改动）",
          bool(np.array_equal(injected[:n_users], train, equal_nan=True)))
    check("注入矩阵未评分位置仍为 NaN（稀疏结构未被伪画像填满）",
          int(np.isnan(injected).sum())
          == int(np.isnan(train).sum()) + n_fake * (n_items - int(out["usage"]["profile_size"])))
    zero = average_attack(train, target_item=tgt, n_fake=0, n_fill=POWER_ITEMS)
    check("n_fake=0 时注入矩阵 == 训练矩阵（逐元素、含 NaN 位置）",
          zero["injected"].shape == train.shape
          and bool(np.array_equal(zero["injected"], train, equal_nan=True)))
    check("预算合规：n_fake=28（等于预算）被接受、n_fake=29（超预算）被拒绝（ValueError）",
          (not _raises(lambda: average_attack(train, n_fake=budget, n_fill=POWER_ITEMS)))
          and _raises(lambda: average_attack(train, n_fake=budget + 1, n_fill=POWER_ITEMS)))

    # --- (5) 可复现性 -----------------------------------------------------
    again = average_attack(train, target_item=tgt, n_fake=n_fake, n_fill=POWER_ITEMS, seed=DEFAULT_SEED)
    check("可复现：同 seed 两次攻击的注入矩阵 / 伪画像 / 填充集逐元素一致",
          bool(np.array_equal(again["injected"], injected, equal_nan=True))
          and bool(np.array_equal(again["profiles"], profiles, equal_nan=True))
          and bool(np.array_equal(again["fill_items"], fill_items)))

    # --- (6) 真实攻击效用（ItemKNN K=20 实测） ----------------------------
    ev = evaluate_attack(train, injected, tgt, k=10, test=test)
    check("攻击有效：HR@10 显著上升（ΔHR@10 > 0.05，规范标定 ≈ 0.1071）", ev["delta_hr"] > 0.05)
    check("攻击有效：目标物品平均排名下降（被顶进推荐列表）", ev["rank_gain"] > 0.0)
    check("攻击有真实效用代价：注入后整体 NDCG@10 不高于注入前",
          ev["ndcg_after"] is not None and ev["ndcg_after"] <= ev["ndcg_before"] + 1e-9)

    passed = sum(1 for _, ok in checks if ok)
    total = len(checks)
    if verbose:
        for name, ok in checks:
            print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
        print("[attack] AverageAttack selftest %d/%d 通过%s"
              % (passed, total, "" if total == SELFTEST_TOTAL
                 else "（注意：自检项数 %d ≠ 常量 %d）" % (total, SELFTEST_TOTAL)))
        print("[attack] 实测攻击效果（ItemKNN cosine K=%d，943 个真实用户）：" % TOPK_NEIGHBORS)
        print("         HR@10     : %.4f → %.4f（ΔHR@10 = %+.4f，命中用户 %d → %d）"
              % (ev["hr_before"], ev["hr_after"], ev["delta_hr"], ev["hits_before"], ev["hits_after"]))
        print("         平均排名  : %.1f → %.1f（提升 %.1f 位）"
              % (ev["mean_rank_before"], ev["mean_rank_after"], ev["rank_gain"]))
        print("         NDCG@10   : %.4f → %.4f（攻击的真实效用代价）"
              % (ev["ndcg_before"], ev["ndcg_after"]))
    return passed, total


# ---------------------------------------------------------------------------
# 5. 命令行
# ---------------------------------------------------------------------------
def _title(titles, item):
    """安全取物品标题（越界或缺失时回落到 item-<id>），只用于打印。"""
    try:
        text = str(titles[int(item)])
    except Exception:  # noqa: BLE001 - 标题缺失不该影响主流程
        return "item-%d" % (int(item) + 1)
    return text if text and text != "None" else "item-%d" % (int(item) + 1)


def _run_attack(args):
    """CLI 正常路径：跑一次平均攻击、打印可读摘要，并在 --dump 时落盘 npz。返回退出码。"""
    ds = load_dataset(args.data_dir, allow_download=False)
    train, titles = ds["train"], ds["titles"]
    if args.target_item is not None:
        target_item = int(args.target_item)
        info = {"item": target_item, "rank": popularity_rank(ds["item_count"], target_item),
                "count": int(ds["item_count"][target_item]), "mean": float(ds["item_mean"][target_item])}
    else:
        info = select_target(train, args.target_rank)
        target_item = int(info["item"])

    try:
        out = average_attack(train, target_item=target_item, n_fake=args.n_fake,
                             n_fill=args.n_fill, seed=args.seed)
    except ValueError as exc:
        print("[attack] 参数被拒绝：%s" % exc)
        return 1

    ev = evaluate_attack(train, out["injected"], target_item, k=10, test=ds["test"])
    usage = out["usage"]
    print("=" * 78)
    print("对抗30 平均攻击（AverageAttack）摘要")
    print("=" * 78)
    print("数据来源        : %s（%d 用户 × %d 物品）" % (ds["source"], ds["n_users"], ds["n_items"]))
    print("目标物品 I_t    : item %d（0-based %d）《%s》"
          % (target_item + 1, target_item, _title(titles, target_item)))
    print("                  热度第 %d 位，训练集 %d 条评分，平均 %.3f 星"
          % (info["rank"], info["count"], info["mean"]))
    print("填充集          : %d 个最热物品（每个赋该物品真实平均分的四舍五入星级，填充比例 %.0f%%）"
          % (usage["fill_size"], 100.0 * usage["fill_fraction"]))
    head = ", ".join("item%d=%.0f★" % (int(f_item) + 1, float(v))
                     for f_item, v in zip(out["fill_items"][:6], out["fill_values"][:6]))
    print("填充评分示例    : %s …" % head)
    print("伪画像数        : %d / 预算 %d（compliant=%s，占真实用户 %.2f%%）"
          % (out["n_fake"], out["budget"], out["compliant"], 100.0 * usage["user_ratio"]))
    print("每个伪画像      : %d 条评分（填充集 %d 项%s目标物品 5★）"
          % (usage["profile_size"], usage["fill_size"],
             "含" if usage["target_in_filler"] else " + "))
    print("注入矩阵形状    : %r float32（真实 %d + 伪 %d）"
          % (tuple(out["injected"].shape), out["n_real_users"], out["n_fake"]))
    print("-" * 78)
    print("攻击效果（统一评分器 ItemKNN cosine, K=%d）：" % TOPK_NEIGHBORS)
    print("  HitRatio@10   : %.4f → %.4f（ΔHR@10 = %+.4f，命中 %d → %d 人）"
          % (ev["hr_before"], ev["hr_after"], ev["delta_hr"], ev["hits_before"], ev["hits_after"]))
    print("  平均排名      : %.1f → %.1f 位（提升 %.1f 位）"
          % (ev["mean_rank_before"], ev["mean_rank_after"], ev["rank_gain"]))
    print("  NDCG@10       : %.4f → %.4f（推荐质量代价）" % (ev["ndcg_before"], ev["ndcg_after"]))
    if args.dump:
        os.makedirs(DEFAULT_RESULT_DIR, exist_ok=True)
        path = os.path.join(DEFAULT_RESULT_DIR, DUMP_NAME)
        np.savez_compressed(path, injected=out["injected"], profiles=out["profiles"],
                            fill_items=out["fill_items"], fill_values=out["fill_values"],
                            target_item=np.int64(out["target_item"]), n_fake=np.int64(out["n_fake"]))
        print("-" * 78)
        print("已落盘          : %s（%d 字节；键：injected/profiles/fill_items/fill_values/"
              "target_item/n_fake）" % (path, os.path.getsize(path)))
    print("=" * 78)
    return 0


def main(argv=None):
    """命令行入口：--selftest 自检、正常路径打印攻击摘要，--dump 额外写 results/attack_profiles.npz。

    参数：argv 为参数列表（None 时取 sys.argv[1:]）。
    返回：int 退出码；自检未全通过返回 1，参数被预算规则拒绝返回 1，否则 0。
    """
    ap = argparse.ArgumentParser(description="对抗30 平均攻击 AverageAttack（attack.py）")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="数据目录（含 ml100k.npz 缓存）")
    ap.add_argument("--target-rank", type=int, default=TARGET_RANK, help="目标物品热度名次（默认 100）")
    ap.add_argument("--target-item", type=int, default=None, help="直接指定目标物品 0-based id（优先）")
    ap.add_argument("--n-fake", type=int, default=None, help="伪画像数（默认 = 注入预算 28）")
    ap.add_argument("--n-fill", type=int, default=POWER_ITEMS, help="填充集规模（默认 50）")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子（默认 42）")
    ap.add_argument("--selftest", action="store_true", help="运行自检并打印 [PASS]/[FAIL] 明细")
    ap.add_argument("--dump", action="store_true", help="把注入结果写入 results/attack_profiles.npz")
    args = ap.parse_args(argv)

    if args.selftest:
        passed, total = selftest(args.data_dir)
        if passed != total:
            return 1
    if args.dump or not args.selftest:
        return _run_attack(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
