#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""local_train_reco30.py —— 学生**本地**训练 / 导出工具（推荐系统对抗 30：A30 / D30）。

本文件由 ``开发工具/implement_reco30.py`` 复制到题目 ``student/`` 目录；供**学生自己**在本机
运行，**不是**服务器评测器（平台 / 主代理不运行它）。它做三件事：

1. 用 ``judge_runtime.synthesize_role_module`` 把**你已填写**的 ``submission/blank.py`` 与题包
   ``backend/code/<role>-backend.py`` **自动合并**（你无需阅读 backend 全文、也无需手工拼装），
   得到可调用的 ``build_fake_profiles`` / ``FeatureBasedProfileDetector``；
2. 在本地固定数据（``backend/code/data/ml100k.npz``，**不下载 / 不合成**）上**真实执行**你提交的
   算法并训练统一模型：
     * A30：**纯算法设计类，无需本地训练 / 无需上传 model.pt**（本工具只做槽位冒烟检查）；
     * D30：构造 ``FeatureBasedProfileDetector`` 并 ``fit``（历史攻击模拟 + 真实用户负样本）；
3. 把训练产物导出为平台可加载的统一 ``model.pt`` 容器（服务器只做纯推理，**绝不**训练）：

     * A30：无（``weights.required=false``，完成 blank 即可提交）。
     * D30：``joblib-v1``：``{"format": "joblib-v1", "payload": <uint8 Tensor>}``，payload 是
       ``joblib.dump`` 的**已拟合检测器属性**字典（``clf`` / ``scaler`` / ``model`` / ``n_fill`` /
       ``seed`` / ``feature_names`` / ``importances``）。

用法（在 ``student/`` 目录内）::

    python local_train_reco30.py --problem A30                 # A30 纯算法：只做槽位冒烟（无需 model.pt）
    python local_train_reco30.py --problem D30
    python local_train_reco30.py --problem D30 --model logreg  # 消融对照
    python local_train_reco30.py --list

绝不使用 ``weights_only=False``；不反序列化整 ``nn.Module``；不做任何评测 / 打分。
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import io
import json
import sys
from pathlib import Path

# 本文件位于 <package>/student/ 下；包根为其父目录。
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKEND = ROOT / "backend" / "code"
DEFAULT_SUBMISSION = ROOT / "submission" / "blank.py"
DEFAULT_OUT = ROOT / "submission" / "model.pt"

SUPPORTED = ("A30", "D30")

# D30 检测器本地训练超参（仅本地训练使用）。
DETECT_SEED = 42
DETECT_N_FILL = 50
DETECT_NEGATIVES = 300
DETECT_PER_KIND = 60


# --------------------------------------------------------------------------- #
# 惰性导入 + 模块加载
# --------------------------------------------------------------------------- #
def _torch():
    import torch  # noqa: PLC0415

    return torch


def _np():
    import numpy as np  # noqa: PLC0415

    return np


def _load_from(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载模块: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _ensure(name: str):
    if name in sys.modules:
        return sys.modules[name]
    return importlib.import_module(name)


def _paths(args):
    code_dir = Path(args.backend).resolve()
    submission = Path(args.submission).resolve()
    out = Path(args.out).resolve()
    return code_dir, submission, out


def _synthesize(role: str, code_dir: Path, submission: Path):
    """把学生已填 blank 与 <role>-backend.py 自动合并，返回已注入 sys.modules[role] 的模块。"""
    import judge_runtime  # noqa: PLC0415 - 包根已在 sys.path

    blank_path = submission
    backend_path = code_dir / f"{role}-backend.py"
    if not blank_path.exists():
        raise SystemExit(f"未找到学生提交文件: {blank_path}")
    if not backend_path.exists():
        raise SystemExit(f"未找到后台框架: {backend_path}")
    blank = judge_runtime.read_text(blank_path)
    backend = judge_runtime.read_text(backend_path)
    try:
        return judge_runtime.synthesize_role_module(role, blank, backend)
    except judge_runtime.SubmissionError as exc:
        raise SystemExit(f"合成失败（请先完成 blank 中的 TODO）：{exc}") from exc
    except judge_runtime.ConfigurationError as exc:
        raise SystemExit(f"合成配置错误：{exc}") from exc


def _load_fixed_dataset(code_dir: Path):
    """读取题包内固定 ml100k.npz 的基准划分（不下载 / 不合成兜底）。"""
    np = _np()
    npz = code_dir / "data" / "ml100k.npz"
    if not npz.exists():
        raise SystemExit(f"缺少固定数据资产: {npz}（禁止下载 / 合成替代）")
    ds = _ensure("dataset")
    # allow_download=False：缓存优先、绝不联网、绝不合成（缺缓存会显式报错）。
    return ds, ds.load_dataset(allow_download=False)


# --------------------------------------------------------------------------- #
# 导出容器
# --------------------------------------------------------------------------- #
def _save_joblib(out: Path, payload: dict, metadata: dict) -> None:
    """把已拟合检测器属性字典打包为 joblib-v1 容器。"""
    torch = _torch()
    np = _np()
    import joblib  # noqa: PLC0415

    buf = io.BytesIO()
    joblib.dump(payload, buf)
    raw = buf.getvalue()
    tensor = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
    container = {"format": "joblib-v1", "payload": tensor, "metadata": dict(metadata)}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(container, out)


# --------------------------------------------------------------------------- #
# 各题本地流程
# --------------------------------------------------------------------------- #
def _run_a30(code_dir: Path, submission: Path, out: Path) -> dict:
    """A30 纯算法设计类：只做槽位冒烟（构造伪画像 + 预算校验），**不训练 / 不导出 model.pt**。"""
    np = _np()
    mod = _synthesize("attack", code_dir, submission)
    _ds_mod, ds = _load_fixed_dataset(code_dir)
    train = np.asarray(ds["train"], dtype=np.float32)
    budget = int(ds["budget"])
    target = int(ds["target"]["item"])

    for sym in ("select_filler", "filler_values", "build_fake_profiles"):
        if not callable(getattr(mod, sym, None)):
            raise SystemExit(f"学生模块缺少入口符号 {sym}（请先完成 blank 中的 TODO）")

    prof = mod.build_fake_profiles(train, target)
    profiles = np.asarray(prof["profiles"], dtype=np.float32)
    if profiles.shape[0] > budget:
        raise SystemExit(f"伪画像数 {profiles.shape[0]} 超出预算 {budget}")
    injected = np.vstack([train, profiles]).astype(np.float32)
    print("[A30] 槽位冒烟通过：伪画像 %d 个（预算 %d），注入矩阵 %s，目标物品 0-based %d。"
          % (profiles.shape[0], budget, injected.shape, target))
    print("[A30] A30 为纯算法设计类（weights.required=false）：**无需本地训练 / 无需上传 model.pt**，"
          "完成 blank 后直接提交即可（服务器用题目自带确定性 ItemKNN 评分器重算攻击曝光）。")
    return {"problem": "A30", "out": None, "format": "none",
            "n_fake": int(profiles.shape[0]), "target_item": int(target), "budget": int(budget),
            "note": "纯算法设计类：无需 model.pt（本工具只做槽位冒烟）"}


def _run_d30(code_dir: Path, submission: Path, out: Path, model_name: str) -> dict:
    np = _np()
    mod = _synthesize("defense", code_dir, submission)
    _ds_mod, ds = _load_fixed_dataset(code_dir)
    train = np.asarray(ds["train"], dtype=np.float32)
    det_cls = getattr(mod, "FeatureBasedProfileDetector", None)
    if det_cls is None:
        raise SystemExit("学生模块缺少 FeatureBasedProfileDetector（请先完成 blank 中的 TODO）")

    print("[D30] 本地训练检测器（model=%s, n_fill=%d, seed=%d）..."
          % (model_name, DETECT_N_FILL, DETECT_SEED))
    det = det_cls(model=model_name, n_fill=DETECT_N_FILL, seed=DETECT_SEED)
    det.fit(train, negatives=DETECT_NEGATIVES, per_kind=DETECT_PER_KIND, verbose=True)

    if model_name == "logreg":
        from sklearn.pipeline import Pipeline  # noqa: PLC0415
        if not isinstance(det.clf, Pipeline):
            raise SystemExit("logreg 检测器的 clf 应为 Pipeline(scaler, clf)")
        clf = det.clf.named_steps["clf"]
        scaler = det.clf.named_steps["scaler"]
    else:
        clf = det.clf
        scaler = None
    payload = {
        "clf": clf,
        "scaler": scaler,
        "model": model_name,
        "n_fill": int(DETECT_N_FILL),
        "seed": int(DETECT_SEED),
        "feature_names": list(getattr(det, "feature_names", [])),
        "importances": np.asarray(getattr(det, "importances", []), dtype=np.float64),
    }
    _save_joblib(out, payload, {"problem": "D30", "role": "defense", "model": model_name,
                                "n_fill": int(DETECT_N_FILL), "seed": int(DETECT_SEED)})
    return {"problem": "D30", "out": str(out), "format": "joblib-v1", "model": model_name,
            "n_fill": int(DETECT_N_FILL),
            "feature_names": list(getattr(det, "feature_names", []))}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="本地训练 / 导出统一 model.pt（学生运行，服务器不运行）")
    ap.add_argument("--problem", help="题目 ID：A30 / D30")
    ap.add_argument("--submission", default=str(DEFAULT_SUBMISSION), help="你填写后的 blank.py")
    ap.add_argument("--backend", default=str(DEFAULT_BACKEND), help="题包 backend/code 目录")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出 model.pt 路径")
    ap.add_argument("--model", default="rf", choices=("rf", "logreg"), help="D30 检测器模型（默认 rf）")
    ap.add_argument("--list", action="store_true", help="打印支持的题目")
    args = ap.parse_args(argv)

    if args.list or not args.problem:
        print(json.dumps({"supported": list(SUPPORTED),
                          "A30": "纯算法设计类：无需训练 / 无需 model.pt（本工具只做槽位冒烟）",
                          "D30": "本地 fit 检测器 → 导出 joblib-v1（clf/scaler）"},
                         ensure_ascii=False, indent=2))
        return 0

    pid = args.problem.strip().upper()
    if pid not in SUPPORTED:
        raise SystemExit(f"不支持的题目 {pid}（支持：{', '.join(SUPPORTED)}）")

    code_dir, submission, out = _paths(args)
    for path in (str(ROOT), str(code_dir)):
        if path not in sys.path:
            sys.path.insert(0, path)

    if pid == "A30":
        report = _run_a30(code_dir, submission, out)
    else:
        report = _run_d30(code_dir, submission, out, args.model)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n完成：请把 {out} 放到 submission/model.pt，与填写后的 blank.py 一起提交。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
