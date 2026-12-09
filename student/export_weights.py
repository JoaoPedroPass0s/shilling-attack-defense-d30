#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""export_weights.py —— v3 权重导出 / 归一化工具（公共架构，学生与教师共用）。

把学生本地训练得到的各种模型文件统一导出为题目 backend 可直接加载的 ``.pt`` 容器。
**所有加载都走 torch.load(weights_only=True)**：不反序列化整 nn.Module。

支持：
  1. ``--input old.pth``            单文件（裸 state_dict / 已包裹），归一化重存。
                                    基础06 的字符表按原结构保留（raw-v1）。
  2. ``--model NAME=path``          可重复；把多个模型打包成 models bundle
                                    （基础07 G/D；08 vanilla/smoothing/gp；15 baseline/augmented；
                                     16 LeNet/AlexNetMini/VGGNetMini）。
  3. ``--q-table path.npy``         把 Q 表（numpy .npy）转成 tensor 容器（基础09）。
  4. ``--joblib old.pkl``           传统 sklearn / GMM 模型：joblib 序列化字节装进
                                    ``{"format": "joblib-v1", "payload": <uint8 Tensor>}``。
                                    —— 不得把 .pkl 改扩展名冒充 .pt。
  5. ``--metadata k=v`` / ``--metadata-file f.json``   附带到容器的 metadata。

用法示例：
    python export_weights.py --input student.pth --output model.pt
    python export_weights.py --model G=g.pt --model D=d.pt --output model.pt
    python export_weights.py --q-table q_table.npy --output model.pt
    python export_weights.py --joblib gmm.pkl --metadata note=baseline --output model.pt
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

STATE_DICT_FORMAT = "state-dict-v1"
MODELS_FORMAT = "models-v1"
TENSOR_FORMAT = "tensor-v1"
JOBLIB_FORMAT = "joblib-v1"
RAW_FORMAT = "raw-v1"


def _torch():
    import torch  # noqa: PLC0415

    return torch


def _safe_load(path: Path):
    torch = _torch()
    return torch.load(path, map_location="cpu", weights_only=True)


def _is_tensor(obj) -> bool:
    return _torch().is_tensor(obj)


def _all_tensors(mapping: dict) -> bool:
    return bool(mapping) and all(_is_tensor(v) for v in mapping.values())


def _unwrap_state(obj):
    """把 state_dict / model_state_dict 包裹展开为裸 state_dict；否则原样返回。"""
    if isinstance(obj, dict):
        if isinstance(obj.get("state_dict"), dict):
            return obj["state_dict"]
        if isinstance(obj.get("model_state_dict"), dict):
            return obj["model_state_dict"]
    return obj


def _parse_kv(pairs) -> dict:
    out: dict = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--metadata 需要 k=v 形式，得到: {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value
    return out


def _load_metadata_file(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise SystemExit("--metadata-file 必须是 JSON 对象")
    return data


def _wrap_single(obj, metadata: dict) -> dict:
    if isinstance(obj, dict):
        if obj.get("format"):
            wrapper = dict(obj)
        elif isinstance(obj.get("state_dict"), dict):
            wrapper = {"format": STATE_DICT_FORMAT, "state_dict": obj["state_dict"]}
        elif isinstance(obj.get("model_state_dict"), dict):
            wrapper = {"format": STATE_DICT_FORMAT, "state_dict": obj["model_state_dict"]}
        elif isinstance(obj.get("models"), dict):
            wrapper = {"format": MODELS_FORMAT, "models": obj["models"]}
        elif _all_tensors(obj):
            wrapper = {"format": STATE_DICT_FORMAT, "state_dict": obj}
        else:
            wrapper = {"format": RAW_FORMAT, "data": obj}
    elif _is_tensor(obj):
        wrapper = {"format": TENSOR_FORMAT, "tensors": {Path("model").stem: obj}}
    else:
        wrapper = {"format": RAW_FORMAT, "data": obj}
    if metadata:
        wrapper.setdefault("metadata", {}).update(metadata)
    return wrapper


def _joblib_payload(obj):
    import joblib  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    buf = io.BytesIO()
    joblib.dump(obj, buf)
    raw = buf.getvalue()
    return _torch().from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())


def build(args) -> dict:
    metadata = _load_metadata_file(args.metadata_file)
    metadata.update(_parse_kv(args.metadata))

    modes = [bool(args.input), bool(args.model), bool(args.q_table), bool(args.joblib)]
    if sum(modes) != 1:
        raise SystemExit("请在 --input / --model / --q-table / --joblib 中恰好选择一种")

    if args.model:
        models: dict[str, dict] = {}
        for spec in args.model:
            if "=" not in spec:
                raise SystemExit(f"--model 需要 NAME=PATH 形式，得到: {spec!r}")
            name, path = spec.split("=", 1)
            obj = _safe_load(Path(path))
            state = _unwrap_state(obj)
            if _is_tensor(state):
                state = {name: state}
            if not isinstance(state, dict) or not _all_tensors(state):
                raise SystemExit(f"模型 {name}（{path}）不是 state_dict")
            models[name.strip()] = dict(state)
        wrapper = {"format": MODELS_FORMAT, "models": models}
        if metadata:
            wrapper["metadata"] = metadata
        return wrapper

    if args.q_table:
        import numpy as np  # noqa: PLC0415

        arr = np.load(args.q_table)
        tensor = _torch().from_numpy(arr.copy())
        wrapper = {"format": TENSOR_FORMAT, "tensors": {"q_table": tensor}}
        if metadata:
            wrapper["metadata"] = metadata
        return wrapper

    if args.joblib:
        import joblib  # noqa: PLC0415

        obj = joblib.load(args.joblib)
        wrapper = {"format": JOBLIB_FORMAT, "payload": _joblib_payload(obj)}
        if metadata:
            wrapper["metadata"] = metadata
        return wrapper

    obj = _safe_load(Path(args.input))
    return _wrap_single(obj, metadata)


def main() -> int:
    ap = argparse.ArgumentParser(description="v3 权重导出 / 归一化工具（weights_only=True）")
    ap.add_argument("--input", help="单个旧 .pth / .pt 文件")
    ap.add_argument("--model", action="append", default=[],
                    help="NAME=PATH，可重复；打包为多模型 bundle")
    ap.add_argument("--q-table", help="Q 表 .npy 文件")
    ap.add_argument("--joblib", help="旧 sklearn / GMM .pkl（joblib）文件")
    ap.add_argument("--metadata", action="append", default=[], help="k=v，可重复")
    ap.add_argument("--metadata-file", help="JSON 元数据文件")
    ap.add_argument("--output", required=True, help="输出 .pt 文件")
    args = ap.parse_args()

    wrapper = build(args)
    torch = _torch()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(wrapper, out)
    fmt = wrapper.get("format")
    print(f"已导出: {out}  (format={fmt})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
