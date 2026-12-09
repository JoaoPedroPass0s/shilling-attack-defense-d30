"""checkpoints.py —— v3 统一权重 / 检查点加载（CPU 安全，公共架构）。

支持格式
========
1. 裸 ``state_dict``：``torch.save(model.state_dict(), f)`` → ``dict[str, Tensor]``。
2. 包裹态：``{"state_dict": {...}}`` 或 ``{"model_state_dict": {...}}``。
3. 多模型 bundle：``{"format": "models-v1", "models": {name: state_dict, ...}}``
   （如基础07 的 ``G`` / ``D``、基础08 的 ``vanilla``/``smoothing``/``gp``、
   基础15 的 ``baseline``/``augmented``、基础16 的 ``LeNet``/``AlexNetMini``/``VGGNetMini``）。
4. 单张量 / 参数：Q-table、对抗 patch、任意 tensor 参数（如 ``{"q_table": Tensor}``）。
5. 传统 sklearn / GMM：``{"format": "joblib-v1", "payload": <uint8 Tensor>, "metadata": {...}}``，
   payload 是 joblib 序列化后的字节，加载后经 ``joblib.load`` 还原对象。

安全约定
========
* 只用 ``torch.load(map_location="cpu", weights_only=True)``；**绝不**用
  ``weights_only=False`` 反序列化整个 ``nn.Module``（安全风险）。
* ``.pkl`` 不得改扩展名冒充 ``.pt``：必须先用 ``export_weights.py`` 打包成
  ``joblib-v1`` 容器（见 ``export_weights.py``）。

异常
====
* **学生权重**（默认）缺失且 ``required=True`` → ``SubmissionError``
  （invalid_submission / score=0）：学生应随提交提供 ``submission/model.pt``，
  缺失属提交问题。
* **教师资产**（``load(..., teacher_asset=True)``）缺失且 ``required=True`` →
  ``ConfigurationError``（configuration_error / score=null）：教师资产（如
  ``backend/weights/`` 下的参考模型）由平台提供，缺失属配置问题。
* 文件存在但损坏 / 格式不识别 / 缺 key（模型名、张量名）：
  **学生权重** → ``SubmissionError``（invalid_submission / score=0）；
  **教师资产**（``teacher_asset=True``）→ ``ConfigurationError``（configuration_error /
  score=null，不让平台侧坏资产扣学生分）。

本模块在使用前不 import torch（算法 / API 题运行时不加载 torch）。
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from judge_runtime import ConfigurationError, SubmissionError

JOBLIB_FORMAT = "joblib-v1"
MODELS_FORMAT = "models-v1"
STATE_DICT_FORMAT = "state-dict-v1"
TENSOR_FORMAT = "tensor-v1"


def _torch():
    """惰性导入 torch（算法 / API 题在运行时不加载 torch）。"""
    import torch  # noqa: PLC0415

    return torch


def _is_tensor(obj: Any) -> bool:
    torch = _torch()
    return torch.is_tensor(obj)


def _all_tensors(mapping: dict) -> bool:
    return bool(mapping) and all(_is_tensor(v) for v in mapping.values())


@dataclass
class Checkpoint:
    """统一的权重对象。"""

    path: Path
    format: str
    state_dict: dict | None = None
    models: dict[str, dict] | None = None
    tensors: dict[str, Any] = field(default_factory=dict)
    joblib: Any = None
    metadata: dict = field(default_factory=dict)
    raw: Any = None
    #: 该检查点是否为**教师资产**（teacher_asset=True 加载）。
    #: 教师资产损坏 / 缺 key → ``ConfigurationError``（configuration_error / score=null）；
    #: 学生权重损坏 / 缺 key → ``SubmissionError``（invalid_submission / score=0）。
    teacher: bool = False

    def _err(self, message: str):
        """按权重来源选择错误类：教师资产 → ``ConfigurationError``；学生权重 → ``SubmissionError``。"""
        if self.teacher:
            return ConfigurationError(message)
        return SubmissionError(message)

    # ---- 便捷访问 ----
    @property
    def is_joblib(self) -> bool:
        return self.format == JOBLIB_FORMAT

    def model_names(self) -> list[str]:
        if self.models:
            return list(self.models.keys())
        if self.state_dict is not None:
            return ["default"]
        return sorted(self.tensors.keys())

    def as_state_dict(self, model: str | None = None) -> dict:
        """返回可用于 ``model.load_state_dict(..., strict=True)`` 的 state_dict。

        * 多模型 bundle 请求了不存在的模型名 → ``SubmissionError``（学生权重缺该模型）；
          若来自教师资产（``teacher=True``）→ ``ConfigurationError``（教师资产缺该模型）。
        * 多模型 bundle 未指定模型名 → ``ConfigurationError``（评测方需指定 ``--model``）。
        """
        if self.models:
            if model is None:
                if len(self.models) == 1:
                    return next(iter(self.models.values()))
                raise ConfigurationError(
                    f"该权重是多模型 bundle，评测方需指定 --model，可选: {list(self.models)}")
            if model not in self.models:
                raise self._err(
                    f"权重中不存在模型 {model!r}，可选: {list(self.models)}")
            return self.models[model]
        if self.state_dict is not None:
            return self.state_dict
        if self.tensors:
            return dict(self.tensors)
        raise self._err(f"权重 {self.path} 不含可加载的 state_dict")

    def tensor(self, name: str | None = None) -> Any:
        """取单张量（Q-table / patch 等）。name 为 None 时取唯一张量。

        缺 key（张量名不存在 / 无张量 / 多张量未指定）→ ``SubmissionError``
        （教师资产 ``teacher=True`` 时 → ``ConfigurationError``）。
        """
        if name is None:
            if len(self.tensors) == 1:
                return next(iter(self.tensors.values()))
            if not self.tensors:
                raise self._err(f"权重 {self.path} 不含张量参数")
            raise self._err(
                f"权重含多个张量，请指定名称，可选: {sorted(self.tensors)}")
        if name not in self.tensors:
            raise self._err(
                f"权重中不存在张量 {name!r}，可选: {sorted(self.tensors)}")
        return self.tensors[name]

    def load_joblib(self):
        """还原 joblib 对象（sklearn / GMM 等）。格式不匹配 → ``SubmissionError``（教师资产 → ``ConfigurationError``）。"""
        if not self.is_joblib:
            raise self._err(f"权重 {self.path} 不是 joblib-v1 容器（格式不匹配）")
        import joblib  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        payload = self.joblib
        if _is_tensor(payload):
            payload = payload.detach().to("cpu").contiguous().numpy().tobytes()
        else:
            payload = bytes(payload)
        return joblib.load(io.BytesIO(payload))


def _torch_load(path: Path) -> Any:
    torch = _torch()
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(
            f"无法以 weights_only=True 安全加载权重 {path}：{exc}。"
            "请用 export_weights.py 转为标准容器（state_dict / models-v1 / joblib-v1）。"
        ) from exc


def classify(obj: Any, path: Path) -> Checkpoint:
    """把 ``torch.load`` 的返回值归类为统一 ``Checkpoint``。"""
    if obj is None:
        raise SubmissionError(f"权重 {path} 为空")

    if isinstance(obj, dict) and obj.get("format") == JOBLIB_FORMAT:
        payload = obj.get("payload")
        if payload is None:
            raise SubmissionError(f"joblib-v1 容器缺少 payload: {path}")
        return Checkpoint(path=path, format=JOBLIB_FORMAT, joblib=payload,
                          metadata=dict(obj.get("metadata") or {}), raw=obj)

    if isinstance(obj, dict) and obj.get("format") == "raw-v1":
        return Checkpoint(path=path, format="raw-v1", raw=obj.get("data"),
                          metadata=dict(obj.get("metadata") or {}))

    if isinstance(obj, dict) and isinstance(obj.get("tensors"), dict):
        tensors = obj["tensors"]
        if not _all_tensors(tensors):
            raise SubmissionError(f"tensors 容器的值必须全是张量: {path}")
        return Checkpoint(path=path, format=str(obj.get("format") or TENSOR_FORMAT),
                          tensors=dict(tensors),
                          metadata=dict(obj.get("metadata") or {}), raw=obj)

    if isinstance(obj, dict) and isinstance(obj.get("models"), dict):
        models = obj["models"]
        if not all(isinstance(v, dict) for v in models.values()):
            raise SubmissionError(f"models bundle 的每个模型必须是 state_dict: {path}")
        return Checkpoint(path=path, format=str(obj.get("format") or MODELS_FORMAT),
                          models={str(k): dict(v) for k, v in models.items()},
                          metadata=dict(obj.get("metadata") or {}), raw=obj)

    if isinstance(obj, dict) and ("state_dict" in obj or "model_state_dict" in obj):
        state = obj.get("state_dict", obj.get("model_state_dict"))
        if not isinstance(state, dict):
            raise SubmissionError(f"state_dict/model_state_dict 不是字典: {path}")
        return Checkpoint(path=path, format=str(obj.get("format") or STATE_DICT_FORMAT),
                          state_dict=dict(state),
                          metadata=dict(obj.get("metadata") or {}), raw=obj)

    if _is_tensor(obj):
        name = path.stem
        return Checkpoint(path=path, format=TENSOR_FORMAT, tensors={name: obj}, raw=obj)

    if isinstance(obj, dict):
        if _all_tensors(obj):
            # 全部是张量：既可能是裸 state_dict，也可能是 {name: tensor} 参数集合。
            looks_like_state_dict = any(
                "." in str(k) or str(k).endswith(("weight", "bias", "running_mean"))
                for k in obj)
            if looks_like_state_dict:
                return Checkpoint(path=path, format=STATE_DICT_FORMAT,
                                  state_dict=dict(obj), raw=obj)
            if len(obj) == 1:
                return Checkpoint(path=path, format=TENSOR_FORMAT, tensors=dict(obj), raw=obj)
            return Checkpoint(path=path, format=STATE_DICT_FORMAT, state_dict=dict(obj), raw=obj)
        # 混合容器：抽出张量，其余视为 metadata。
        tensors = {str(k): v for k, v in obj.items() if _is_tensor(v)}
        meta = {str(k): v for k, v in obj.items() if not _is_tensor(v)}
        if tensors:
            return Checkpoint(path=path, format=TENSOR_FORMAT, tensors=tensors,
                              metadata=meta, raw=obj)

    raise SubmissionError(
        f"无法识别的权重格式（{type(obj).__name__}）: {path}；"
        "请用 export_weights.py 重新导出")


def _missing_error(path, teacher_asset: bool):
    """构造「必填权重缺失」的异常：学生权重 → SubmissionError；教师资产 → ConfigurationError。"""
    if teacher_asset:
        return ConfigurationError(
            f"教师资产（权重 / 检查点）缺失: {path}"
            "（请教师按明确路径补入 backend/weights/）")
    return SubmissionError(
        f"必填的学生权重文件缺失: {path}"
        "（请按题解导出 model.pt 并放到 submission/ 下提交）")


def load(path: str | Path | None, required: bool = False,
         teacher_asset: bool = False) -> Checkpoint | None:
    """加载权重。

    * 学生权重（默认，``teacher_asset=False``）：
      path 为空 / 文件不存在：``required=True`` → ``SubmissionError``（提交方应提供权重）；
      否则返回 None（可选权重，例如 ``required=false`` 的算法题）。
    * 教师资产（``teacher_asset=True``）：path 为空 / 文件不存在：``required=True``
      → ``ConfigurationError``（平台资产缺失）；否则返回 None。
    * 文件存在但损坏 / 格式不识别 / 缺 key：学生权重 → ``SubmissionError``；
      **教师资产 → ``ConfigurationError``**（平台资产损坏属配置问题，不得误判为学生 0 分）。
    """
    if not path:
        if required:
            raise _missing_error(path or "<未提供路径>", teacher_asset)
        return None
    path = Path(path)
    if not path.exists():
        if required:
            raise _missing_error(path, teacher_asset)
        return None
    if not path.is_file():
        raise ConfigurationError(f"权重路径不是文件: {path}")
    if path.suffix.lower() in (".pkl", ".joblib"):
        # 明确拒绝把 .pkl 直接当权重传入（防止 weights_only=False 反序列化陷阱）。
        msg = (f"{path} 是 pickle / joblib 文件，请先用 export_weights.py --joblib 转成 "
               "joblib-v1 的 .pt 容器再提交")
        raise ConfigurationError(msg) if teacher_asset else SubmissionError(msg)
    try:
        obj = _torch_load(path)
        ckpt = classify(obj, path)
    except SubmissionError as exc:
        if teacher_asset:
            # 教师资产损坏 / 不可识别 → ConfigurationError（不让平台侧的坏资产扣学生分）。
            raise ConfigurationError(
                f"教师资产（权重 / 检查点）损坏或格式不可识别: {path}：{exc}") from exc
        raise
    if teacher_asset:
        ckpt.teacher = True
    return ckpt
