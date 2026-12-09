"""judge_runtime.py —— v3 公共评测运行时（所有题目共用，不含任何题目专属评测逻辑）。

本模块是「公共架构」的一部分：只提供可复用的纯函数与轻量数据结构，供各题
``main.py`` 与后续要实现的 ``evaluator.py`` 调用。它**不做评测、不打分、不占位**。

职责
====
1. 对抗题（attack / defense）：
   * 以 AST 方式读取学生提交的 ``<role>-blank.py`` 与题目的 ``<role>-backend.py``，
     把 blank 的每个顶层语句（含 import / helper / 入口函数）插入 backend 中**唯一**
     的 ``[IMPORTANT]`` 占位符处，逻辑与旧 ``assemble.py`` 完全一致；
   * 保留 ``__future__`` 导入并按需合并、去重，绝不漏 import；
   * 拒绝仍含真实 ``raise NotImplementedError('TODO ...')`` 的提交；
   * 把合成模块写入 ``sys.modules[role]``（``attack`` / ``defense``），另一侧仍由题目
     自带参考实现（``attack.py`` / ``defense.py``）提供，从而让旧的 ``test.py`` 在
     「参考对手 + 学生角色」组合下运行。
2. 基础题（student）：
   * 动态 import 学生单文件 ``student.py``，**不触发其 ``__main__``**；
   * 把 ``backend/code`` 加入 ``sys.path`` 以便 ``import dataset``；
   * AST 拒绝 import 参考模型模块 / ``test``。
3. 日志：所有运行 log 走 **stderr**；stdout 只允许最终 JSON（见 ``redirect_stdout_to_stderr``）。

约定：本模块不 import torch，算法 / API 题在运行时不加载 torch。
"""

from __future__ import annotations

import ast
import logging
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import util as importlib_util
from pathlib import Path
from typing import Any, Iterable

# 与旧 assemble.py 完全一致的占位符（一字不改，保证与现有 backend 兼容）。
MARKER = "# [IMPORTANT] Replace this line with real attack/defense code."

LOG = logging.getLogger("judge_runtime")


# --------------------------------------------------------------------------- #
# 异常：让 main.py 能明确区分「学生提交问题」与「平台配置 / 资产问题」
# --------------------------------------------------------------------------- #
class SubmissionError(Exception):
    """学生提交自身的问题（错码 / 未完成 TODO / 权重损坏）→ invalid_submission / score=0。"""


class ConfigurationError(Exception):
    """平台侧配置或资产缺失（缺 backend / evaluator / 必填权重文件）→ configuration_error / score=null。"""


# --------------------------------------------------------------------------- #
# 日志：stdout 仅最终 JSON，其余一律 stderr
# --------------------------------------------------------------------------- #
@contextmanager
def redirect_stdout_to_stderr():
    """把 stdout 重定向到 stderr，保证被测代码（旧 test.py 等）的 print 不污染最终 JSON。"""
    original = sys.stdout
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        sys.stdout = original


def configure_logging(level: int = logging.INFO) -> None:
    """统一把日志输出到 stderr（幂等）。"""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        root.addHandler(handler)
    root.setLevel(level)


@contextmanager
def push_sys_path(path: Path):
    """临时把目录放到 sys.path 首位并切换 CWD（题目数据使用相对路径）。"""
    import os

    path = Path(path).resolve()
    old_cwd = Path.cwd()
    sys.path.insert(0, str(path))
    try:
        os.chdir(path)
        yield path
    finally:
        os.chdir(old_cwd)
        try:
            sys.path.remove(str(path))
        except ValueError:
            pass


# --------------------------------------------------------------------------- #
# 文件读取 / AST 工具
# --------------------------------------------------------------------------- #
def read_text(path: Path) -> str:
    """按 utf-8-sig 读取（兼容带 BOM 的学生提交），与旧 assemble.py 一致。"""
    return Path(path).read_text(encoding="utf-8-sig")


def _parse(source: str, filename: str):
    try:
        return ast.parse(source, filename=filename)
    except SyntaxError as exc:  # 语法错误一律视为学生提交问题
        raise SubmissionError(f"语法错误: {exc}") from exc


def _node_start_line(node: ast.AST) -> int:
    lines = [getattr(node, "lineno", 1)]
    for deco in getattr(node, "decorator_list", []) or []:
        lines.append(getattr(deco, "lineno", node.lineno))
    return min(lines)


def split_top_level(source: str, filename: str):
    """把模块拆成 (整个 tree, __future__ 导入源码列表, 其余顶层语句源码列表)。

    逐条保留顶层语句源码（含 import / helper / 函数 / 类），使合成时不漏任何 import。
    """
    tree = _parse(source, filename)
    lines = source.splitlines()
    futures: list[str] = []
    body: list[str] = []
    for node in tree.body:
        start = _node_start_line(node)
        text = "\n".join(lines[start - 1:node.end_lineno])
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            futures.append(text)
        else:
            body.append(text)
    return tree, futures, body


def imported_module_names(source: str, filename: str = "<submission>") -> set[str]:
    """收集模块中出现的顶层 import 名（含函数内导入），用于禁用导入检查。"""
    tree = _parse(source, filename)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def detect_todos(source: str, filename: str = "<submission>") -> list[str]:
    """AST 统计真实的 ``raise NotImplementedError('TODO ...')`` 节点（忽略注释 / docstring 示例）。"""
    tree = _parse(source, filename)
    todos: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise) or node.exc is None:
            continue
        exc = node.exc
        if (isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name)
                and exc.func.id == "NotImplementedError" and exc.args):
            arg = exc.args[0]
            if (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                    and "TODO" in arg.value):
                todos.append(arg.value)
    return todos


# --------------------------------------------------------------------------- #
# 对抗题：合成与角色注入
# --------------------------------------------------------------------------- #
def merge_sources(blank_source: str, backend_source: str, role: str) -> str:
    """把 blank 顶层代码插入 backend 的唯一占位符，返回合成源码（与旧 assemble.py 一致）。"""
    if backend_source.count(MARKER) != 1:
        raise ConfigurationError(
            f"{role}-backend.py 必须含且仅含一个入口占位符（找到 "
            f"{backend_source.count(MARKER)} 个）")
    _, futures, body = split_top_level(blank_source, f"{role}-blank.py")
    result = backend_source.replace(MARKER, "\n\n".join(body))

    existing_futures = [n for n in ast.parse(backend_source).body
                        if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    features: set[str] = set()
    for future in existing_futures:
        features.update(alias.name for alias in future.names)
    for future_source in futures:
        features.update(alias.name for alias in ast.parse(future_source).body[0].names)
    if features:
        declaration = "from __future__ import " + ", ".join(sorted(features))
        if existing_futures:
            first = existing_futures[0]
            old = "\n".join(
                backend_source.splitlines()[first.lineno - 1:first.end_lineno])
            result = result.replace(old, declaration, 1)
        else:
            result = declaration + "\n\n" + result
    return result


def exec_module(source: str, module_name: str, filename: str,
                register: bool = True) -> types.ModuleType:
    """把源码编译并执行进一个独立模块对象；register=True 时写入 sys.modules。"""
    try:
        code = compile(source, filename, "exec")
    except SyntaxError as exc:
        raise SubmissionError(f"合成后语法错误: {exc}") from exc
    module = types.ModuleType(module_name)
    module.__file__ = filename
    module.__loader__ = None
    if register:
        sys.modules[module_name] = module
    try:
        exec(code, module.__dict__)  # noqa: S102 - 执行学生代码是本运行时的职责
    except Exception as exc:  # noqa: BLE001 - 学生代码运行期错误 → invalid_submission
        if register:
            sys.modules.pop(module_name, None)
        raise SubmissionError(f"合成模块执行失败（{module_name}）: "
                              f"{type(exc).__name__}: {exc}") from exc
    return module


def synthesize_role_module(role: str, blank_source: str, backend_source: str,
                           require_symbols: Iterable[str] = ()) -> types.ModuleType:
    """合成 <role>-blank + <role>-backend 并注入 sys.modules[role]。

    拒绝真实 TODO；校验必需入口符号；返回已注入的模块对象。
    """
    todos = detect_todos(blank_source, f"{role}-blank.py")
    if todos:
        raise SubmissionError(
            f"提交仍有 {len(todos)} 处未完成的 TODO，拒绝评测：{todos[0]!r}")
    try:
        merged = merge_sources(blank_source, backend_source, role)
    except SyntaxError as exc:
        raise ConfigurationError(f"{role}-backend.py 语法错误: {exc}") from exc
    # 合成结果里也不得残留真实 TODO（防止 backend 施工遗留）。
    merged_todos = detect_todos(merged, f"{role}-student.py")
    if merged_todos:
        raise ConfigurationError(
            f"合成结果仍含未完成 TODO（框架施工遗留）: {merged_todos[0]!r}")
    module = exec_module(merged, role, f"{role}-student.py", register=True)
    missing = [s for s in require_symbols if not hasattr(module, s)]
    if missing:
        raise SubmissionError(f"{role} 模块缺少必需入口符号: {missing}")
    LOG.info("已合成并注入 sys.modules[%r]", role)
    return module


# --------------------------------------------------------------------------- #
# 基础题：动态导入学生单文件（不触发 __main__）
# --------------------------------------------------------------------------- #
def load_student_single(student_path: Path, forbidden_modules: Iterable[str] = (),
                        module_name: str = "student_submission") -> types.ModuleType:
    """导入学生单文件 student.py，不运行其 ``if __name__ == '__main__'`` 主体。"""
    student_path = Path(student_path)
    if not student_path.exists():
        raise SubmissionError(f"未找到学生提交文件: {student_path}")
    source = read_text(student_path)
    if detect_todos(source, str(student_path)):
        # 基础题允许存在 TODO？—— 不允许：提交应已完成。明确拒绝，避免误评测。
        todos = detect_todos(source, str(student_path))
        raise SubmissionError(f"提交仍有 {len(todos)} 处未完成的 TODO：{todos[0]!r}")

    forbidden = {m.split(".")[0] for m in forbidden_modules if m}
    used = imported_module_names(source, str(student_path))
    banned = sorted(forbidden & used)
    if banned:
        raise SubmissionError(f"禁止导入参考实现 / 测试模块: {banned}")

    module = types.ModuleType(module_name)
    module.__file__ = str(student_path)
    sys.modules[module_name] = module
    try:
        code = compile(source, str(student_path), "exec")
    except SyntaxError as exc:
        sys.modules.pop(module_name, None)
        raise SubmissionError(f"语法错误: {exc}") from exc
    try:
        exec(code, module.__dict__)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        sys.modules.pop(module_name, None)
        raise SubmissionError(f"学生模块执行失败: {type(exc).__name__}: {exc}") from exc
    LOG.info("已动态导入学生单文件: %s", student_path)
    return module


# --------------------------------------------------------------------------- #
# 评测上下文：交给 evaluator.evaluate(context)
# --------------------------------------------------------------------------- #
@dataclass
class EvalContext:
    """传给 ``evaluator.evaluate`` 的只读上下文。

    role           : "attack" | "defense" | "student"
    id             : 题目唯一 ID（B01..B17 / A01..A31 / D01..D31）
    student_module : 合成 / 导入后的学生模块对象
    backend_dir    : 题目 backend/ 目录（判分脚本可读取参考对手）
    code_dir       : 题目 backend/code 目录（现有源码与 data）
    weights        : checkpoints.Checkpoint 或 None
    problem        : 该题 problem.json 的 dict
    device         : "cpu"（默认）
    work_dir       : 运行工作目录（= code_dir）
    output_dir     : 结果输出目录（对应 compose 的 /output）
    logger         : logging.Logger（已指向 stderr）
    """

    role: str
    id: str
    student_module: types.ModuleType
    backend_dir: Path
    code_dir: Path
    weights: Any
    problem: dict
    device: str
    work_dir: Path
    output_dir: Path
    logger: logging.Logger
    extra: dict = field(default_factory=dict)
