#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit, integration, and static-security test suite for D30 Shilling Attack Defense."""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BACKEND_CODE = ROOT / "backend" / "code"
for _p in (str(ROOT), str(BACKEND_CODE), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audit_cli  # noqa: E402
import checkpoints  # noqa: E402
import dataset  # noqa: E402
import judge_runtime  # noqa: E402


def _load_standalone_blank():
    path = ROOT / "submission" / "blank.py"
    spec = importlib.util.spec_from_file_location("standalone_blank", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_synthesized_defense():
    blank = judge_runtime.read_text(ROOT / "submission" / "blank.py")
    backend = judge_runtime.read_text(BACKEND_CODE / "defense-backend.py")
    return judge_runtime.synthesize_role_module(
        "defense", blank, backend, require_symbols=("FeatureBasedProfileDetector",)
    )


class TestStaticSecurityAndContracts(unittest.TestCase):
    """Verify AST safety, zero forbidden imports, and absence of unsafe primitives."""

    TARGET_FILES = (
        ROOT / "submission" / "blank.py",
        ROOT / "scripts" / "benchmark_defense.py",
        ROOT / "scripts" / "audit_cli.py",
    )

    def test_no_todos_or_forbidden_imports_in_submission(self):
        src = judge_runtime.read_text(ROOT / "submission" / "blank.py")
        self.assertEqual(judge_runtime.detect_todos(src), [])
        used = judge_runtime.imported_module_names(src)
        forbidden = {"attack", "defense", "test", "assemble"}
        self.assertEqual(used & forbidden, set())

    def test_no_unsafe_calls_in_developed_code(self):
        unsafe_calls = {"eval", "exec", "system", "popen"}
        unsafe_modules = {"socket", "telnetlib", "ftplib", "pickle"}
        for path in self.TARGET_FILES:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], unsafe_modules, msg=str(path))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], unsafe_modules, msg=str(path))
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, unsafe_calls, msg=str(path))
                    elif isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, unsafe_calls, msg=str(path))


class TestStandaloneAndSynthesizedDetector(unittest.TestCase):
    """Test FeatureBasedProfileDetector standalone, via synthesis, and on edge cases."""

    @classmethod
    def setUpClass(cls):
        cls.ds = dataset.load_dataset(str(BACKEND_CODE / "data"), allow_download=False)
        cls.train = np.asarray(cls.ds["train"], dtype=np.float32)
        cls.budget = int(cls.ds["budget"])
        cls.tgt = int(cls.ds["target"]["item"])
        cls.standalone = _load_standalone_blank()
        cls.synth = _load_synthesized_defense()

    def test_standalone_features_match_synthesized_shapes_and_finite(self):
        sub = self.train[:40]
        x_std = self.standalone._extended_profile_features(sub, n_fill=50)
        x_syn = self.synth._extended_profile_features(sub, n_fill=50)
        self.assertEqual(x_std.shape, (40, 27))
        self.assertEqual(x_syn.shape, (40, 27))
        self.assertTrue(np.all(np.isfinite(x_std)))
        self.assertTrue(np.allclose(x_std, x_syn, atol=1e-10))

    def test_edge_cases_empty_and_single_row(self):
        det = self.synth.FeatureBasedProfileDetector(model="rf", seed=42).fit(self.train)

        empty_0 = np.zeros((0, self.train.shape[1]), dtype=np.float32)
        self.assertEqual(det.score(empty_0).shape, (0,))

        nan_1 = np.full((1, self.train.shape[1]), np.nan, dtype=np.float32)
        s1 = det.score(nan_1)
        self.assertEqual(s1.shape, (1,))
        self.assertTrue(0.0 <= float(s1[0]) <= 1.0)
        res1 = det.defend(nan_1, budget=5)
        self.assertEqual(res1["n_suspects"], 0)
        self.assertEqual(res1["threshold"], 0.0)

    def test_unfitted_guard_and_invalid_model_raise(self):
        with self.assertRaises(ValueError):
            self.synth.FeatureBasedProfileDetector(model="invalid_model")
        det = self.synth.FeatureBasedProfileDetector(model="rf", seed=42)
        with self.assertRaises(RuntimeError):
            det.score(self.train[:5])

    def test_defend_contract_and_determinism(self):
        det_a = self.synth.FeatureBasedProfileDetector(model="rf", seed=42).fit(self.train)
        det_b = self.synth.FeatureBasedProfileDetector(model="rf", seed=42).fit(self.train)

        scores_a = det_a.score(self.train)
        scores_b = det_b.score(self.train)
        self.assertTrue(np.allclose(scores_a, scores_b, atol=1e-12))
        self.assertEqual(det_a.importances.shape, (11,))
        self.assertAlmostEqual(float(det_a.importances.sum()), 1.0, places=9)

        res = det_a.defend(self.train, budget=self.budget)
        self.assertLessEqual(res["n_suspects"], self.budget)
        union = np.sort(np.concatenate([res["suspect_users"], res["kept_users"]]))
        self.assertTrue(np.array_equal(union, np.arange(self.train.shape[0])))
        self.assertTrue(np.all(np.diff(res["kept_users"]) > 0))
        self.assertTrue(np.array_equal(res["clean_ratings"], self.train[res["kept_users"]], equal_nan=True))

        res_zero = det_a.defend(self.train, budget=0)
        self.assertEqual(res_zero["n_suspects"], 0)
        self.assertEqual(res_zero["threshold"], 0.0)

    def test_logreg_ablation_and_external_scaler_restoration(self):
        det_lr = self.synth.FeatureBasedProfileDetector(model="logreg", seed=42).fit(self.train)
        self.assertEqual(det_lr.importances.shape, (11,))
        self.assertAlmostEqual(float(det_lr.importances.sum()), 1.0, places=9)

        # Simulate server restoring clf and scaler separately without Pipeline
        det_restored = self.synth.FeatureBasedProfileDetector(model="logreg", seed=42)
        det_restored.clf = det_lr.clf.named_steps["clf"]
        det_restored.scaler = det_lr.clf.named_steps["scaler"]
        det_restored._fitted = True

        s_pipe = det_lr.score(self.train[:50])
        s_ext = det_restored.score(self.train[:50])
        self.assertTrue(np.allclose(s_pipe, s_ext, atol=1e-12))


class TestPureInferenceCheckpointAndAuditCLI(unittest.TestCase):
    """Verify exported submission/model.pt and interactive forensic audit helpers."""

    @classmethod
    def setUpClass(cls):
        cls.ds = dataset.load_dataset(str(BACKEND_CODE / "data"), allow_download=False)
        cls.train = np.asarray(cls.ds["train"], dtype=np.float32)
        cls.budget = int(cls.ds["budget"])
        cls.tgt = int(cls.ds["target"]["item"])
        cls.mod, cls.det, cls.meta = audit_cli.load_runtime_and_detector(ROOT / "submission" / "model.pt")

    def test_checkpoint_metadata_and_cross_filler_auc(self):
        self.assertTrue(self.det._fitted)
        self.assertEqual(self.meta.get("problem"), "D30")
        for nf in (15, 50, 100):
            profs = audit_cli.generate_attack_profiles(
                self.mod, self.train, kind="average", n_fake=self.budget, n_fill=nf, target_item=self.tgt
            )
            inj = np.vstack([self.train, profs])
            scores = self.det.score(inj)
            y = np.concatenate([np.zeros(self.train.shape[0]), np.ones(self.budget)])
            auc = float(roc_auc_score(y, scores))
            self.assertGreaterEqual(auc, 0.999)

    def test_forensic_explanation_output(self):
        profs = audit_cli.generate_attack_profiles(
            self.mod, self.train, kind="average", n_fake=5, n_fill=50, target_item=self.tgt
        )
        inj = np.vstack([self.train, profs])
        scores = self.det.score(inj)
        exp = audit_cli.explain_user_profile(self.mod, inj, self.train.shape[0], scores, n_fill=50)
        self.assertGreater(exp["suspicion_score"], 0.70)
        self.assertEqual(exp["n_ratings"], 51)
        self.assertTrue(len(exp["highlights"]) >= 5)
        self.assertTrue(len(exp["reasons"]) >= 1)


if __name__ == "__main__":
    unittest.main()
