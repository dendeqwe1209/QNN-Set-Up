"""Đối chiếu bộ đếm với số học tay và kiểm tra fail-closed."""
import unittest
from fractions import Fraction as F
from statistics import median
import tracemalloc

from qnnverify.compare import methods
from qnnverify.metrics import Metrics
from qnnverify.model import box, deep_toy, forward, scaled_toy
from qnnverify.study import study, summarize, cases


class StudyTests(unittest.TestCase):
    def test_counts_on_original_toy(self):
        for d in (2, 10):
            layers = scaled_toy(d)
            domain = box([-1, 1]*d)
            edges = sum(len(l.W)*len(l.W[0]) for l in layers)
            for name, verify in methods(project=True).items():
                expected = verify(layers, domain)
                m = Metrics()
                got = verify(layers, domain, metrics=m)
                self.assertEqual(got, expected)
                values = m.snapshot()
                if name == "Polyhedra exact":
                    self.assertEqual(values["projection_steps"], d)
                    self.assertEqual(values["hull_calls"], d)
                    self.assertEqual(values["final_regions"], 5)
                    self.assertEqual(values["split_events"], 4)
                    self.assertEqual(values["final_vertices"],
                                     sum(len(p) for p in got["polygons"]))
                elif name == "CROWN":
                    self.assertEqual(values["backward_calls"], 6)
                    self.assertEqual(values["backward_layers"], 18)
                    self.assertEqual(values["backward_weight_terms"], edges*6)
                elif name == "DeepPoly":
                    self.assertEqual(values["backsub_calls"], 14)
                    self.assertGreater(values["backsub_coeff_terms"], 0)
                else:
                    self.assertEqual(values["bound_terms"], edges+2)
                    self.assertEqual(values["bound_minmax"], 2*(edges+2))
                    self.assertEqual(values["forward_unstable"], 3)
                self.assertGreater(values["max_denominator_bits"], 0)

    def test_seeded_network_families(self):
        a = deep_toy(4, 3, 11)
        b = deep_toy(4, 6, 11)
        self.assertEqual(a[:-1], b[:2])
        self.assertEqual(a[-1], b[-1])
        self.assertNotEqual(a, deep_toy(4, 3, 22))
        for layer in b:
            for row in layer.W:
                self.assertEqual(sum(map(abs, row)), 2 if layer.relu else 1)
        self.assertEqual(len(list(cases())), 42)

    def test_separate_passes_and_summary(self):
        rows = study("depth", sizes=[2], seeds=[11,22], repeats=2, warmup=0)
        self.assertEqual(len(rows), 10)
        for r in rows:
            self.assertEqual(r["execution"], "COMPLETE")
            self.assertGreater(r["peak_python_bytes"], 0)
            self.assertEqual(r["median_ms"], median(r["samples_ns"])/1e6)
            self.assertGreaterEqual(F(r["lower_gap"]), 0)
            self.assertGreaterEqual(F(r["upper_gap"]), 0)
            self.assertEqual(len(r["network_sha256"]), 64)
        self.assertFalse(tracemalloc.is_tracing())
        self.assertEqual(len(summarize(rows)), 5)

    def test_region_limit_does_not_create_fake_reference(self):
        rows = study("input", sizes=[2], repeats=2, warmup=0, max_regions=1)
        exact = rows[0]
        self.assertEqual(exact["execution"], "LIMIT")
        self.assertEqual(exact["status"], "UNKNOWN")
        self.assertIsNone(exact["lower"])
        self.assertIsNone(exact["final_regions"])
        self.assertGreater(exact["peak_regions"], 1)
        for r in rows:
            self.assertFalse(r["exact_available"])
            self.assertIsNone(r["lower_gap"])
        agg = next(r for r in summarize(rows) if r["method"] == "Polyhedra exact")
        self.assertIsNone(agg["median_ms"])
        self.assertGreater(agg["median_limit_ms"], 0)
        self.assertEqual(agg["limited"], 1)

    def test_wide_bounds_and_witness(self):
        domain = box([-1,1]*2)
        layers = deep_toy(8, 4, 33)
        exact = methods()["Polyhedra exact"](layers, domain)
        self.assertEqual(forward(layers, exact["argmin"])[0][0] -
                         forward(layers, exact["argmin"])[0][1], exact["margin"][0])
        for name, verify in methods().items():
            got = verify(layers, domain)
            self.assertLessEqual(got["margin"][0], exact["margin"][0], name)
            self.assertGreaterEqual(got["margin"][1], exact["margin"][1], name)
