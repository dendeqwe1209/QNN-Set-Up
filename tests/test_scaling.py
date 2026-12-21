"""Kiểm tra độc lập miền chiếu, tiền ảnh và kết quả đo."""
import csv
import io
import unittest
from fractions import Fraction as F
from itertools import product
from random import Random
from statistics import median

from qnnverify import polyhedra
from qnnverify.benchmark import benchmark, csv_text
from qnnverify.compare import compare
from qnnverify.model import Layer, box, dot, forward, scaled_toy, toy


class ScalingTests(unittest.TestCase):
    def test_baseline_and_dimensions(self):
        self.assertEqual(scaled_toy(2), toy())
        for n in (1, 11):
            with self.assertRaises(ValueError):
                scaled_toy(n)
        with self.assertRaises(ValueError):
            box([0, 1, 2])
        with self.assertRaises(ValueError):
            forward(scaled_toy(10), [1, 1])
        with self.assertRaises(ValueError):
            compare(scaled_toy(10), box([-1, 1] * 9))

    def test_closed_form_margin(self):
        # m = 1 + max(0,z1,z2,z1+z2). Min đạt ở x=0. Max mỗi
        # dạng tuyến tính trên box [-1,1]^d bằng chuẩn L1 của hàng.
        for d in range(2, 11):
            with self.subTest(inputs=d):
                net = scaled_toy(d)
                a, b = net[0].W
                self.assertTrue(all(a))
                self.assertEqual(sum(map(abs, a)), 2)
                self.assertEqual(sum(map(abs, b)), 2)
                upper = 1 + max(2, sum(abs(i+j) for i, j in zip(a, b)))
                domain = box([-1, 1]*d)
                results = compare(net, domain)
                exact = polyhedra.verify(net, domain, project=True)
                self.assertEqual(exact["margin"], (1, upper))
                self.assertEqual(exact["outputs"], ((1, 5), (0, 2)))
                for name, result in results.items():
                    self.assertLessEqual(result["margin"][0], 1, name)
                    self.assertGreaterEqual(result["margin"][1], upper, name)
                    if name in ("DeepPoly", "CROWN"):
                        self.assertEqual(len(result["symbolic"][1][0]), d)
                        self.assertEqual(result["margin"], (1, 3 + (upper-1)/2))
                    if name == "Interval outputs":
                        self.assertEqual(result["status"], "UNKNOWN")
                    else:
                        self.assertEqual(result["status"], "VERIFIED")

    def test_projection_matches_original_polygons(self):
        # Đối chiếu độc lập với cách cắt trực tiếp trên box 2D cũ.
        rng = Random(29)
        for _ in range(24):
            net = tuple(Layer(tuple(tuple(F(rng.randint(-2, 2)) for _ in range(2))
                                    for _ in range(2)),
                              tuple(F(rng.randint(-2, 2)) for _ in range(2)), relu)
                        for relu in (True, True, False))
            domain = box([-2, 1, -1, 3])
            c = (F(-2), F(3))
            orig = polyhedra.verify(net, domain, c)
            proj = polyhedra.verify(net, domain, c, project=True)
            self.assertEqual(proj["margin"], orig["margin"])
            self.assertEqual(proj["outputs"], orig["outputs"])
            self.assertEqual(dot(c, forward(net, proj["argmin"])[0]), orig["margin"][0])

    def test_interior_witness_and_degenerate_domain(self):
        # m = |x1+x2+x3-1/2|. Không đỉnh box nào đạt giá trị 0.
        a = (F(1),)*3
        first = Layer((a, tuple(-t for t in a)), (F(-1, 2), F(1, 2)), True)
        net = (first, *toy(0)[1:])
        for domain in (box([-1, 1]*3), box([0, 0, 0, 0, -1, 1]),
                       box([0, 0, 0, 0, "0.5", "0.5"])):
            result = polyhedra.verify(net, domain)
            self.assertEqual(result["status"], "VIOLATED")
            x = result["witness"]
            self.assertEqual(len(x), 3)
            self.assertTrue(all(l <= t <= u for t, (l, u) in zip(x, domain)))
            self.assertEqual(sum(x), F(1, 2))
            self.assertEqual(result["margin"][0], 0)

    def test_last_input_used(self):
        net = scaled_toy(10)
        for x in product((-1, 1), repeat=2):
            p = [0]*8 + list(x)
            f, _ = forward(net, p)
            for result in compare(net, box([v for t in p for v in (t, t)])).values():
                self.assertEqual(result["margin"], (f[0]-f[1],)*2)

    def test_csv_and_measurement_counts(self):
        rows = benchmark(9, 10, repeats=4, warmup=1)
        data = list(csv.DictReader(io.StringIO(csv_text(rows))))
        self.assertEqual(len(data), 10)
        for row in rows:
            self.assertEqual(len(row["samples_ns"]), 4)
            self.assertEqual(row["median_ms"], median(row["samples_ns"])/1e6)
            self.assertLessEqual(row["p25_ms"], row["median_ms"])
            self.assertLessEqual(row["median_ms"], row["p75_ms"])
        for args in [(1, 3), (2, 11), (4, 3), (2, 3, 1), (2, 3, 2, -1)]:
            with self.assertRaises(ValueError):
                benchmark(*args)
