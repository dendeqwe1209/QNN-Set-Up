"""Regression và soundness checks cho MVP, chạy bằng unittest."""
import unittest
from fractions import Fraction as F
from random import Random
from qnnverify.model import toy,box,forward,Layer,dot
from qnnverify.compare import compare
from qnnverify import quantum

class ClassicalTests(unittest.TestCase):
    def setUp(self):
        self.domain=box([-1,1,-1,1])

    def test_hand_calculations(self):
        r=compare(toy(),self.domain)
        expected={"Polyhedra exact":(1,3),"Interval outputs":(-1,7),
                  "Interval margin":(1,5),"DeepPoly":(1,4),"CROWN":(1,4)}
        for name,b in expected.items():
            with self.subTest(name=name):
                self.assertEqual(r[name]["margin"],b)
                self.assertEqual(r[name]["status"],"VERIFIED" if b[0]>0 else "UNKNOWN")
        self.assertEqual(r["Polyhedra exact"]["outputs"],((1,5),(0,2)))
        self.assertEqual(r["DeepPoly"]["outputs"],((1,F(11,2)),(0,2)))

    def test_forward(self):
        self.assertEqual(forward(toy(),(1,0))[0],(3,0))
        self.assertEqual(forward(toy(),(1,1))[0],(5,2))
        self.assertEqual(forward(toy(),(0,0))[0],(1,0))

    def test_counterexample_and_strict_boundary(self):
        for b in (-1,0):
            r=compare(toy(b),self.domain)["Polyhedra exact"]
            self.assertEqual(r["status"],"VIOLATED")
            f,_=forward(toy(b),r["witness"])
            self.assertLessEqual(f[0]-f[1],0)

    def test_degenerate_domain(self):
        # Miền [1, 1] × [0, 0] chỉ chứa điểm (1, 0). Tại đó, đầu ra là (3, 0),
        # nên cả cận dưới và cận trên của hiệu hai đầu ra đều bằng 3.
        r=compare(toy(),box([1,1,0,0]))
        for result in r.values():
            self.assertEqual(result["margin"],(3,3))

    def test_invalid_domain(self):
        with self.assertRaises(ValueError):
            box([1,-1,0,1])

    def test_random_small_network_bounds(self):
        # Exact polyhedra là reference; random regression không thay thế proof.
        rng=Random(42)
        for _ in range(24):
            layers=tuple(Layer(tuple(tuple(F(rng.randint(-3,3)) for _ in range(2)) for _ in range(2)),
                               tuple(F(rng.randint(-2,2)) for _ in range(2)),relu)
                         for relu in (True,True,False))
            for c in ((F(1),F(-1)),(F(-2),F(3))):
                results=compare(layers,self.domain,c)
                exact=results["Polyhedra exact"]["margin"]
                for r in results.values():
                    self.assertLessEqual(r["margin"][0],exact[0])
                    self.assertGreaterEqual(r["margin"][1],exact[1])
                # Mọi grid point phải nằm trong exact bound.
                for x in (-1,0,1):
                    for y in (-1,0,1):
                        out,_=forward(layers,(x,y))
                        m=dot(c,out)
                        self.assertLessEqual(exact[0],m)
                        self.assertLessEqual(m,exact[1])

class QuantumTests(unittest.TestCase):
    def test_normalization_and_equivalence(self):
        for x in (-2,-1,0,1,2):
            for n in (1,2):
                psi=quantum.statevector(x,qubits=n)
                self.assertAlmostEqual(sum(abs(a)**2 for a in psi),1)
                self.assertAlmostEqual(sum(quantum.probabilities(x,qubits=n)),1)
            self.assertEqual(quantum.probabilities(x,qubits=1),quantum.probabilities(x,qubits=2))

    def test_certified_domain(self):
        for n in (1,2):
            r=quantum.verify(-1,1,qubits=n)
            self.assertEqual(r["status"],"VERIFIED")
            self.assertGreaterEqual(r["margin"][0],F(1,2))
            self.assertEqual(r["margin"][1],1)

    def test_violation(self):
        r=quantum.verify(2,3)
        self.assertEqual(r["status"],"VIOLATED")
        self.assertTrue(F(2)<=r["witness"]<=F(3))
        self.assertLessEqual(quantum.cos_point(r["witness"])[1],0)

    def test_unknown(self):
        # Miền gần ±pi/2, một đoạn quá thô để kết luận.
        r=quantum.verify("-1.57","1.57",segments=1)
        self.assertEqual(r["status"],"UNKNOWN")

    def test_point_and_offset(self):
        r=quantum.verify(0,0,theta=0)
        self.assertEqual(r["margin"],(1,1))
        r=quantum.verify(-1,1,theta=2)
        self.assertEqual(r["status"],"VIOLATED")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            quantum.verify(1,-1)
        with self.assertRaises(ValueError):
            quantum.verify(qubits=3)

if __name__=="__main__":
    unittest.main()
