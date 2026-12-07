"""Điều phối các verifier trên cùng model, domain và property."""
from fractions import Fraction as F
from . import interval,polyhedra,deeppoly,crown

def compare(layers,domain,c=(F(1),F(-1))):
    return {
        "Polyhedra exact":polyhedra.verify(layers,domain,c),
        "Interval outputs":interval.verify(layers,domain,c,direct=False),
        "Interval margin":interval.verify(layers,domain,c,direct=True),
        "DeepPoly":deeppoly.verify(layers,domain,c),
        "CROWN":crown.verify(layers,domain,c),
    }
