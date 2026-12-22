"""Điều phối các verifier trên cùng model, domain và property."""
from fractions import Fraction as F
from functools import partial
from . import interval, polyhedra, deeppoly, crown


def methods(*, project=False, max_regions=4096):
    """Interval có hai cách tính margin. Mỗi lần gọi đều tự tính lại cận."""
    return {
        "Polyhedra exact": partial(polyhedra.verify, project=project, max_regions=max_regions),
        "Interval outputs": partial(interval.verify, direct=False),
        "Interval margin": partial(interval.verify, direct=True),
        "DeepPoly": deeppoly.verify,
        "CROWN": crown.verify,
    }


def compare(layers, domain, c=(F(1), F(-1))):
    return {name: verify(layers, domain, c) for name, verify in methods().items()}
