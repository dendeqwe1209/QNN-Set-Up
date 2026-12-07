"""Interval Bound Propagation (IBP): chỉ giữ lower/upper từng neuron."""
from fractions import Fraction as F
from .model import linear_bounds, dot, status, validate

def propagate(layers, domain):
    bounds = domain
    trace = []
    for layer in layers:
        pre = tuple(linear_bounds(w, b, bounds) for w, b in zip(layer.W, layer.b))
        # ReLU đơn điệu nên có thể áp trực tiếp lên hai đầu khoảng.
        bounds = tuple((max(F(0), l), max(F(0), u)) for l, u in pre) if layer.relu else pre
        trace.append((pre, bounds))
    return trace

def verify(layers, domain, c=(F(1), F(-1)), direct=True):
    validate(layers, domain)
    trace = propagate(layers, domain)
    outputs = trace[-1][1]
    if direct and not layers[-1].relu:
        # Gộp margin vào affine cuối, tránh mất phụ thuộc giữa hai output.
        last = layers[-1]
        prev = trace[-2][1] if len(trace) > 1 else domain
        w = tuple(dot(c, col) for col in zip(*last.W))
        margin = linear_bounds(w, dot(c, last.b), prev)
    else:
        margin = linear_bounds(c, F(0), outputs)
    return dict(outputs=outputs, margin=margin, status=status(margin[0]), trace=trace)
