"""Mô hình mạng và phép forward chính xác bằng số hữu tỉ."""
from dataclasses import dataclass
from fractions import Fraction as F

def rational(x):
    """Đọc số thập phân dưới dạng hữu tỉ, không làm tròn kiểu float."""
    return F(str(x))

def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), F(0))

def box(values):
    """Miền input 2D: (x1_min, x1_max, x2_min, x2_max)."""
    if len(values) != 4:
        raise ValueError("Cần đúng 4 cận.")
    l1, h1, l2, h2 = map(rational, values)
    if l1 > h1 or l2 > h2:
        raise ValueError("Lower bound phải <= upper bound.")
    return ((l1, h1), (l2, h2))

@dataclass(frozen=True)
class Layer:
    W: tuple
    b: tuple
    relu: bool

def toy(bias=1):
    """Mạng 2-2-2-2 đã giải tay từ video; bias mặc định bằng 1."""
    W = ((F(1), F(1)), (F(1), F(-1)))
    return (
        Layer(W, (F(0), F(0)), True),
        Layer(W, (F(0), F(0)), True),
        Layer(((F(1), F(1)), (F(0), F(1))),
              (rational(bias), F(0)), False),
    )

def validate(layers, domain):
    """MVP hỗ trợ input 2D, output 2D và các lớp affine/ReLU."""
    if len(domain) != 2 or any(l > h for l, h in domain):
        raise ValueError("Miền input không hợp lệ.")
    n = 2
    if not layers:
        raise ValueError("Mạng rỗng.")
    for layer in layers:
        if not layer.W or len(layer.W) != len(layer.b) or any(len(w) != n for w in layer.W):
            raise ValueError("Kích thước W, b không khớp.")
        n = len(layer.b)
    if n != 2:
        raise ValueError("MVP yêu cầu hai output.")

def forward(layers, x):
    """Tính từng layer, trả về output và trace trước/sau ReLU."""
    v = tuple(map(rational, x))
    if len(v) != 2:
        raise ValueError("Input phải có hai chiều.")
    trace = []
    for layer in layers:
        z = tuple(dot(w, v)+b for w, b in zip(layer.W, layer.b))
        v = tuple(max(F(0), t) for t in z) if layer.relu else z
        trace.append((z, v))
    return v, trace

def linear_bounds(c, b, bounds):
    """Min/max của c^T x+b trên một box; đổi cận khi hệ số âm."""
    lo = hi = b
    for a, (l, u) in zip(c, bounds):
        lo += min(a*l, a*u)
        hi += max(a*l, a*u)
    return lo, hi

def status(lower, witness=None):
    """Tính chất nghiêm ngặt margin > 0; không suy sai từ bound âm."""
    if lower > 0:
        return "VERIFIED"
    return "VIOLATED" if witness is not None else "UNKNOWN"
