"""Mô hình mạng và phép forward chính xác bằng số hữu tỉ."""
from dataclasses import dataclass
from fractions import Fraction as F

def rational(x):
    """Đọc số thập phân dưới dạng hữu tỉ, không làm tròn kiểu float."""
    return F(str(x))

def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), F(0))

def box(values):
    """Ghép các cặp (lower, upper) theo thứ tự x1, ..., xd."""
    if not values or len(values) % 2:
        raise ValueError("Mỗi input cần một cặp cận.")
    vals = tuple(map(rational, values))
    bounds = tuple(zip(vals[::2], vals[1::2]))
    if any(l > h for l, h in bounds):
        raise ValueError("Lower bound phải <= upper bound.")
    return bounds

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

def scaled_toy(inputs, bias=1):
    """Mạng d-2-2-2. Với d=2 ta khôi phục đúng ví dụ giải tay.

    Mỗi hàng có chuẩn L1 bằng 2, nên cả hai preactivation vẫn có
    khoảng [-2,2] trên box đơn vị. Mọi input đều có trọng số khác 0
    ở hàng đầu. Hàng hai tạo các hướng khác nhau cho từng cột.
    """
    if not 2 <= inputs <= 10:
        raise ValueError("Số input phải nằm trong [2, 10].")
    first, second, last = toy(bias)
    ramp = tuple(inputs - 1 - 2*i for i in range(inputs))
    norm = sum(map(abs, ramp))
    weights = ((F(2, inputs),) * inputs, tuple(F(2*t, norm) for t in ramp))
    return Layer(weights, first.b, True), second, last

def validate(layers, domain):
    """Hỗ trợ input d chiều, output 2D và các lớp affine/ReLU."""
    if not domain or any(l > h for l, h in domain):
        raise ValueError("Miền input không hợp lệ.")
    n = len(domain)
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
    validate(layers, tuple((t, t) for t in v))
    trace = []
    for layer in layers:
        z = tuple(dot(w, v)+b for w, b in zip(layer.W, layer.b))
        v = tuple(max(F(0), t) for t in z) if layer.relu else z
        trace.append((z, v))
    return v, trace

def linear_bounds(c, b, bounds, *, metrics=None):
    """Min/max của c^T x+b trên một box; đổi cận khi hệ số âm."""
    lo = hi = b
    if metrics is not None:
        metrics.add("bound_terms", len(c))
        metrics.add("bound_minmax", 2 * len(c))
        metrics.observe(c, b, bounds)
    for a, (l, u) in zip(c, bounds):
        lo += min(a*l, a*u)
        hi += max(a*l, a*u)
        if metrics is not None:
            metrics.observe(lo, hi)
    return lo, hi

def status(lower, witness=None):
    """Tính chất nghiêm ngặt margin > 0; không suy sai từ bound âm."""
    if lower > 0:
        return "VERIFIED"
    return "VIOLATED" if witness is not None else "UNKNOWN"


def deep_toy(width, depth, seed):
    """Mạng 2 -> width x (depth-1 hidden ReLU) -> 2.

    depth đếm cả affine output (L). Random có seed; mỗi hàng trọng số
    hidden có chuẩn L1=2, output có chuẩn L1=1. Bias hidden thuộc
    {-1/2, -1/4, 0, 1/4, 1/2}. Output bias cố định (1/4, 0).
    Seed output riêng: cùng width thì output không đổi khi tăng depth.
    """
    from random import Random
    if width < 2 or depth < 2:
        raise ValueError("Cần width >= 2, depth >= 2.")
    rng = Random(seed)
    output_rng = Random(f"output:{seed}")

    def row(size, norm, generator):
        raw = [generator.randint(-3, 3) for _ in range(size)]
        if not any(raw):
            raw[0] = 1
        total = sum(map(abs, raw))
        return tuple(F(norm * a, total) for a in raw)

    layers = []
    size = 2
    for _ in range(depth-1):
        W = tuple(row(size, 2, rng) for _ in range(width))
        b = tuple(F(rng.randint(-2, 2), 4) for _ in range(width))
        layers.append(Layer(W, b, True))
        size = width
    layers.append(Layer(tuple(row(size, 1, output_rng) for _ in range(2)),
                        (F(1, 4), F(0)), False))
    return tuple(layers)
