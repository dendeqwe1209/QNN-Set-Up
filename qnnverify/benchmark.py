"""Đo chi phí kiểm chứng classical. Không đo vẽ hình, I/O hay tạo mạng."""
import csv
import io
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

from .compare import methods
from .model import box, scaled_toy


def benchmark(start=2, stop=10, repeats=30, warmup=3, seed=42):
    """Mỗi lượt gọi đủ các phương pháp trên cùng input box, đảo thứ tự gọi.

    Thời gian là wall time một lần verify. Không dùng chung trace giữa
    các phương pháp. Luôn tính ảnh affine trong Polyhedra, kể cả d=2.
    """
    if not 2 <= start <= stop <= 10:
        raise ValueError("Cần 2 <= start <= stop <= 10.")
    if repeats < 2 or warmup < 0:
        raise ValueError("Cần ít nhất 2 lần đo và số lần khởi động >= 0.")
    rng = Random(seed)
    verifiers = methods(project=True)
    rows = []
    for d in range(start, stop + 1):
        layers = scaled_toy(d)
        domain = box([-1, 1] * d)
        elapsed = {name: [] for name in verifiers}
        results = {}
        order = list(verifiers)
        for run in range(-warmup, repeats):
            rng.shuffle(order)
            for name in order:
                verify = verifiers[name]
                before = perf_counter_ns()
                result = verify(layers, domain)
                ns = perf_counter_ns() - before
                # Lưu và giải phóng trace ở ngoài vùng đo.
                if run >= 0:
                    elapsed[name].append(ns)
                    results[name] = result
                del result

        exact_lo, exact_hi = results["Polyhedra exact"]["margin"]
        for name, times in elapsed.items():
            lower, upper = results[name]["margin"]
            if lower > exact_lo or upper < exact_hi:
                raise ArithmeticError(f"{name} cho cận sai tại d={d}.")
            q1, _, q3 = quantiles(times, n=4, method="inclusive")
            rows.append(dict(inputs=d, method=name, repeats=repeats,
                             warmup=warmup, seed=seed,
                             median_ms=median(times)/1e6,
                             p25_ms=q1/1e6, p75_ms=q3/1e6,
                             lower=float(lower), upper=float(upper),
                             status=results[name]["status"],
                             samples_ns=times))
    return rows


def csv_text(rows):
    """Một dòng cho mỗi (d, phương pháp), giữ cả số đo gốc theo ns."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()
