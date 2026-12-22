"""Benchmark có kiểm soát: tách đo runtime, hoạt động và bộ nhớ.

Mỗi dòng CSV là một mạng và một cấu hình verifier, không gộp các seed.
Dừng exact khi vượt max_regions; không dùng nghiệm dở làm reference.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns
import tracemalloc

from .compare import methods
from .metrics import FIELDS, Metrics
from .model import box, deep_toy, scaled_toy, forward
from .polyhedra import RegionLimitExceeded

AXES = {
    "input": tuple(range(2, 11)),
    "width": (2, 4, 6, 8, 12, 16),
    "depth": (2, 3, 4, 5, 6),
}
SEEDS = (11, 22, 33)


@dataclass(frozen=True)
class Case:
    axis: str
    size: int
    inputs: int
    width: int
    depth: int
    network_seed: int | str
    layers: tuple


def cases(axis="all", sizes=None, seeds=SEEDS):
    if axis != "all" and axis not in AXES:
        raise ValueError("Axis phải là input, width, depth hoặc all.")
    if sizes is not None and (axis == "all" or not sizes):
        raise ValueError("--sizes cần một axis và ít nhất một giá trị.")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Cần các network seed khác nhau.")
    for a in (AXES if axis == "all" else (axis,)):
        values = AXES[a] if sizes is None else tuple(sizes)
        if len(set(values)) != len(values) or any(v < 2 for v in values):
            raise ValueError("Mỗi kích thước phải >=2 và không trùng.")
        for v in sorted(values):
            if a == "input":
                yield Case(a, v, v, 2, 3, "scaled_toy", scaled_toy(v))
            else:
                n, l = (v, 3) if a == "width" else (4, v)
                for seed in seeds:
                    yield Case(a, v, 2, n, l, seed, deep_toy(n, l, seed))


def _digest(layers):
    data = [[[list(map(str, w)) for w in l.W], list(map(str, l.b)), l.relu]
            for l in layers]
    return sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def _run(verify, layers, domain, **kwargs):
    try:
        return verify(layers, domain, **kwargs)
    except RegionLimitExceeded:
        return None


def _summary(r):
    if r is None:
        return None
    return (r["margin"], r["outputs"], r["status"], r.get("witness"), r.get("argmin"))


def _peak(verify, layers, domain):
    """Một lượt đo peak Python allocations, không đo thời gian tại đây."""
    if tracemalloc.is_tracing():
        raise RuntimeError("Hãy tắt tracemalloc bên ngoài trước khi chạy study.")
    tracemalloc.start()
    try:
        result = _run(verify, layers, domain)
        _, peak = tracemalloc.get_traced_memory()
        return _summary(result), peak
    finally:
        tracemalloc.stop()


def study(axis="all", sizes=None, seeds=SEEDS, repeats=20, warmup=3,
          order_seed=42, max_regions=4096, *, progress=None):
    if repeats < 2 or warmup < 0 or max_regions < 1:
        raise ValueError("Cần repeats >= 2, warmup >= 0, max_regions >= 1.")
    rng = Random(order_seed)
    rows = []
    for case in cases(axis, sizes, seeds):
        layers = case.layers
        domain = box([-1, 1] * case.inputs)
        verifiers = methods(project=case.axis == "input", max_regions=max_regions)
        names = list(verifiers)
        samples = {name: [] for name in names}
        summaries = {}
        # Phase 1: thời gian sạch, không tracemalloc, không Metrics.
        for run in range(-warmup, repeats):
            rng.shuffle(names)
            for name in names:
                before = perf_counter_ns()
                r = _run(verifiers[name], layers, domain)
                elapsed = perf_counter_ns() - before
                s = _summary(r)
                if name in summaries and summaries[name] != s:
                    raise ArithmeticError("Kết quả verifier thay đổi giữa các lượt.")
                summaries[name] = s
                if run >= 0:
                    samples[name].append(elapsed)
                del r
        exact = summaries["Polyhedra exact"]
        if exact is not None:
            argmin = exact[4]
            if not all(l <= x <= u for x, (l, u) in zip(argmin, domain)):
                raise ArithmeticError("Exact argmin nằm ngoài box.")
            out, _ = forward(layers, argmin)
            if out[0]-out[1] != exact[0][0]:
                raise ArithmeticError("Exact argmin không khớp forward.")

        for name, verifier in verifiers.items():
            s = summaries[name]
            # Phase 2: đếm hoạt động và bit growth trong một lượt độc lập.
            metrics = Metrics()
            metrics.observe(domain)
            for layer in layers:
                metrics.observe(layer.W, layer.b)
            measured = _run(verifier, layers, domain, metrics=metrics)
            if _summary(measured) != s:
                raise ArithmeticError("Lượt profiling làm thay đổi kết quả.")
            del measured
            # Phase 3: bộ nhớ peak, Metrics tắt và không đo runtime.
            mem_summary, peak = _peak(verifier, layers, domain)
            if mem_summary != s:
                raise ArithmeticError("Lượt đo bộ nhớ làm thay đổi kết quả.")
            lo, hi = s[0] if s is not None else (None, None)
            lower_gap = upper_gap = None
            if exact is not None and s is not None:
                for approx, ref in zip((s[0], *s[1]), (exact[0], *exact[1])):
                    if not approx[0] <= ref[0] <= ref[1] <= approx[1]:
                        raise ArithmeticError(f"{name} không bao được exact.")
                lower_gap = exact[0][0] - lo
                upper_gap = hi - exact[0][1]
            times = samples[name]
            p25, _, p75 = quantiles(times, n=4, method="inclusive")
            rows.append(dict(
                axis=case.axis, size=case.size, inputs=case.inputs, width=case.width,
                depth=case.depth, network_seed=case.network_seed,
                network_sha256=_digest(layers), method=name, order_seed=order_seed,
                repeats=repeats, warmup=warmup, max_regions=max_regions,
                execution="LIMIT" if s is None else "COMPLETE",
                status="UNKNOWN" if s is None else s[2],
                median_ms=median(times)/1e6, p25_ms=p25/1e6, p75_ms=p75/1e6,
                peak_python_bytes=peak,
                lower=None if lo is None else str(lo),
                upper=None if hi is None else str(hi),
                exact_available=exact is not None,
                lower_gap=None if lower_gap is None else str(lower_gap),
                upper_gap=None if upper_gap is None else str(upper_gap),
                samples_ns=times, **metrics.snapshot()))
        if progress:
            progress(case)
    return rows


def summarize(rows):
    """Gộp theo axis/size/method; loại LIMIT khỏi thống kê hoàn thành.

    Mỗi seed có trọng số như nhau. Dải P25/P75 là min/max các tứ phân vị
    từng seed, không phải khoảng tin cậy. Gap chỉ tính khi có exact.
    """
    from fractions import Fraction
    from itertools import groupby
    groups = groupby(sorted(rows, key=lambda r: (r["axis"], int(r["size"]), r["method"])),
                     key=lambda r: (r["axis"], int(r["size"]), r["method"]))
    result = []
    for (axis, size, name), group in groups:
        data = list(group)
        done = [r for r in data if r["execution"] == "COMPLETE"]
        limited = [r for r in data if r["execution"] == "LIMIT"]
        gaps = [float(Fraction(r["lower_gap"])) for r in done if r["lower_gap"] not in (None, "")]
        upper = [float(Fraction(r["upper_gap"])) for r in done if r["upper_gap"] not in (None, "")]
        result.append(dict(
            axis=axis, size=size, method=name, networks=len(data),
            completed=len(done), limited=len(limited),
            verified=sum(r["status"] == "VERIFIED" for r in data),
            violated=sum(r["status"] == "VIOLATED" for r in data),
            unknown=sum(r["status"] == "UNKNOWN" for r in data),
            median_ms=median(float(r["median_ms"]) for r in done) if done else None,
            min_p25_ms=min(float(r["p25_ms"]) for r in done) if done else None,
            max_p75_ms=max(float(r["p75_ms"]) for r in done) if done else None,
            median_limit_ms=median(float(r["median_ms"]) for r in limited) if limited else None,
            median_peak_kib=median(float(r["peak_python_bytes"])/1024 for r in done) if done else None,
            exact_references=len(gaps),
            median_lower_gap=median(gaps) if gaps else None,
            median_upper_gap=median(upper) if upper else None,
            **{f"median_{k}": median(values) if (values := [int(r[k]) for r in done
               if r[k] not in ("", None)]) else None for k in FIELDS}
        ))
    return result
