"""Polyhedra exact với miền đầu vào hoặc lớp affine đầu có hai chiều: tách miền theo trạng thái ReLU và tối ưu tại đỉnh."""
from fractions import Fraction as F
from .model import Layer, dot, status, validate

class RegionLimitExceeded(ValueError):
    """Hết ngân sách số region; chưa có certificate exact."""

# Affine form (a1,a2,b) biểu diễn a1*x1+a2*x2+b.
def evaluate(form, p, *, metrics=None):
    value = dot(form[:2], p[:2]) + form[2]
    if metrics is not None:
        metrics.add("vertex_evaluations")
        metrics.observe(value)
    return value

def combine(weights, forms, bias=F(0), *, metrics=None):
    if metrics is not None:
        metrics.add("affine_form_terms", 3 * len(weights))
    result = tuple(sum((w*f[j] for w,f in zip(weights,forms)), F(0))
                 + (bias if j == 2 else 0) for j in range(3))
    if metrics is not None:
        metrics.observe(result)
    return result

def clip(poly, form, *, metrics=None):
    """Giao đa giác với nửa mặt phẳng form(x)>=0; số hữu tỉ chính xác."""
    if metrics is not None:
        metrics.add("clip_calls")
    if not poly:
        return []
    out = []
    for p, q in zip(poly, poly[1:]+poly[:1]):
        a, b = evaluate(form,p, metrics=metrics), evaluate(form,q, metrics=metrics)
        if a >= 0:
            out.append(p)
        if (a < 0 < b) or (b < 0 < a):
            t = a/(a-b)
            out.append(tuple(x+t*(y-x) for x,y in zip(p,q)))
            if metrics is not None:
                metrics.add("clip_intersections")
                metrics.observe(t, out[-1])
    # Loại đỉnh trùng; vẫn giữ điểm/đoạn nếu miền suy biến.
    return list(dict.fromkeys(out))

def _hull(points, *, metrics=None):
    """Bao lồi 2D bằng chuỗi đơn điệu, giữ một tiền ảnh x cho mỗi đỉnh."""
    if metrics is not None:
        points = list(points)
        metrics.add("hull_calls")
        metrics.add("hull_candidates", len(points))
        metrics.observe(points)
    points = sorted({p[:2]: p for p in points}.values())

    def chain(seq):
        result = []
        for p in seq:
            while len(result) >= 2:
                a, b = result[-2:]
                cross = ((b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]))
                if cross > 0:
                    break
                result.pop()
            result.append(p)
        return result

    hull = points if len(points) <= 2 else chain(points)[:-1] + chain(reversed(points))[:-1]
    if metrics is not None:
        metrics.maximum("hull_max_vertices", len(hull))
    return hull


def _project(first, domain, *, metrics=None):
    """Ảnh chính xác z=W x+b của box d chiều khi W có hai hàng.

    Cộng từng đoạn W[:,i]*[l_i,h_i]. Tổng một đa giác lồi và một đoạn
    là bao lồi của hai bản dịch theo hai đầu đoạn. Mỗi đỉnh lưu
    (z1,z2,x1,...,xi). clip() nội suy cùng t cho z và x nên vẫn có
    thể khôi phục một input thực, kể cả khi nhiều x cho cùng z.
    """
    if len(first.W) != 2:
        raise ValueError("Polyhedra với input > 2 cần lớp đầu có hai neuron.")
    poly = [tuple(first.b)]
    for (a, b), bounds in zip(zip(*first.W), domain):
        if metrics is not None:
            metrics.add("projection_steps")
        poly = _hull(((p[0]+a*t, p[1]+b*t, *p[2:], t)
                      for p in poly for t in bounds), metrics=metrics)
    return poly


def regions(layers, domain, max_regions=4096, *, project=False, metrics=None):
    """Giữ cách cắt trong x cho ví dụ 2D. Benchmark luôn cắt trong z."""
    validate(layers, domain)
    if max_regions < 1:
        raise ValueError("max_regions phải >= 1.")
    if metrics is not None:
        metrics.maximum("peak_regions", 1)
        for field in ("split_events", "clip_calls", "clip_intersections",
                      "hull_calls", "hull_candidates", "hull_max_vertices", "projection_steps"):
            metrics.add(field, 0)
    if project or len(domain) != 2:
        base = _project(layers[0], domain, metrics=metrics)
        # Phần affine đầu đã thực hiện, chỉ còn ReLU nếu có.
        identity = Layer(((F(1), F(0)), (F(0), F(1))), (F(0), F(0)), layers[0].relu)
        layers = (identity, *layers[1:])
    else:
        (l1,h1),(l2,h2) = domain
        base = list(dict.fromkeys([(l1,l2),(h1,l2),(h1,h2),(l1,h2)]))
    current = [(base, ((F(1),F(0),F(0)),(F(0),F(1),F(0))))]
    zero = (F(0),)*3
    trace = []
    for layer in layers:
        nxt = []
        for poly, forms in current:
            z = tuple(combine(w,forms,b, metrics=metrics) for w,b in zip(layer.W,layer.b))
            if not layer.relu:
                nxt.append((poly,z))
                continue
            branches = [(poly,())]
            for form in z:
                split = []
                for p, done in branches:
                    if metrics is not None:
                        metrics.add("region_relu_checks")
                    values = [evaluate(form,x, metrics=metrics) for x in p]
                    if min(values) >= 0:
                        split.append((p,done+(form,)))
                    elif max(values) <= 0:
                        split.append((p,done+(zero,)))
                    else:
                        # Hai nhánh chính xác: active y=z và inactive y=0.
                        if metrics is not None:
                            metrics.add("split_events")
                        positive = clip(p,form, metrics=metrics)
                        negative = clip(p,tuple(-a for a in form), metrics=metrics)
                        if positive:
                            split.append((positive,done+(form,)))
                        if negative:
                            split.append((negative,done+(zero,)))
                branches = split
                if metrics is not None:
                    metrics.maximum("peak_regions", len(branches)+len(nxt))
                if len(branches)+len(nxt)>max_regions:
                    raise RegionLimitExceeded("Quá giới hạn region; chỉ dùng exact cho mạng nhỏ.")
            nxt.extend(branches)
        if len(nxt)>max_regions:
            raise RegionLimitExceeded("Quá giới hạn region.")
        current = nxt
        if metrics is not None:
            metrics.maximum("peak_regions", len(current))
        trace.append(current)
    return current, trace

def verify(layers, domain, c=(F(1),F(-1)), *, project=False, max_regions=4096, metrics=None):
    final, trace = regions(layers, domain, max_regions, project=project, metrics=metrics)
    if metrics is not None:
        metrics.add("final_regions", len(final))
        metrics.add("final_vertices", sum(len(poly) for poly, _ in final))
    # Mỗi output/margin là affine trên từng đa giác lồi: extrema tại đỉnh.
    samples = [(p, tuple(evaluate(f,p, metrics=metrics) for f in forms))
               for poly,forms in final for p in poly]
    outputs = tuple((min(y[i] for _,y in samples),max(y[i] for _,y in samples))
                    for i in range(len(c)))
    values = [(dot(c,y),p) for p,y in samples]
    lo,pmin = min(values)
    hi,_ = max(values)
    if project or len(domain) != 2:
        pmin = pmin[2:]
    if metrics is not None:
        metrics.observe(outputs, lo, hi)
    witness = pmin if lo <= 0 else None
    polygons = [[tuple(evaluate(f,p, metrics=metrics) for f in forms) for p in poly]
                for poly,forms in final]
    return dict(outputs=outputs,margin=(lo,hi),status=status(lo,witness),
                witness=witness,argmin=pmin,polygons=polygons,trace=trace)
