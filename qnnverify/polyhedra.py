"""Polyhedra exact với miền đầu vào hoặc lớp affine đầu có hai chiều: tách miền theo trạng thái ReLU và tối ưu tại đỉnh."""
from fractions import Fraction as F
from .model import Layer, dot, status, validate

# Affine form (a1,a2,b) biểu diễn a1*x1+a2*x2+b.
def evaluate(form, p):
    return dot(form[:2], p[:2]) + form[2]

def combine(weights, forms, bias=F(0)):
    return tuple(sum((w*f[j] for w,f in zip(weights,forms)), F(0))
                 + (bias if j == 2 else 0) for j in range(3))

def clip(poly, form):
    """Giao đa giác với nửa mặt phẳng form(x)>=0; số hữu tỉ chính xác."""
    if not poly:
        return []
    out = []
    for p, q in zip(poly, poly[1:]+poly[:1]):
        a, b = evaluate(form,p), evaluate(form,q)
        if a >= 0:
            out.append(p)
        if (a < 0 < b) or (b < 0 < a):
            t = a/(a-b)
            out.append(tuple(x+t*(y-x) for x,y in zip(p,q)))
    # Loại đỉnh trùng; vẫn giữ điểm/đoạn nếu miền suy biến.
    return list(dict.fromkeys(out))

def _hull(points):
    """Bao lồi 2D bằng chuỗi đơn điệu, giữ một tiền ảnh x cho mỗi đỉnh."""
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

    if len(points) <= 2:
        return points
    return chain(points)[:-1] + chain(reversed(points))[:-1]


def _project(first, domain):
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
        poly = _hull((p[0]+a*t, p[1]+b*t, *p[2:], t)
                     for p in poly for t in bounds)
    return poly


def regions(layers, domain, max_regions=4096, *, project=False):
    """Giữ cách cắt trong x cho ví dụ 2D. Benchmark luôn cắt trong z."""
    validate(layers, domain)
    if project or len(domain) != 2:
        base = _project(layers[0], domain)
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
            z = tuple(combine(w,forms,b) for w,b in zip(layer.W,layer.b))
            if not layer.relu:
                nxt.append((poly,z))
                continue
            branches = [(poly,())]
            for form in z:
                split = []
                for p, done in branches:
                    values = [evaluate(form,x) for x in p]
                    if min(values) >= 0:
                        split.append((p,done+(form,)))
                    elif max(values) <= 0:
                        split.append((p,done+(zero,)))
                    else:
                        # Hai nhánh chính xác: active y=z và inactive y=0.
                        positive = clip(p,form)
                        negative = clip(p,tuple(-a for a in form))
                        if positive:
                            split.append((positive,done+(form,)))
                        if negative:
                            split.append((negative,done+(zero,)))
                branches = split
                if len(branches)+len(nxt)>max_regions:
                    raise ValueError("Quá giới hạn region; chỉ dùng exact cho mạng nhỏ.")
            nxt.extend(branches)
        if len(nxt)>max_regions:
            raise ValueError("Quá giới hạn region.")
        current = nxt
        trace.append(current)
    return current, trace

def verify(layers, domain, c=(F(1),F(-1)), *, project=False):
    final, trace = regions(layers, domain, project=project)
    # Mỗi output/margin là affine trên từng đa giác lồi: extrema tại đỉnh.
    samples = [(p, tuple(evaluate(f,p) for f in forms))
               for poly,forms in final for p in poly]
    outputs = tuple((min(y[i] for _,y in samples),max(y[i] for _,y in samples))
                    for i in range(len(c)))
    values = [(dot(c,y),p) for p,y in samples]
    lo,pmin = min(values)
    hi,_ = max(values)
    if project or len(domain) != 2:
        pmin = pmin[2:]
    witness = pmin if lo <= 0 else None
    polygons = [[tuple(evaluate(f,p) for f in forms) for p in poly]
                for poly,forms in final]
    return dict(outputs=outputs,margin=(lo,hi),status=status(lo,witness),
                witness=witness,argmin=pmin,polygons=polygons,trace=trace)
