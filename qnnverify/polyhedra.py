"""Polyhedra exact 2D: tách miền theo trạng thái ReLU và tối ưu tại đỉnh."""
from fractions import Fraction as F
from .model import dot, status, validate

# Affine form (a1,a2,b) biểu diễn a1*x1+a2*x2+b.
def evaluate(form, p):
    return dot(form[:2], p) + form[2]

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

def regions(layers, domain, max_regions=4096):
    """Mỗi region gồm đa giác trong input-space và affine form của output."""
    validate(layers, domain)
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

def verify(layers, domain, c=(F(1),F(-1))):
    final, trace = regions(layers,domain)
    # Mỗi output/margin là affine trên từng đa giác lồi: extrema tại đỉnh.
    samples = [(p, tuple(evaluate(f,p) for f in forms))
               for poly,forms in final for p in poly]
    outputs = tuple((min(y[i] for _,y in samples),max(y[i] for _,y in samples))
                    for i in range(len(c)))
    values = [(dot(c,y),p) for p,y in samples]
    lo,pmin = min(values)
    hi,_ = max(values)
    witness = pmin if lo <= 0 else None
    polygons = [[tuple(evaluate(f,p) for f in forms) for p in poly]
                for poly,forms in final]
    return dict(outputs=outputs,margin=(lo,hi),status=status(lo,witness),
                witness=witness,argmin=pmin,polygons=polygons,trace=trace)
