"""CROWN tuyến tính: lan truyền hệ số từ property/output về input."""
from fractions import Fraction as F
from .model import dot, linear_bounds, status, validate
from .interval import propagate
from .relaxation import relu_lines

def backward(layers,domain,prebounds,c,upper, *, metrics=None):
    """Giữ một vector hệ số và một bias; không giải LP."""
    a,b = tuple(c),F(0)
    if metrics is not None:
        metrics.add("backward_calls")
    for layer,pre in reversed(list(zip(layers,prebounds))):
        if metrics is not None:
            metrics.add("backward_layers")
            metrics.add("backward_weight_terms", len(layer.W) * len(layer.W[0]))
            metrics.observe(a, b, pre)
        if layer.relu:
            if metrics is not None:
                metrics.add("backward_relu_terms", len(a))
            slopes = []
            for coefficient,(l,u) in zip(a,pre):
                low,high = relu_lines(l,u)
                k,t = high if (coefficient >= 0) == upper else low
                slopes.append(coefficient*k)
                b += coefficient*t
                if metrics is not None:
                    metrics.observe(k, t, slopes[-1], b)
            a = tuple(slopes)
        # a^T(Wx+d)+b = (a^TW)x + a^Td+b.
        b += dot(a,layer.b)
        a = tuple(dot(a,col) for col in zip(*layer.W))
        if metrics is not None:
            metrics.observe(a, b)
    lo,hi = linear_bounds(a,b,domain, metrics=metrics)
    return (hi if upper else lo),(a,b)

def verify(layers,domain,c=(F(1),F(-1)), *, metrics=None):
    validate(layers,domain)
    trace = propagate(layers,domain, metrics=metrics)
    pre = [t[0] for t in trace]
    lo,L = backward(layers,domain,pre,c,False, metrics=metrics)
    hi,U = backward(layers,domain,pre,c,True, metrics=metrics)
    outputs = []
    for objective,ib in zip(((F(1),F(0)),(F(0),F(1))),trace[-1][1]):
        l,_ = backward(layers,domain,pre,objective,False, metrics=metrics)
        h,_ = backward(layers,domain,pre,objective,True, metrics=metrics)
        outputs.append((max(l,ib[0]),min(h,ib[1])))
    # Có thể giao với cận số output để không kém hơn cận đó.
    il,iu = linear_bounds(c,F(0),outputs, metrics=metrics)
    margin = max(lo,il),min(hi,iu)
    return dict(outputs=tuple(outputs),margin=margin,status=status(margin[0]),
                symbolic=(L,U),trace=trace)
