"""CROWN tuyến tính: lan truyền hệ số từ property/output về input."""
from fractions import Fraction as F
from .model import dot, linear_bounds, status, validate
from .interval import propagate
from .relaxation import relu_lines

def backward(layers,domain,prebounds,c,upper):
    """Giữ một vector hệ số và một bias; không giải LP."""
    a,b = tuple(c),F(0)
    for layer,pre in reversed(list(zip(layers,prebounds))):
        if layer.relu:
            slopes = []
            for coefficient,(l,u) in zip(a,pre):
                low,high = relu_lines(l,u)
                k,t = high if (coefficient >= 0) == upper else low
                slopes.append(coefficient*k)
                b += coefficient*t
            a = tuple(slopes)
        # a^T(Wx+d)+b = (a^TW)x + a^Td+b.
        b += dot(a,layer.b)
        a = tuple(dot(a,col) for col in zip(*layer.W))
    lo,hi = linear_bounds(a,b,domain)
    return (hi if upper else lo),(a,b)

def verify(layers,domain,c=(F(1),F(-1))):
    validate(layers,domain)
    trace = propagate(layers,domain)
    pre = [t[0] for t in trace]
    lo,L = backward(layers,domain,pre,c,False)
    hi,U = backward(layers,domain,pre,c,True)
    outputs = []
    for objective,ib in zip(((F(1),F(0)),(F(0),F(1))),trace[-1][1]):
        l,_ = backward(layers,domain,pre,objective,False)
        h,_ = backward(layers,domain,pre,objective,True)
        outputs.append((max(l,ib[0]),min(h,ib[1])))
    # Có thể giao với cận số output để không kém hơn cận đó.
    il,iu = linear_bounds(c,F(0),outputs)
    margin = max(lo,il),min(hi,iu)
    return dict(outputs=tuple(outputs),margin=margin,status=status(margin[0]),
                symbolic=(L,U),trace=trace)
