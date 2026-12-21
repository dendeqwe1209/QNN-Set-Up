"""DeepPoly: lưu symbolic affine bounds cục bộ cho từng neuron."""
from fractions import Fraction as F
from .model import linear_bounds, status, validate
from .relaxation import relu_lines

def backsub(coeff, bias, nodes, domain, upper):
    """Thay biến từ node cuối về input, chọn bound theo dấu hệ số."""
    coeff = dict(coeff)
    for i in range(len(nodes)-1, len(domain)-1, -1):
        a = coeff.pop(i,F(0))
        if not a:
            continue
        lower, high, _ = nodes[i]
        # Với a âm, nhân bất đẳng thức sẽ đảo chiều.
        w,b = high if (a > 0) == upper else lower
        bias += a*b
        for j,t in w.items():
            coeff[j] = coeff.get(j,F(0))+a*t
    c = tuple(coeff.get(i, F(0)) for i in range(len(domain)))
    lo,hi = linear_bounds(c,bias,domain)
    return (hi if upper else lo), (c,bias)

def verify(layers,domain,c=(F(1),F(-1))):
    validate(layers,domain)
    nodes = [(None,None,b) for b in domain]
    prev = list(range(len(domain)))
    trace = []
    for layer in layers:
        pre = []
        for w,b in zip(layer.W,layer.b):
            expr = (dict(zip(prev,w)),b)
            # Affine layer có symbolic lower = upper.
            lo,_ = backsub(expr[0],b,nodes,domain,False)
            hi,_ = backsub(expr[0],b,nodes,domain,True)
            # Giao thêm interval cục bộ (an toàn, cải thiện bound).
            il,iu = linear_bounds(w,b,[nodes[j][2] for j in prev])
            pre.append(len(nodes))
            nodes.append((expr,expr,(max(lo,il),min(hi,iu))))
        prev = pre
        if layer.relu:
            post = []
            for j in pre:
                l,u = nodes[j][2]
                low,high = relu_lines(l,u)
                post.append(len(nodes))
                nodes.append((({j:low[0]},low[1]),({j:high[0]},high[1]),
                              (max(F(0),l),max(F(0),u))))
            prev = post
        trace.append((tuple(nodes[j][2] for j in pre),
                      tuple(nodes[j][2] for j in prev)))
    expr = dict(zip(prev,c))
    lo,L = backsub(expr,F(0),nodes,domain,False)
    hi,U = backsub(expr,F(0),nodes,domain,True)
    outputs = tuple(nodes[j][2] for j in prev)
    il,iu = linear_bounds(c,F(0),outputs)
    margin = max(lo,il),min(hi,iu)
    return dict(outputs=outputs,margin=margin,status=status(margin[0]),
                symbolic=(L,U),trace=trace)
