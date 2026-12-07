"""Các đường bao tuyến tính ReLU dùng chung cho DeepPoly và CROWN."""
from fractions import Fraction as F

def relu_lines(l, u):
    """Trả (slope, intercept) của lower và upper relaxation."""
    if u <= 0:
        return (F(0),F(0)), (F(0),F(0))
    if l >= 0:
        return (F(1),F(0)), (F(1),F(0))
    # Đường trên nối (l,0) và (u,u).
    a = u/(u-l)
    # DeepPoly area heuristic: chọn y=0 hoặc y=z; tie chọn 0.
    lower = (F(0) if u <= -l else F(1),F(0))
    return lower,(a,-a*l)
