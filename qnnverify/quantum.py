"""Phase 2 pilot: RY(x+theta), tùy chọn CNOT, đo xác suất qubit mục tiêu.

Statevector float dùng để minh họa. Certificate dùng Taylor hữu tỉ,
không dựa vào sampling, và chỉ áp dụng cho cấu trúc mạch này.
"""
from fractions import Fraction as F
from math import sin,cos,factorial
from .model import rational,status

def statevector(x,theta=0,qubits=2):
    """Thứ tự basis |0>,|1> hoặc |00>,|01>,|10>,|11>.
    RY trên qubit đầu, CNOT control đầu -> target thứ hai.
    """
    t = float(rational(x)+rational(theta))
    a,b = cos(t/2),sin(t/2)
    if qubits == 1:
        return (a,b)
    if qubits == 2:
        # CNOT biến |10> thành |11>.
        return (a,0.0,0.0,b)
    raise ValueError("Chỉ hỗ trợ 1 hoặc 2 qubit.")

def probabilities(x,theta=0,qubits=2):
    psi = statevector(x,theta,qubits)
    # Đo qubit duy nhất hoặc target CNOT: p0,p1.
    return (psi[0]**2,psi[1]**2) if qubits==1 else (
        psi[0]**2+psi[2]**2,psi[1]**2+psi[3]**2)

def cos_point(t,order=10):
    """Taylor của cos đến bậc 2*order, phần dư Lagrange hữu tỉ.
    Đa thức Taylor bậc 2*order+1 có hệ số cuối bằng 0.
    """
    t = rational(t)
    p = sum(((-1)**k*t**(2*k)/factorial(2*k) for k in range(order+1)),F(0))
    error = abs(t)**(2*order+2)/factorial(2*order+2)
    return max(F(-1),p-error),min(F(1),p+error)

def verify(lo=-1,hi=1,theta=0,qubits=2,segments=16):
    """Chứng nhận p0-p1=cos(x+theta)>0 trên toàn miền góc.
    |cos(a)-cos(b)|<=|a-b| theo định lý giá trị trung bình.
    Chia miền, dùng Taylor tại tâm và cộng/trừ bán kính mỗi đoạn.
    """
    lo,hi,theta = map(rational,(lo,hi,theta))
    if lo>hi or qubits not in (1,2) or not isinstance(segments,int) or not 1<=segments<=1024:
        raise ValueError("Miền, qubit hoặc số đoạn không hợp lệ.")
    if max(abs(lo+theta),abs(hi+theta))>20:
        raise ValueError("MVP giới hạn |x+theta| <= 20 rad.")
    step = (hi-lo)/segments
    bounds = []
    witness = None
    for i in range(segments):
        left,right = lo+i*step,lo+(i+1)*step
        center = (left+right)/2
        l,u = cos_point(center+theta)
        radius = (right-left)/2
        bounds.append((max(F(-1),l-radius),min(F(1),u+radius)))
        if u <= 0:
            witness = center
    # Kiểm tra cả hai đầu mút; chỉ báo VIOLATED khi có chứng cứ cụ thể.
    for point in (lo,hi):
        if cos_point(point+theta)[1]<=0:
            witness = point
    lower,upper = min(l for l,u in bounds),max(u for l,u in bounds)
    # Cận toàn cục bổ sung: cos(t)>=1-t^2/2.
    radius = max(abs(lo+theta),abs(hi+theta))
    lower = max(lower,F(1)-radius**2/2)
    outputs = (((1+lower)/2,(1+upper)/2),((1-upper)/2,(1-lower)/2))
    return dict(outputs=outputs,margin=(lower,upper),status=status(lower,witness),
                witness=witness,segments=segments)
