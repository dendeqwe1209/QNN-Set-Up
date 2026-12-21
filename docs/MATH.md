# Mathematical contract

## Classical

Input box in R^d; fixed rational weights and biases; affine layers and coordinatewise ReLU.
Property c^T f(x)>0, c=(1,-1) by default. Let m*=min c^T f(x).
A lower bound L <= m* certifies the property if L>0.

**Polyhedra (original 2D case):** represent every region by a convex polygon in original input coordinates, and each neuron by an affine form on that polygon. For z(x)=a^T x+b, split by z>=0 and z<=0; set y=z on the former and y=0 on the latter. The union covers the original input, with overlaps only on boundaries for unstable ReLU. Each affine output and margin attains extrema at a vertex of each compact region, including degenerate point/line regions. Fraction arithmetic avoids tolerance-based sign errors. Worst case number of regions exponential in unstable ReLU count; 4096 cap, fail with error rather than incomplete certification.

**Interval:** for affine row w, lower=sum min(w_i*l_i,w_i*u_i)+b; upper=sum max(...)+b. ReLU monotonic. Independent output bounds lose correlation. Combining c^T W and c^T b in the final affine layer is an optional stronger baseline.

**DeepPoly:** for each neuron retain one affine lower and upper expression in predecessor nodes and concrete bounds. For unstable ReLU l<0<u, upper = u/(u-l)*(z-l), lower either 0 or z (choose 0 if u<=-l). Substitute backwards with sign-aware selection, intersect with sound local interval when implemented. Stable ReLU is exact. This implementation is an educational variant.

**CROWN:** start with c at output; propagate row coefficients and constant backwards. At affine layer a <- aW, b <- b+a_old*d. At ReLU choose upper/lower line according to coefficient sign and requested bound; multiply coefficients by slope and accumulate intercept. Uses IBP preactivation bounds. Same lower heuristic as DeepPoly for the worked example; no optimization of slopes, branch-and-bound or general activations.

Toy result: q1 in [0,2] exact, [0,4] IBP, [0,3] DeepPoly/CROWN. Since margin=1+q1, exact [1,3], direct IBP [1,5], symbolic [1,4]. Computing independent IBP outputs instead gives [-1,7]. The comparison is not a runtime benchmark; symbolic methods do not dominate exact polyhedra in precision.

## Mở rộng số đầu vào

Lớp đầu dùng hai hàng a, b. Với i từ 1 đến d, đặt

```text
a_i = 2/d
r_i = d+1-2i
b_i = 2 r_i / sum_j |r_j|
z1 = a·x, z2 = b·x
```

Ở d=2 ta được a=(1,1) và b=(1,-1). Hai hàng có chuẩn L1 bằng 2 ở mọi d. Với d lẻ, phần tử giữa của b bằng 0 nhưng input tương ứng vẫn có trọng số 2/d trong a. Các lớp sau giống mạng gốc.

### Vì sao Polyhedra vẫn chính xác?

Ảnh của cả box qua lớp affine hai đầu ra là tổng Minkowski của các đoạn theo từng cột trọng số, cộng bias. Bắt đầu từ điểm bias. Khi thêm biến xᵢ với cột wᵢ, thay đa giác P bằng bao lồi của hai bản dịch P + lᵢwᵢ và P + uᵢwᵢ. Mọi điểm trung gian là tổ hợp lồi của hai đầu đoạn. Chiều ngược lại đúng vì P và đoạn đều lồi. Do đó miền trước ReLU đầu tiên là chính xác, kể cả khi nó suy biến thành điểm hoặc đoạn.

Lưu một tiền ảnh x tại mỗi đỉnh. Khi cắt cạnh theo ReLU, nội suy tiền ảnh cùng hệ số với giao điểm. Vì box lồi và ánh xạ đầu là affine, tiền ảnh luôn hợp lệ. Sau đó các lớp chỉ phụ thuộc (z1,z2), nên ta tiếp tục phân nhánh và tìm cực trị tại đỉnh như trong ví dụ 2D. Benchmark sử dụng phép chiếu cho cả d=2 để mọi mốc có cùng quy trình.

### Kiểm tra độc lập với bias đầu ra bằng 1

Do u1 và u2 không âm, v1 = u1+u2. Hạng v2 triệt tiêu trong hiệu hai đầu ra.

```text
m(x) = 1 + max(0,z1) + max(0,z2)
     = 1 + max(0,z1,z2,z1+z2)
min m = 1                                    (x = 0)
max m = 1 + max(0, ‖a‖₁, ‖b‖₁, ‖a+b‖₁)       (trên [-1,1]ᵈ)
```

Mỗi dạng tuyến tính đạt cực đại bằng chuẩn L1 khi từng xᵢ lấy dấu của hệ số. Với d=10, a+b=(14,12,10,8,6,4,2,0,-2,-4)/25. Tổng trị tuyệt đối bằng 62/25, nên max m = 87/25 = 3.48. Đường bao trên của mỗi ReLU đầu là z/2+1, do đó DeepPoly và CROWN cho cận trên 3 + ‖a+b‖₁/2 = 4.24. Interval trực tiếp cho 1 + [0,2] + [0,2] = [1,5]. Nếu tách đầu ra, [1,7] trừ [0,2] chỉ cho [-1,7].

`tests/test_scaling.py` kiểm tra các biểu thức này trên đủ 9 kích thước. Công thức đóng chỉ dùng trong test và giải thích, không dùng để tăng tốc verifier.

## Quantum

RY(t) = [[cos(t/2), -sin(t/2)],[sin(t/2), cos(t/2)]], t=x+theta in radians.
One qubit: psi=cos(t/2)|0>+sin(t/2)|1>.
Two qubits: CNOT maps |10> to |11>, giving psi=cos(t/2)|00>+sin(t/2)|11>.
Measuring target yields p0=cos^2(t/2), p1=sin^2(t/2).
Thus m=p0-p1=cos(t)=<Z_target>. This identity is specific to this circuit.

At rational midpoint a, Taylor P_N(a)=sum_{k=0}^N (-1)^k a^(2k)/(2k)!.
The Taylor polynomial through degree 2N+1 equals P_N. Since all derivatives of cos have magnitude <=1, remainder <= |a|^(2N+2)/(2N+2)!.
For an interval with radius r, the mean-value theorem gives |cos(t)-cos(a)|<=r.
Therefore cos(t) is in [P_N(a)-error-r, P_N(a)+error+r] intersect [-1,1].
Aggregate the min of lower bounds and max of upper bounds across all segments. Intersect lower with 1-max|t|^2/2 using cos(t)>=1-t^2/2. A concrete witness is accepted only when its rational Taylor upper <=0. No claim of noise or finite-shot robustness.

## Research roadmap

Phase 1: reproduce hand bounds and validate soundness against exact reference for small networks.
Phase 2 pilot: fixed 1/2-qubit circuit, exact analytic semantics and rational certificate.
Next: define arbitrary small circuits (RY/RZ/RX/CNOT), fixed trainable parameters, multi-feature box, measurement observable, interval/affine bounds on complex amplitudes or expectation; compare to exact analytic cases and numerical searches (search is not proof). Introduce multi-qubit entanglement and noise only after semantics and soundness checks. A classical ReLU verifier cannot simply be reused unchanged because gates are trigonometric/unitary rather than piecewise affine.
