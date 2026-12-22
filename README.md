# QNN Set-Up — Input/Output Verification Lab

Prototype nghiên cứu theo yêu cầu: làm quen verification trên mạng neural nhỏ trước, sau đó chuyển sang mạch lượng tử ít qubit. Không train model; kiểm chứng model có trọng số cố định. Code chú thích tiếng Việt, tách riêng mô hình, thuật toán, hiển thị và test.

## 1. Cài đặt (Python 3.10+)

```powershell
git clone https://github.com/dendeqwe1209/QNN-Set-Up.git
cd QNN-Set-Up
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux/macOS: thay lệnh activate bằng `source .venv/bin/activate`.
Phần lõi và CLI không cần thư viện ngoài nếu không vẽ hình. GUI Streamlit và matplotlib là tùy chọn.

## 2. Phase 1 — Classical neural network

Mạng từ video (2 input, 2 hidden layer ReLU, 2 output):

- z1=x1+x2, z2=x1-x2; u=ReLU(z).
- q1=u1+u2, q2=u1-u2; v=ReLU(q).
- f1=1+v1+v2, f2=v2.
- Miền mặc định x1,x2 thuộc [-1,1]; property: f1-f2>0 với mọi input.

```bash
python app.py classical
python app.py classical --point 1 0 --plot classical.png
python app.py classical --box -1 1 -1 1 --bias -1
```

Kết quả tham chiếu trên mạng mặc định (không phải benchmark thời gian):

| Method | Lower | Upper | Status |
|---|---:|---:|---|
| Polyhedra exact | 1 | 3 | VERIFIED |
| Interval outputs | -1 | 7 | UNKNOWN |
| Interval margin | 1 | 5 | VERIFIED |
| DeepPoly | 1 | 4 | VERIFIED |
| CROWN | 1 | 4 | VERIFIED |

Ở ví dụ 2D, Polyhedra dùng phân nhánh ReLU và tìm đỉnh trong miền đầu vào; không phụ thuộc LP floating point. Đây là một cách triển khai exact reachability, không phải bản sao API MATLAB. DeepPoly dùng symbolic bounds + backsubstitution; CROWN dùng backward coefficients, IBP prebounds và cùng heuristic ReLU cho so sánh công bằng. Cả hai là phiên bản tuyến tính giáo dục, không phải toàn bộ tính năng của thư viện verifier gốc.

### Đo thời gian với 2 đến 10 node đầu vào

Chạy một mạng 10 đầu vào hoặc đo lần lượt từng kích thước theo bước 1.

```bash
python app.py classical --inputs 10
python app.py classical --inputs 3 --box -1 1 0 2 -2 1 --point 1 0 -1
python app.py benchmark --start 2 --stop 10 --repeats 100 --warmup 10 --seed 42 --csv timing.csv --plot timing.png
```

Bỏ `--plot timing.png` nếu chưa cài matplotlib. Lệnh `benchmark` mặc định chạy 3 lần khởi động và 30 lần đo cho mỗi cấu hình. Để đo riêng 10 đầu vào, đặt `--start 10 --stop 10`. Trên Streamlit, chọn **Classical ReLU** để đổi số node và cận từng biến, hoặc **Benchmark classical** để đo, xem biểu đồ và tải CSV. Hình miền đầu vào chỉ dùng cho 2D.

Mạng **d → 2 → 2 → 2** giữ nguyên hai lớp ẩn, lớp ra và điều kiện f1 > f2. Cả d đầu vào đều tham gia. Trọng số lớp đầu được chuẩn hóa để cận từng neuron trước ReLU vẫn là [-2,2] trên miền [-1,1]ᵈ. Cách dựng này khôi phục đúng mạng giải tay khi d=2. Polyhedra tính cả miền ảnh của lớp affine đầu tiên bằng số hữu tỉ. Cách làm này cần lớp đầu có đúng 2 neuron khi d > 2.

[Xem bảng thời gian, điều kiện đo và giới hạn diễn giải](docs/results/README.md) · [CSV kèm số đo gốc](docs/results/classical_2_10.csv) · [Công thức kiểm tra độc lập](docs/MATH.md)

![Thời gian kiểm chứng theo số đầu vào](docs/results/classical_2_10.png)

## 3. Phase 2 — Quantum pilot

```bash
python app.py quantum --qubits 1 --angle -1 1
python app.py quantum --qubits 2 --angle -1 1 --theta 0 --plot quantum.png
python app.py quantum --angle 2 3
```

Mạch 1 qubit: |0> -> RY(x+theta) -> đo.
Mạch 2 qubit: |00> -> RY(x+theta) trên qubit đầu -> CNOT(0,1) -> đo qubit đích.

Output p0,p1 là xác suất đo qubit mục tiêu; margin p0-p1=cos(x+theta).
Certificate dùng Taylor với sai số Lagrange và Lipschitz |cos(a)-cos(b)|<=|a-b|. Mỗi đoạn góc được bao bởi một khoảng an toàn. Các phép tính certificate sử dụng Fraction. Statevector và biểu đồ dùng float chỉ để minh họa. Theta là tham số cố định, không huấn luyện. Giới hạn 1–2 qubit, 1 input góc, RY và CNOT cố định, không noise, không shot. Chưa hỗ trợ QNN tổng quát, nhiều input hoặc gate tùy ý; không gán nhãn DeepPoly/CROWN cho quantum.

## 4. Giao diện trực quan

```bash
python -m streamlit run dashboard.py
```

Chọn Classical hoặc Quantum, đổi miền input/bias/offset, chạy kiểm chứng, xem bảng bound, trạng thái, đồ thị vùng input/output hoặc margin. Có thể kiểm tra một điểm riêng. Giao diện không dùng sampling để cấp certificate.

## 5. Vai trò từng file

| File | Vai trò |
|---|---|
| app.py | CLI: nhận tham số, chạy verifier, in bảng và forward trace, xuất hình. |
| dashboard.py | GUI local Streamlit, dùng lại core. |
| qnnverify/model.py | Mô hình mạng, miền input, forward, affine interval, trạng thái. |
| qnnverify/interval.py | IBP, có cả tính riêng output và gộp margin. |
| qnnverify/polyhedra.py | Tách đa giác theo active/inactive ReLU, tối ưu tại đỉnh chính xác. |
| qnnverify/relaxation.py | Công thức đường bao ReLU dùng chung. |
| qnnverify/deeppoly.py | Lưu symbolic constraints và backsubstitution. |
| qnnverify/crown.py | Backward bound propagation qua affine/ReLU. |
| qnnverify/quantum.py | Statevector và chứng nhận riêng cho mạch lượng tử pilot. |
| qnnverify/compare.py | Chạy 4 phương pháp, 5 cấu hình so sánh. |
| qnnverify/benchmark.py | Đo từng verifier, tổng hợp trung vị, tứ phân vị và xuất CSV. |
| tests/test_scaling.py | Đối chiếu nghiệm giải tích, phép chiếu, phản ví dụ và thống kê. |
| tests/test_dashboard.py | Kiểm tra Streamlit ở 10 đầu vào và chạy benchmark khi đã cài GUI. |
| qnnverify/visualize.py | Vẽ miền input/output và khoảng margin. |
| tests/test_verification.py | Regression, counterexample, degenerate box, kiểm tra soundness trên các mạng nhỏ, quantum. |
| docs/MATH.md | Công thức, giả định, tiêu chí kết luận và lộ trình nghiên cứu. |
| requirements.txt | Phụ thuộc GUI/plot. |
| .gitignore | Bỏ qua môi trường ảo, cache, hình xuất. |

## 6. Test

```bash
python -m unittest discover -s tests -v
```

VERIFIED: lower bound > 0. VIOLATED: có input cụ thể được xác nhận margin <= 0. UNKNOWN: chưa chứng minh được; không có nghĩa là mạng sai. Lưu ý số thập phân hiển thị là làm tròn, quyết định dùng Fraction chính xác.

Tài liệu gốc: [video MATLAB](https://www.youtube.com/watch?v=kINfn-ZYiLY), [DeepPoly](https://files.sri.inf.ethz.ch/website/papers/DeepPoly.pdf), [CROWN](https://arxiv.org/abs/1811.00866).

## 7. Scaling study (input / width / depth)

Thí nghiệm mới giữ nguyên QNN, bổ sung bộ đếm và benchmark Classical:

- Input: d → 2 → 2 → 2 với scaled_toy, d=2..10.
- Width: 2 → N → N → 2; N=2,4,6,8,12,16.
- Depth: 2 → [4 × (L−1)] → 2; L=2..6 đếm cả lớp output.
- Width/depth dùng deep_toy với seed 11,22,33, miền [-1,1]².
  Polyhedra xử lý trực tiếp input 2D, không chiếu qua lớp ẩn rộng.
- Mỗi mạng chạy ba giai đoạn độc lập: runtime lặp, bộ đếm hoạt động,
  peak Python memory qua tracemalloc. Không trộn profiling vào thời gian.
- Nếu vượt max_regions, ghi LIMIT/UNKNOWN và bỏ cận exact. Các verifier
  xấp xỉ vẫn chạy; không tính gap khi thiếu reference.

```bash
python app.py study --axis all --csv study_raw.csv --summary-csv study_summary.csv --plot scaling.png --counts-plot operations.png
python app.py study --axis width --sizes 2 4 8 16 --seeds 11 22 33 --repeats 20 --warmup 3
python app.py study --axis depth --sizes 2 3 4 5 6 --max-regions 4096
```

Trong Streamlit chọn **Scaling study** để thay đổi trục, kích thước,
seed và ngân sách region, tải dữ liệu gốc/tổng hợp.

- [Báo cáo thực nghiệm mới](docs/results/study/README.md)
- [Runtime và memory](docs/results/study/runtime_memory.png)
- [Số đếm và bit length](docs/results/study/work.png)
- [Dữ liệu gốc từng seed](docs/results/study/measurements.csv) · [Tổng hợp](docs/results/study/summary.csv)
- [Phân tích Big-O theo code](docs/MATH.md#scaling-study-độ-phức-tạp-và-hoạt-động-trong-code)

`qnnverify/study.py` điều phối các thí nghiệm. `qnnverify/metrics.py`
định nghĩa bộ đếm được truyền tùy chọn vào verifier. `deep_toy` trong
`model.py` sinh mạng tái lập được. `tests/test_study.py` kiểm tra số đếm,
output bất biến khi bật instrumentation, giới hạn region và đối chiếu bounds.
