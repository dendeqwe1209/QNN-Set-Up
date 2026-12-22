# Classical scaling study — 22/12/2026

## 1. Protocol

| Trục | Kiến trúc | Sweep | Bộ trọng số |
|---|---|---|---|
| Input | d → 2 → 2 → 2 | d=2..10 | scaled_toy cố định |
| Width | 2 → N → N → 2 | N=2,4,6,8,12,16 | deep_toy, seed 11,22,33 |
| Depth | 2 → [4 × (L−1)] → 2 | L=2..6, gồm output | deep_toy, seed 11,22,33 |

Miền input luôn là [-1,1]ᵈ. Property f1−f2>0. Hai cấu hình Interval
gồm lấy cận từng output rồi trừ và gộp trực tiếp margin. CROWN và
DeepPoly giữ nguyên relaxation heuristic trước đây. Polyhedra input
scaling dùng projection chính xác về 2D, width/depth cắt đa giác
trực tiếp trong box 2D. Width/depth giữ chiều input=2 để không phải
đổi thuật toán exact sang polytope nhiều chiều.

Hàng trọng số hidden có chuẩn L1=2; bias hidden lấy từ
{-1/2,-1/4,0,1/4,1/2}. Hàng output có chuẩn L1=1 và bias (1/4,0).
Trục depth giữ các hidden layer đầu và output chung khi tăng L với
cùng seed. Trục width sinh lại trọng số theo số chiều tương ứng.
Cả 5 cấu hình verifier dùng đồng nhất network SHA-256 trong mỗi case.

42 case theo trục/size/seed, gồm 39 bộ mạng khác nhau (width N=4
và depth L=3 dùng 3 mạng giống nhau, đo riêng tại mỗi trục).
5 cấu hình/case, 20 lần đo và 3 warm-up: 4.200 phép đo chính,
630 warm-up, thêm 210 lượt đếm và 210 lượt đo bộ nhớ.
Đảo thứ tự phương pháp bằng seed 42. Chỉ đo verify bằng perf_counter_ns,
loại I/O, dựng mạng, thống kê, vẽ hình. Đo tuần tự trên Python 3.12.16,
Linux x86_64, CPU AMD EPYC 9V74. [Môi trường](environment.json).

- **Runtime:** không bật Metrics/tracemalloc.
- **Instrumentation:** bật Metrics tại lượt riêng; đối chiếu kết quả với lượt runtime.
- **Memory:** dùng tracemalloc riêng, đo peak allocations của Python trong verify, không đo RSS toàn tiến trình. Bao gồm cả trace được verifier trả về.
- **Exact:** nếu vượt cap 4096 region, ghi execution=LIMIT, status=UNKNOWN, cận trống. Các phương pháp khác vẫn chạy. Thời gian đến cap lưu riêng, không gộp vào runtime thành công. Đây không phải timeout theo giây.
- **Precision:** chỉ khi có exact mới tính lower_gap = exact_min − lower và upper_gap = upper − exact_max. Cận so sánh bằng Fraction, cả margin lẫn từng output. Gap nhỏ hơn nghĩa là chặt hơn. Kiểm tra tiền ảnh argmin bằng forward.
- **Tổng hợp:** trung vị từng seed; sau đó lấy trung vị các trung vị. Dải runtime từ min P25 đến max P75 giữa seed; dải memory và số đếm là min–max. Các dải không phải CI.

## 2. Runtime đo được (ms)

### Input scaling

| Size | Polyhedra exact | Interval outputs | Interval margin | DeepPoly | CROWN |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.9170 | 0.0605 | 0.0690 | 0.4103 | 0.4000 |
| 3 | 1.2872 | 0.0691 | 0.0753 | 0.4855 | 0.4254 |
| 4 | 1.3803 | 0.0755 | 0.0825 | 0.5286 | 0.4533 |
| 5 | 2.0571 | 0.0895 | 0.0971 | 0.6303 | 0.5384 |
| 6 | 2.4873 | 0.0938 | 0.0989 | 0.7136 | 0.5680 |
| 7 | 3.1949 | 0.1009 | 0.1090 | 0.7764 | 0.6073 |
| 8 | 3.5800 | 0.1081 | 0.1199 | 0.8456 | 0.6846 |
| 9 | 4.5947 | 0.1163 | 0.1318 | 0.9671 | 0.7182 |
| 10 | 5.7472 | 0.1271 | 0.1384 | 1.1233 | 0.8063 |

### Width scaling

| Size | Polyhedra exact | Interval outputs | Interval margin | DeepPoly | CROWN |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.8188 | 0.0691 | 0.0740 | 0.5560 | 0.4315 |
| 4 | 6.6109 | 0.1547 | 0.1707 | 1.1343 | 0.8898 |
| 6 | 19.3940 | 0.2723 | 0.3061 | 1.9578 | 1.4776 |
| 8 | 42.1082 | 0.4330 | 0.4821 | 2.9672 | 2.1613 |
| 12 | 81.0979 | 0.8613 | 0.8976 | 5.4798 | 3.6685 |
| 16 | 221.1216 | 1.4714 | 1.5771 | 9.7042 | 6.1129 |

### Depth scaling

| Size | Polyhedra exact | Interval outputs | Interval margin | DeepPoly | CROWN |
|---:|---:|---:|---:|---:|---:|
| 2 | 2.5549 | 0.0792 | 0.1041 | 0.4600 | 0.5227 |
| 3 | 7.5523 | 0.1630 | 0.1790 | 1.2456 | 0.9517 |
| 4 | 15.1654 | 0.2366 | 0.2593 | 2.4301 | 1.4906 |
| 5 | 18.7654 | 0.3086 | 0.3219 | 3.4534 | 1.6972 |
| 6 | 33.8485 | 0.4095 | 0.4118 | 6.4533 | 2.4537 |

![Runtime và memory](runtime_memory.png)

## 3. Hoạt động và bộ nhớ

| Thực nghiệm | Chỉ tiêu | Mốc đầu → mốc cuối |
|---|---|---:|
| Input d=2→10 | Polyhedra final regions | 5 → 5 |
| Input d=2→10 | CROWN backward weight terms | 72 → 168 |
| Width N=2→16 | Polyhedra final regions (median) | 9 → 233 |
| Width N=2→16 | Polyhedra peak KiB (median) | 27,7 → 1.343,2 |
| Width N=2→16 | DeepPoly backsub calls | 14 → 70 |
| Width N=2→16 | CROWN backward calls | 6 → 6 |
| Depth L=2→6 | DeepPoly backsub calls | 14 → 46 |
| Depth L=2→6 | DeepPoly substituted coeffs (median) | 60 → 1.357 |
| Depth L=2→6 | CROWN backward weight terms | 96 → 480 |
| Depth L=2→6 | DeepPoly max denominator bits (median) | 10 → 267 |

![Các số đếm](work.png)

- Tăng input: exact vẫn 5 region. Runtime tăng chủ yếu do phép chiếu,
  lưu tiền ảnh và thao tác trên đầu vào dài hơn. Không thể quy mức tăng
  này cho bùng nổ số vùng.
- Tăng width: runtime Polyhedra từ 1,819 lên 221,122 ms (121,58 lần),
  region trung vị 9 lên 233, lớn nhất 295. Chưa có case chạm cap 4096.
  Với N=16, median memory khoảng 1,31 MiB Python allocations.
- Tăng depth: DeepPoly từ 0,460 lên 6,453 ms (14,03 lần), CROWN
  từ 0,523 lên 2,454 ms (4,69 lần). Số hệ số được thế của DeepPoly
  tăng mạnh hơn số hạng backward của CROWN. Độ dài mẫu số quan sát
  cũng tăng. Hai số đếm đo các loại hoạt động khác nhau, không phải
  là FLOPs tương đương. Tại L=2, DeepPoly nhanh hơn CROWN ở trung vị.
- Cả 210 cấu hình đều COMPLETE. Không có cơ sở từ số đo này để
  khẳng định growth mũ/đa thức tiệm cận hay tốc độ trên mọi mạng.

## 4. Độ chính xác và khả năng chứng nhận

Đếm theo case trong từng sweep. VERIFIED nghĩa lower>0; VIOLATED
chỉ khi có phản ví dụ cụ thể; UNKNOWN nghĩa chưa đủ cận để chứng nhận.
Đây là số lượng mạng có thể chứng minh property, không phải accuracy
phân loại hay tỷ lệ robust trên dataset huấn luyện.

| Phương pháp | Width (18 case): VERIFIED / VIOLATED / UNKNOWN | Depth (15 case): VERIFIED / VIOLATED / UNKNOWN |
|---|---:|---:|
| Polyhedra exact | 8 / 10 / 0 | 10 / 5 / 0 |
| Interval outputs | 1 / 0 / 17 | 1 / 0 / 14 |
| Interval margin | 3 / 0 / 15 | 2 / 0 / 13 |
| DeepPoly | 1 / 0 / 17 | 4 / 0 / 11 |
| CROWN | 1 / 0 / 17 | 4 / 0 / 11 |

Không có cận xấp xỉ nào vi phạm quan hệ chứa exact trong các mạng đo.
DeepPoly cho lower chặt hơn Interval margin ở 13/18 width case,
nhưng thấp hơn ở 5/18. CROWN chặt hơn ở 12/18, thấp hơn ở 6/18.
Vì vậy không kết luận DeepPoly/CROWN luôn trội hơn IBP direct margin
với heuristic hiện tại. Có thể cải thiện bằng việc giao thêm cận
IBP direct margin sau này, trong một thực nghiệm riêng.

## 5. Ý nghĩa các cột CSV

| Nhóm | Cột / ý nghĩa |
|---|---|
| Case identity | axis, size, inputs, width, depth, network_seed, network_sha256 |
| Protocol | repeats, warmup, order_seed, max_regions |
| Runtime | median_ms, p25_ms, p75_ms, samples_ns (danh sách nanosecond từng lượt) |
| Memory | peak_python_bytes (một lượt riêng) |
| Verification | execution, status, lower, upper, exact_available, lower_gap, upper_gap. Fraction lưu dạng chuỗi chính xác. |
| Interval | bound_terms: số hệ số ghép với một khoảng trong linear_bounds. bound_minmax: 2 phép min/max chọn cận/hạng. forward_relu_checks / forward_unstable: số ReLU kiểm tra qua IBP và số bất định. margin_affine_terms: số hạng gộp objective trực tiếp. |
| CROWN | backward_calls, backward_layers, backward_weight_terms (chỉ ma trận W, không tính bias), backward_relu_terms. |
| DeepPoly | backsub_calls, backsub_node_visits (cả node hệ số 0), backsub_nonzero_nodes, backsub_coeff_terms (cạnh thực sự duyệt), symbolic_relu_checks / symbolic_unstable. |
| Polyhedra | projection_steps, hull_calls, hull_candidates, hull_max_vertices, affine_form_terms, region_relu_checks, split_events, clip_calls, clip_intersections, vertex_evaluations, peak_regions (lớn nhất bộ đếm ngân sách region nội bộ), final_regions, final_vertices. |
| Fraction | max_numerator_bits, max_denominator_bits: lớn nhất quan sát tại các checkpoint, gồm dữ liệu ban đầu. Không đo mọi toán hạng tạm nội bộ. |

Ô trống là không áp dụng/chưa có kết quả; 0 là bộ đếm đã được đặt
và bằng 0. peak_regions có thể vượt cap ở lượt LIMIT, cho biết số
vùng kiểm tra ngay lúc dừng. Dữ liệu summary gộp median theo seed.

## 6. Tái lập

```bash
python app.py study --axis all --seeds 11 22 33 --repeats 20 --warmup 3 --order-seed 42 --max-regions 4096 --csv measurements.csv --summary-csv summary.csv --plot runtime_memory.png --counts-plot work.png
```

- [Raw per case](measurements.csv)
- [Summary per size](summary.csv)
- [Big-O và mô hình toán](../../MATH.md)

Giới hạn: chỉ ba seed cho width/depth, số đầu vào vẫn 2 ở hai trục này,
mạng dense toy với row normalization và bounded bias, chưa có mạng
train thật. Width/depth không giữ cố định số unstable ReLU thực tế
nên chỉ đo theo kiến trúc; các bộ đếm giải thích sự khác biệt. Fraction
và việc giữ toàn bộ trace ảnh hưởng đáng kể runtime/memory; kết quả
không đại diện cho implementation tối ưu GPU hoặc thư viện production.
