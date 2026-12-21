# Chi phí kiểm chứng từ 2 đến 10 đầu vào

Trên mạng 10 đầu vào, **Interval margin** có thời gian trung vị thấp nhất trong các cấu hình chứng minh được f1 > f2. **Polyhedra** xác định đầy đủ khoảng margin. Cả bốn phương pháp đều chứng minh được tính chất tại cả 9 kích thước khi Interval tính trực tiếp margin.

## Thời gian trung vị mỗi lần kiểm chứng (ms)

| Đầu vào | Polyhedra exact | Interval outputs | Interval margin | DeepPoly | CROWN |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.8554 | 0.0579 | 0.0652 | 0.3632 | 0.3649 |
| 3 | 1.3190 | 0.0672 | 0.0747 | 0.4465 | 0.4295 |
| 4 | 1.4425 | 0.0741 | 0.0819 | 0.5199 | 0.4583 |
| 5 | 1.9538 | 0.0834 | 0.0912 | 0.5868 | 0.5032 |
| 6 | 2.2864 | 0.0881 | 0.0963 | 0.6460 | 0.5368 |
| 7 | 3.1667 | 0.0991 | 0.1068 | 0.8239 | 0.6177 |
| 8 | 3.7036 | 0.1066 | 0.1128 | 0.8750 | 0.6562 |
| 9 | 4.8341 | 0.1134 | 0.1233 | 0.9838 | 0.7337 |
| 10 | 6.1028 | 0.1314 | 0.1387 | 1.1151 | 0.8504 |

![Trung vị và khoảng tứ phân vị](classical_2_10.png)

Trục đứng dùng thang log. Vùng tô biểu diễn 50% số đo ở giữa, từ phân vị 25 đến phân vị 75. So với 2 đầu vào, tại 10 đầu vào trung vị tăng khoảng 7,13 lần với Polyhedra, 2,13 lần với Interval margin, 3,07 lần với DeepPoly và 2,33 lần với CROWN.

## Độ chặt tại 10 đầu vào

| Cấu hình | Khoảng margin | Kết luận |
|---|---|---|
| Polyhedra exact | [1, 3.48] | VERIFIED |
| Interval outputs | [-1, 7] | UNKNOWN |
| Interval margin | [1, 5] | VERIFIED |
| DeepPoly | [1, 4.24] | VERIFIED |
| CROWN | [1, 4.24] | VERIFIED |

Interval outputs mất tương quan giữa hai đầu ra nên cho cận dưới âm. Tính margin trước khi lấy cận loại bỏ v2, giúp xác nhận cận dưới 1. Trong ví dụ này, cả bốn cấu hình thành công đều tìm được cận dưới chính xác. Sai khác ở cận trên không ảnh hưởng đến kết luận f1 > f2.

## Điều kiện đo và cách chạy lại

- Linux x86_64, AMD EPYC 9V74, Python 3.12.16, số hữu tỉ Fraction. Thực thi tuần tự trong một tiến trình Python.
- Kiểm chứng trên toàn miền [-1,1]ᵈ với mạng d → 2 → 2 → 2 và bias đầu ra 1. Một mạng cố định ở mỗi kích thước. [Công thức và đối chiếu](../MATH.md).
- Tăng d từ 2 đến 10. Mỗi lượt đảo thứ tự 5 cấu hình với seed 42. Bỏ 10 lượt khởi động tại mỗi d và giữ 100 lượt đo, tổng 4.500 phép đo.
- Đo bằng perf_counter_ns quanh từng lệnh verify, bao gồm kiểm tra kích thước, tính cận, trace và phép chiếu của Polyhedra. Loại thời gian dựng mạng, vẽ đồ thị và ghi tệp. Mỗi phương pháp tự tính lại các cận cần dùng.
- [CSV](classical_2_10.csv) lưu trung vị, P25, P75 theo ms, hai cận, trạng thái và danh sách samples_ns theo ns cho từng cấu hình. Mỗi dòng tương ứng 100 lần đo trên cùng một mạng.
- Chạy lệnh sau từ thư mục gốc sau khi cài requirements.txt.

```bash
python app.py benchmark --start 2 --stop 10 --repeats 100 --warmup 10 --seed 42 --csv timing.csv --plot timing.png
```

Thời gian phụ thuộc máy, tải hệ thống, cách biểu diễn số và hình học của mạng. 100 lần đo phản ánh độ dao động thời gian trên cùng bài toán. Chưa đo sự thay đổi khi tăng chiều rộng hoặc độ sâu lớp ẩn, cũng chưa khảo sát nhiều bộ trọng số ngẫu nhiên. Không suy ra độ phức tạp tiệm cận hoặc thứ hạng chung từ bảng này.
