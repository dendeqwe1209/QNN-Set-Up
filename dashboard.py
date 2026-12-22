"""Giao diện nghiên cứu chạy local bằng Streamlit."""
import streamlit as st
from qnnverify.model import scaled_toy,box,forward,rational
from qnnverify.compare import compare
from qnnverify import quantum
from qnnverify.visualize import classical_figure,quantum_figure
import matplotlib.pyplot as plt
from app import fmt

st.set_page_config(page_title="QNN Verification Lab",layout="wide")
st.title("QNN Verification Lab")
st.caption("MVP: classical ReLU verification → quantum circuit pilot")
mode=st.sidebar.radio("Model",["Classical ReLU","Benchmark classical","Scaling study","Quantum RY/CNOT"])
st.markdown("**VERIFIED:** cận dưới margin > 0. **VIOLATED:** có phản ví dụ. **UNKNOWN:** chưa chứng minh được.")
try:
    if mode == "Benchmark classical":
        from qnnverify.benchmark import benchmark, csv_text
        from qnnverify.visualize import benchmark_figure
        st.subheader("Thời gian kiểm chứng theo số đầu vào")
        st.write("Mạng d → 2 → 2 → 2, miền [-1, 1]ᵈ, bias đầu ra 1. "
                 "Interval được đo riêng theo hai cách tính margin.")
        with st.form("settings"):
            start, stop = st.slider("Số đầu vào", 2, 10, (2, 10))
            repeats = st.number_input("Số lần đo mỗi cấu hình", 2, 200, 30)
            warmup = st.number_input("Số lần chạy khởi động", 0, 20, 3)
            run = st.form_submit_button("Chạy benchmark")
        if run:
            with st.spinner("Đang đo từng phương pháp..."):
                st.session_state.benchmark_rows = benchmark(start, stop, repeats, warmup)
        rows = st.session_state.get("benchmark_rows")
        if rows:
            st.caption(f"Lần đo gần nhất · {rows[0]['repeats']} lần đo, "
                       f"{rows[0]['warmup']} lần khởi động mỗi cấu hình. "
                       "Thời gian trên máy chạy Streamlit, gồm cả bước chiếu của Polyhedra.")
            fig = benchmark_figure(rows)
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe([{k: v for k, v in row.items()
                           if k not in ("samples_ns", "repeats", "warmup", "seed")}
                          for row in rows], hide_index=True)
            st.download_button("Tải CSV kèm số đo gốc", csv_text(rows),
                               "classical_benchmark.csv", "text/csv")
    elif mode == "Scaling study":
        from qnnverify.study import AXES, SEEDS, study, summarize
        from qnnverify.benchmark import csv_text
        from qnnverify.visualize import study_figure, study_work_figure
        st.subheader("Scaling độc lập: input, width, depth")
        st.caption("Width/depth dùng mạng 2D và các seed cố định. Runtime, số đếm và peak Python memory đo bằng ba lượt riêng.")
        axis = st.selectbox("Trục thực nghiệm", list(AXES), index=1)
        sizes = st.multiselect("Kích thước", AXES[axis], default=list(AXES[axis]), key=f"sizes_{axis}")
        seeds = st.multiselect("Network seeds (width/depth)", SEEDS, default=list(SEEDS))
        repeats = st.number_input("Số lần đo mỗi mạng", 2, 100, 20)
        warmup = st.number_input("Warm-up mỗi mạng", 0, 20, 3)
        cap = st.number_input("Giới hạn region", 1, 4096, 4096)
        if st.button("Chạy scaling study"):
            if not sizes or not seeds:
                st.error("Chọn ít nhất một kích thước và một seed.")
            else:
                with st.spinner("Đang đo, profiling và đối chiếu exact..."):
                    st.session_state.study_rows = study(axis, sizes, seeds, repeats, warmup,
                                                        max_regions=cap)
        rows = st.session_state.get("study_rows")
        if rows:
            st.caption(f"Kết quả lần chạy gần nhất: {rows[0]['axis']}; "
                       f"{rows[0]['repeats']} lần đo mỗi cấu hình.")
            for figure in (study_figure, study_work_figure):
                fig = figure(rows)
                st.pyplot(fig)
                plt.close(fig)
            summary = summarize(rows)
            st.dataframe(summary, hide_index=True)
            st.download_button("Tải CSV chi tiết", csv_text(rows), "study_raw.csv", "text/csv")
            st.download_button("Tải CSV tổng hợp", csv_text(summary), "study_summary.csv", "text/csv")
    elif mode=="Classical ReLU":
        count = st.sidebar.slider("Số node đầu vào", 2, 10, 2)
        bounds = [st.sidebar.slider(f"x{i+1} domain", -5.0, 5.0, (-1.0, 1.0), step=.1)
                  for i in range(count)]
        bias=st.sidebar.number_input("Output bias",value=1.0,step=.5)
        domain = box([v for pair in bounds for v in pair])
        layers = scaled_toy(count, bias)
        st.write(f"Kiến trúc {count} → 2 → 2 → 2")
        with st.expander("Trọng số lớp đầu"):
            st.table([{f"x{i+1}": str(t) for i, t in enumerate(row)} for row in layers[0].W])
        st.latex(r"f_1= b+v_1+v_2,\quad f_2=v_2,\quad f_1-f_2>0")
        results=compare(layers,domain)
        st.table([{"Method":name,"f1":fmt(r["outputs"][0]),"f2":fmt(r["outputs"][1]),
                   "Margin":fmt(r["margin"]),"Status":r["status"]}
                  for name,r in results.items()])
        if count == 2:
            fig=classical_figure(domain,results)
            st.pyplot(fig); plt.close(fig)
        r=results["Polyhedra exact"]
        st.write("Exact argmin:",tuple(map(str,r["argmin"])))
        if r["witness"] is not None:
            st.error("Counterexample: "+str(tuple(map(str,r["witness"]))))
        st.subheader("Forward một input")
        point = [st.number_input(f"x{i+1}", value=0.0) for i in range(count)]
        out,trace=forward(layers, point)
        st.write("Output:",tuple(map(str,out)))
        if not all(a <= x <= b for (a, b), x in zip(bounds, point)):
            st.caption("Điểm nằm ngoài miền kiểm chứng.")
        st.table([{"Layer":i,"Pre":str(tuple(map(str,z))),"Post":str(tuple(map(str,v)))}
                  for i,(z,v) in enumerate(trace,1)])
    else:
        n=st.sidebar.radio("Qubits",[1,2],index=1)
        a,b=st.sidebar.slider("Angle domain (rad)",-6.0,6.0,(-1.0,1.0),step=.1)
        theta=st.sidebar.number_input("Fixed theta (rad)",value=0.0,step=.1)
        segments=st.sidebar.slider("Subintervals",1,128,16)
        lo,hi=map(rational,(a,b))
        r=quantum.verify(lo,hi,theta,n,segments)
        st.latex(r"p_0-p_1=\cos(x+\theta)>0")
        st.write("Circuit: RY(x+theta)"+(" → CNOT(0,1) → measure target" if n==2 else " → measure"))
        st.write("Status:",r["status"],"| Margin:",fmt(r["margin"]))
        st.write("p0:",fmt(r["outputs"][0]),"p1:",fmt(r["outputs"][1]))
        if r["witness"] is not None:
            st.error("Counterexample angle: "+str(r["witness"]))
        fig=quantum_figure(lo,hi,theta,n,r)
        st.pyplot(fig); plt.close(fig)
        point=st.number_input("Check angle (simulation)",value=0.0)
        st.write("Statevector:",quantum.statevector(point,theta,n))
        st.write("Probabilities:",quantum.probabilities(point,theta,n))
        st.caption("Certificate chỉ áp dụng cho mạch lý tưởng này; đồ thị sampling không phải chứng minh.")
except (ValueError,ZeroDivisionError) as exc:
    st.error(str(exc))
