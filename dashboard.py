"""Giao diện nghiên cứu chạy local bằng Streamlit."""
import streamlit as st
from qnnverify.model import toy,box,forward,rational
from qnnverify.compare import compare
from qnnverify import quantum
from qnnverify.visualize import classical_figure,quantum_figure
import matplotlib.pyplot as plt
from app import fmt

st.set_page_config(page_title="QNN Verification Lab",layout="wide")
st.title("QNN Verification Lab")
st.caption("MVP: classical ReLU verification → quantum circuit pilot")
mode=st.sidebar.radio("Model",["Classical ReLU","Quantum RY/CNOT"])
st.markdown("**VERIFIED:** cận dưới margin > 0. **VIOLATED:** có phản ví dụ. **UNKNOWN:** chưa chứng minh được.")
try:
    if mode=="Classical ReLU":
        a,b=st.sidebar.slider("x1 domain",-5.0,5.0,(-1.0,1.0),step=.1)
        c,d=st.sidebar.slider("x2 domain",-5.0,5.0,(-1.0,1.0),step=.1)
        bias=st.sidebar.number_input("Output bias",value=1.0,step=.5)
        domain=box([a,b,c,d])
        layers=toy(bias)
        st.latex(r"f_1= b+v_1+v_2,\quad f_2=v_2,\quad f_1-f_2>0")
        results=compare(layers,domain)
        st.table([{"Method":name,"f1":fmt(r["outputs"][0]),"f2":fmt(r["outputs"][1]),
                   "Margin":fmt(r["margin"]),"Status":r["status"]}
                  for name,r in results.items()])
        fig=classical_figure(domain,results)
        st.pyplot(fig); plt.close(fig)
        r=results["Polyhedra exact"]
        st.write("Exact argmin:",tuple(map(str,r["argmin"])))
        if r["witness"] is not None:
            st.error("Counterexample: "+str(tuple(map(str,r["witness"]))))
        st.subheader("Forward một input")
        x=st.number_input("x1",value=0.0)
        y=st.number_input("x2",value=0.0)
        out,trace=forward(layers,[x,y])
        st.write("Output:",tuple(map(str,out)))
        if not (a<=x<=b and c<=y<=d):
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
