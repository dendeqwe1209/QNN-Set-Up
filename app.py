"""CLI: kiểm tra một input và chứng nhận property trên cả miền."""
import argparse
from fractions import Fraction as F
from qnnverify.model import toy,box,forward,rational
from qnnverify.compare import compare
from qnnverify import quantum

def fmt(bounds):
    return "["+", ".join(f"{float(x):.8g}" for x in bounds)+"]"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="mode",required=True)
    classical=subs.add_parser("classical",help="Mạng ReLU 2-2-2-2")
    classical.add_argument("--box",nargs=4,default=["-1","1","-1","1"])
    classical.add_argument("--bias",default="1")
    classical.add_argument("--point",nargs=2,default=["0","0"])
    q=subs.add_parser("quantum",help="RY + tùy chọn CNOT")
    q.add_argument("--qubits",type=int,choices=[1,2],default=2)
    q.add_argument("--angle",nargs=2,default=["-1","1"])
    q.add_argument("--theta",default="0")
    q.add_argument("--point",default=None)
    q.add_argument("--segments",type=int,default=16)
    for sub in (classical,q):
        sub.add_argument("--plot",help="Đường dẫn hình PNG")
        sub.add_argument("--show",action="store_true",help="Mở biểu đồ matplotlib")
    args=parser.parse_args()
    try:
        if args.mode=="classical":
            domain=box(args.box)
            layers=toy(args.bias)
            results=compare(layers,domain)
            print("Method                    f1             f2             margin         status")
            for name,r in results.items():
                print(f"{name:25} {fmt(r['outputs'][0]):14} {fmt(r['outputs'][1]):14} {fmt(r['margin']):14} {r['status']}")
                if r.get("witness") is not None:
                    print("  Counterexample:",tuple(map(str,r["witness"])))
            point=tuple(map(rational,args.point))
            output,trace=forward(layers,point)
            print("Point:",tuple(map(str,point)),"->",tuple(map(str,output)))
            if not all(l<=x<=u for x,(l,u) in zip(point,domain)):
                print("  Point outside verification domain (forward only).")
            for i,(z,v) in enumerate(trace,1):
                print(f"Layer {i}: pre={tuple(map(str,z))}, post={tuple(map(str,v))}")
            if args.plot or args.show:
                from qnnverify.visualize import classical_figure,finish
                finish(classical_figure(domain,results),args.plot,args.show)
        else:
            lo,hi=map(rational,args.angle)
            r=quantum.verify(lo,hi,args.theta,args.qubits,args.segments)
            point=(lo+hi)/2 if args.point is None else rational(args.point)
            print("Qubits:",args.qubits,"RY(x+theta), theta=",args.theta)
            print("p0:",fmt(r["outputs"][0]),"p1:",fmt(r["outputs"][1]))
            print("Margin:",fmt(r["margin"]),r["status"])
            if r["witness"] is not None:
                print("Counterexample angle:",str(r["witness"]))
            print("Point (simulation only):",str(point),quantum.probabilities(point,args.theta,args.qubits))
            if args.plot or args.show:
                from qnnverify.visualize import quantum_figure,finish
                finish(quantum_figure(lo,hi,args.theta,args.qubits,r),args.plot,args.show)
    except (ValueError,ZeroDivisionError) as e:
        parser.error(str(e))

if __name__=="__main__":
    main()
