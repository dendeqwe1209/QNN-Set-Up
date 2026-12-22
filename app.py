"""CLI: kiểm tra một input và chứng nhận property trên cả miền."""
import argparse
from pathlib import Path
from qnnverify.model import scaled_toy,box,forward,rational
from qnnverify.compare import compare
from qnnverify import quantum

def fmt(bounds):
    return "["+", ".join(f"{float(x):.8g}" for x in bounds)+"]"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="mode",required=True)
    classical=subs.add_parser("classical",help="Mạng ReLU d-2-2-2")
    classical.add_argument("--inputs", type=int, default=2, choices=range(2, 11))
    classical.add_argument("--box", nargs="+", help="d cặp cận, mặc định [-1,1] mỗi chiều")
    classical.add_argument("--bias",default="1")
    classical.add_argument("--point", nargs="+", help="d tọa độ, mặc định toàn 0")
    bench = subs.add_parser("benchmark", help="Đo thời gian các verifier classical")
    bench.add_argument("--start", type=int, default=2)
    bench.add_argument("--stop", type=int, default=10)
    bench.add_argument("--repeats", type=int, default=30)
    bench.add_argument("--warmup", type=int, default=3)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--csv", type=Path, help="Xuất cả số đo thô và thống kê")
    study_parser = subs.add_parser("study", help="Scaling theo input / width / depth, kèm profiling")
    study_parser.add_argument("--axis", choices=["all", "input", "width", "depth"], default="all")
    study_parser.add_argument("--sizes", type=int, nargs="+", help="Kích thước (chọn đúng một axis)")
    study_parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    study_parser.add_argument("--repeats", type=int, default=20)
    study_parser.add_argument("--warmup", type=int, default=3)
    study_parser.add_argument("--order-seed", type=int, default=42)
    study_parser.add_argument("--max-regions", type=int, default=4096)
    study_parser.add_argument("--csv", type=Path)
    study_parser.add_argument("--summary-csv", type=Path)
    study_parser.add_argument("--counts-plot", help="Xuất biểu đồ hoạt động bên trong verifier")
    q=subs.add_parser("quantum",help="RY + tùy chọn CNOT")
    q.add_argument("--qubits",type=int,choices=[1,2],default=2)
    q.add_argument("--angle",nargs=2,default=["-1","1"])
    q.add_argument("--theta",default="0")
    q.add_argument("--point",default=None)
    q.add_argument("--segments",type=int,default=16)
    for sub in (classical,bench,study_parser,q):
        sub.add_argument("--plot",help="Đường dẫn hình PNG")
        sub.add_argument("--show",action="store_true",help="Mở biểu đồ matplotlib")
    args=parser.parse_args()
    try:
        if args.mode == "benchmark":
            from qnnverify.benchmark import benchmark, csv_text
            rows = benchmark(args.start, args.stop, args.repeats, args.warmup, args.seed)
            print(" d  Method             median_ms    p25_ms    p75_ms   margin          status")
            for r in rows:
                bounds = fmt((r["lower"], r["upper"]))
                print(f"{r['inputs']:2}  {r['method']:18} {r['median_ms']:9.4f} "
                      f"{r['p25_ms']:9.4f} {r['p75_ms']:9.4f}   {bounds:15} {r['status']}")
            if args.csv:
                args.csv.write_text(csv_text(rows), encoding="utf-8", newline="")
            if args.plot or args.show:
                from qnnverify.visualize import benchmark_figure, finish
                finish(benchmark_figure(rows), args.plot, args.show)
        elif args.mode == "study":
            from qnnverify.study import study, summarize
            from qnnverify.benchmark import csv_text
            rows = study(args.axis, args.sizes, args.seeds, args.repeats, args.warmup,
                         args.order_seed, args.max_regions)
            print("axis   size   seed        method              ms        KiB    status")
            for r in rows:
                print(f"{r['axis']:6} {r['size']:4}   {str(r['network_seed']):11} "
                      f"{r['method']:18} {r['median_ms']:9.4f} "
                      f"{r['peak_python_bytes']/1024:9.1f}   {r['execution']} / {r['status']}")
            if args.csv:
                args.csv.write_text(csv_text(rows), encoding="utf-8", newline="")
            if args.summary_csv:
                args.summary_csv.write_text(csv_text(summarize(rows)), encoding="utf-8", newline="")
            if args.plot or args.counts_plot or args.show:
                from qnnverify.visualize import study_figure, study_work_figure, finish
                if args.plot or args.show:
                    finish(study_figure(rows), args.plot, args.show)
                if args.counts_plot:
                    finish(study_work_figure(rows), args.counts_plot, False)
        elif args.mode=="classical":
            domain = box(args.box or [-1, 1] * args.inputs)
            layers = scaled_toy(args.inputs, args.bias)
            if args.inputs != 2 and (args.show or args.plot):
                parser.error("Đồ thị miền chỉ hỗ trợ 2D. Dùng benchmark --plot để vẽ thời gian.")
            if len(domain) != args.inputs or (args.point and len(args.point) != args.inputs):
                parser.error("Cần d cặp cận cho --box và d tọa độ cho --point.")
            results=compare(layers,domain)
            print("Method                    f1             f2             margin         status")
            for name,r in results.items():
                print(f"{name:25} {fmt(r['outputs'][0]):14} {fmt(r['outputs'][1]):14} {fmt(r['margin']):14} {r['status']}")
                if r.get("witness") is not None:
                    print("  Counterexample:",tuple(map(str,r["witness"])))
            point=tuple(map(rational, args.point or [0] * args.inputs))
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
