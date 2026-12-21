"""Hình minh họa; float chỉ dùng để vẽ, không tham gia certificate."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon
from .quantum import probabilities

def classical_figure(domain,results):
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    (l1,h1),(l2,h2)=[tuple(map(float,b)) for b in domain]
    ax=axes[0]
    ax.add_patch(Rectangle((l1,l2),h1-l1,h2-l2,color="tab:blue",alpha=.25))
    ax.set_xlim(l1-.25,h1+.25); ax.set_ylim(l2-.25,h2+.25)
    ax.set_title("Input box"); ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.set_aspect("equal")
    ax=axes[1]
    ib=results["Interval outputs"]["outputs"]
    dp=results["DeepPoly"]["outputs"]
    for name,bs,color in [("IBP box",ib,"tab:orange"),("DeepPoly numeric box",dp,"tab:green")]:
        (l,h),(j,k)=[tuple(map(float,b)) for b in bs]
        ax.add_patch(Rectangle((l,j),h-l,k-j,fill=False,edgecolor=color,
                               linewidth=2,linestyle="--",label=name))
    for i,p in enumerate(results["Polyhedra exact"]["polygons"]):
        p=[tuple(map(float,x)) for x in p]
        ax.add_patch(Polygon(p,closed=True,color="tab:blue",alpha=.22,
                             label="Exact regions" if i==0 else None))
        ax.plot([x[0] for x in p],[x[1] for x in p],".",color="tab:blue",ms=3)
    ax.autoscale_view()
    low=min(ax.get_xlim()[0],ax.get_ylim()[0]); high=max(ax.get_xlim()[1],ax.get_ylim()[1])
    ax.plot([low,high],[low,high],":",color="tab:red",label="f1=f2")
    ax.set_xlim(low,high); ax.set_ylim(low,high); ax.set_aspect("equal")
    ax.set_title("Output space"); ax.set_xlabel("f1"); ax.set_ylabel("f2")
    ax.legend(fontsize=7,loc="upper left")
    ax=axes[2]
    for i,(name,r) in enumerate(results.items()):
        l,h=map(float,r["margin"])
        ax.plot([l,h],[i,i],marker="|",linewidth=4)
        ax.text((l+h)/2,i+.12,f"[{l:.3g}, {h:.3g}]",ha="center",fontsize=8)
    ax.set_yticks(range(len(results)),list(results))
    ax.invert_yaxis(); ax.axvline(0,color="tab:red",linestyle=":")
    ax.set_title("Margin bounds"); ax.set_xlabel("f1 - f2")
    return fig

def quantum_figure(lo,hi,theta,qubits,result):
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    xs=[lo+(hi-lo)*i/200 for i in range(201)]
    vals=[probabilities(x,theta,qubits) for x in xs]
    xx=list(map(float,xs))
    axes[0].plot(xx,[p[0] for p in vals],label="p0")
    axes[0].plot(xx,[p[1] for p in vals],label="p1")
    axes[0].set_title("Statevector simulation (not proof)")
    axes[0].set_xlabel("x [rad]"); axes[0].set_ylim(-.05,1.05); axes[0].legend()
    l,h=map(float,result["margin"])
    axes[1].axhspan(l,h,alpha=.18,label="Certified enclosure")
    axes[1].plot(xx,[p[0]-p[1] for p in vals],label="Simulated margin")
    axes[1].axhline(0,color="tab:red",linestyle=":")
    axes[1].set_ylim(-1.1,1.1); axes[1].set_xlabel("x [rad]")
    axes[1].set_title("p0 - p1"); axes[1].legend(fontsize=8)
    return fig

def finish(fig,path,show):
    if path:
        fig.savefig(path,dpi=160)
        print("Saved plot:",path)
    if show:
        plt.show()
    plt.close(fig)


def benchmark_figure(rows):
    """Thang log cho phép nhìn rõ cả IBP và Polyhedra trên cùng hình."""
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for name in dict.fromkeys(r["method"] for r in rows):
        data = [r for r in rows if r["method"] == name]
        xs = [r["inputs"] for r in data]
        line, = ax.plot(xs, [r["median_ms"] for r in data], "o-", label=name)
        ax.fill_between(xs, [r["p25_ms"] for r in data],
                        [r["p75_ms"] for r in data], color=line.get_color(), alpha=.16)
    ax.set_xticks(sorted({r["inputs"] for r in rows}))
    from matplotlib.ticker import LogLocator, FuncFormatter
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Số node đầu vào (d)")
    ax.set_ylabel("Thời gian mỗi lần kiểm chứng (ms, thang log)")
    ax.set_title("Mạng d → 2 → 2 → 2   |   Trung vị và khoảng P25–P75")
    ax.grid(alpha=.2, which="both")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    return fig
