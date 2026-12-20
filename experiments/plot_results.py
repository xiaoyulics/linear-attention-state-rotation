#!/usr/bin/env python3
"""Regenerate the data figures directly from the archived JSON.

Run this script from anywhere in the project tree. By default it writes
only to a sibling figures/ folder. --install copies the generated PDF files
to both manuscripts. Figure 1 is separate and Figure 7 is TikZ.
"""
from __future__ import annotations
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import json
import shutil
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(d for d in (HERE, *HERE.parents) if (d / "results/baselines").is_dir())
RESULTS = ROOT / "results"
OUT = HERE / "figures"
BLUE, GREEN, ORANGE, ROSE, PURPLE, GREY, INK, GOLD = (
    "#16528B", "#087765", "#AB5010", "#A53155", "#68439D", "#58667A", "#172333", "#B48420"
)
mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 6,
    "font.family": "DejaVu Sans", "font.size": 6.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GREY, "axes.linewidth": .55,
    "axes.axisbelow": True, "axes.labelcolor": INK, "axes.labelsize": 6.9,
    "axes.labelpad": 2.3, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.7,
    "ytick.major.pad": 1.6, "xtick.major.width": .45, "ytick.major.width": .45,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
    "legend.fontsize": 6.25, "legend.borderpad": 0, "legend.frameon": False,
    "legend.handlelength": 1.45, "legend.labelspacing": .35,
    "legend.handletextpad": .42, "legend.columnspacing": .9, "lines.markersize": 3,
    "lines.linewidth": 1.15, "lines.markeredgewidth": .65, "axes.titlesize": 7.5,
    "axes.titleweight": "bold", "axes.titlepad": 5, "figure.dpi": 180
})

def load(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))

def baseline(name):
    return load("baselines/" + name)

def panels(cols, titles, *, base=48, height=94):
    # Dimensions in final print points, with a full-width line measuring six inches.
    total = base + height + 16
    fig = plt.figure(figsize=(6, total/72))
    out = []
    for (x, w), title in zip(cols, titles):
        ax = fig.add_axes((x/432, base/total, w/432, height/total))
        ax.set_title(title, loc="left")
        ax.grid(axis="y", linewidth=.45, color="#D7DFE7")
        out.append(ax)
    return fig, out

def key(fig, ax, *, n=1, y=4, xpos=None, **kwargs):
    x = (ax.get_position().x0 + ax.get_position().x1)/2 if xpos is None else xpos
    return ax.legend(loc="lower center", ncols=n, borderaxespad=0,
                     bbox_to_anchor=(x, y/(72*fig.get_figheight())),
                     bbox_transform=fig.transFigure, **kwargs)

def check(fig):
    """Check visible text bounds at the prescribed six-inch width, using Agg."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    rects = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(renderer)
        if b.width <= 0 or b.height <= 0:
            continue
        if not fig.bbox.contains(b.x0, b.y0) or not fig.bbox.contains(b.x1, b.y1):
            raise ValueError(f"Text outside figure: {t.get_text()!r} {b.bounds}")
        rects.append((t.get_text(), b))
    for (a, u), (b, v) in combinations(rects, 2):
        if u.padded(.4).overlaps(v.padded(.4)):
            raise ValueError(f"Text collision: {a!r} / {b!r} {u.bounds} {v.bounds}")
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg and any(leg.get_window_extent(renderer).overlaps(other.bbox) for other in fig.axes):
            raise ValueError(f"Legend over plot: {ax.get_title(loc='left')}")
    return len(rects)

def finish(fig, name):
    count = check(fig)
    dst = OUT / (name + ".pdf")
    fig.savefig(dst, metadata={"CreationDate": None, "ModDate": None, "Title": name})
    if b"/Subtype /Image" in dst.read_bytes():
        raise ValueError(f"Unexpected raster in {dst}")
    print(name, count, "visible text boxes checked")
    plt.close(fig)
    return dst

def fig2():
    p = load("additive_bottleneck_profiler")["pointer_hop_sweep_dh64_K4"]
    t = load("harness2_theory_verification")["multihop_initial_noise_bisector_snr"]
    h = np.arange(1, 7)
    assert t["d_k"] == 64 and t["K_dist"] == 4
    rows = [p[f"h={i}"] for i in h]
    assert all((r["d_h"], r["K_dist"]) == (64, 4) for r in rows)
    r = t["K_dist"]/t["d_k"]
    fig, (a,b,c) = panels([(31,104),(173,108),(319,107)],
                           ["a  Incremental fit", "b  Readout SNR", "c  Damping proxy"],
                           base=67, height=91)
    floor = np.zeros(len(h))
    for col, field, label in [("#CBD6E2","g_pigeonhole","Residual"),
                              ("#EDBB7E","delta_erasure","Delta gain"),
                              (BLUE,"delta_rotation","Rotation gain")]:
        y = np.array([z[field] for z in rows])
        a.bar(h, y, .72, bottom=floor, color=col, label=label)
        floor += y
    np.testing.assert_allclose(floor, [z["e_gla"] for z in rows], atol=3e-6)
    boundary = r/(1+r) + 1/(1+r*(4.**(h-1)+2)/3)
    a.plot(h, boundary, "D--", color=ROSE, ms=2.6, label="Population boundary")
    a.set(xticks=h, ylim=(0,1.06), yticks=[0,.25,.5,.75,1], xlabel="Hops $h$", ylabel="Normalized error")
    key(fig,a)
    data = [t["hops"][f"h={i}"] for i in h]
    vals = lambda f: np.array([s[f] for s in data])
    grid = np.linspace(1,6,241)
    b.plot(h, vals("snr_cda_mc_2000"), "o-", color=BLUE, label="CDA, initial")
    b.plot(grid, 3/r/(4**grid+2), color=ORANGE, label="Bisector, initial")
    mean = vals("snr_bisector_mc_2000")
    ll, uu = vals("snr_bisector_mc_ci95").T
    b.errorbar(h, mean, yerr=[mean-ll,uu-mean], fmt="s", ms=2, capsize=1.7, color=ORANGE)
    b.plot(grid, np.tanh(2**(-grid)*np.arcsinh(1.))**2/r, "-.", color=GREEN, label="PSD optimum, both")
    b.plot(grid, 4**(-grid)/r, ":", color=ROSE, lw=1.5, label="Bisector, terminal")
    b.set(xticks=h, yscale="log", ylim=(.0018,32), xlabel="Hops $h$")
    b.set_yticks([.01,.1,1,10],["0.01","0.1","1","10"])
    b.minorticks_off()
    key(fig,b)
    tau = np.geomspace(.0025, 1, 481)
    for bits,color,style,m in [(3,GREEN,"--","^"), (7,BLUE,"-","o"), (10,ROSE,"-.","s")]:
        opt = 2**(-bits/2)
        c.loglog(tau, 2**(-bits)/tau+tau, style, color=color,
                 label=rf"$b={bits}$   $\tau_*={opt:.3f}$")
        c.plot(opt, 2*opt, m, mec="white", ms=4, color=color)
    c.set(xlim=(tau[0],1.1),ylim=(.04,65),xlabel=r"Damping $\tau$",ylabel=r"$2^{-b}/\tau+\tau$")
    c.set_xticks([.01,.1,1],["0.01","0.1","1"])
    c.set_yticks([.1,1,10],["0.1","1","10"])
    c.minorticks_off()
    key(fig,c)
    return finish(fig,"fig_bottleneck_profiler")

def fig3():
    run = load("pointer_chains")
    assert len(run["seeds"]) == 3
    arms = run["paired_counterfactual_8arms"]
    replay = run["rotation_factor_replay_all_depths"]
    edge = run["single_edge_surgical_heatmap"]["h6"]
    fig, (a,b,c) = panels([(27,132),(179,116),(318,109)],
                           ["a  Paired transport", "b  Replay on frozen CDA", "c  One edge at $h=6$"],
                           base=77, height=100)
    depths = [1,2,3,4,6,8]
    def extract(table, labels):
        rows = [table[k]["paired_4choice_pct"] for k in labels]
        return np.array([(p["mean"], p["sd"]) for p in rows]).T
    def trace(ax, table, label, color, fmt, weight):
        y, s = extract(table,[f"h{d}" for d in depths])
        ax.plot(depths,y,fmt,lw=weight,color=color,label=label,ms=3)
        ax.fill_between(depths,np.maximum(y-s,0),np.minimum(y+s,100),color=color,alpha=.15)
    for ax in (a,b):
        ax.axvspan(5,8.45,color="#ECF1F7",zorder=-2)
        ax.set(xlim=(.55,8.45),ylim=(-4,105),xticks=depths,yticks=[0,25,50,75,100],xlabel="Depth $h$")
    a.set_ylabel("Paired accuracy (%)")
    for k, label, color, fmt, w in [
        ("cda","CDA",BLUE,"-o",1.7), ("deltaprod2_refl","DeltaProduct-2",GREEN,"--^",1.1),
        ("gdn_refl","GDN-Refl",ORANGE,"-s",1.1), ("ckda","Signed KDA",PURPLE,"-d",1.1),
        ("gdn_2step_psd","2-step PSD",GOLD,"-.v",1), ("gdn_psd","GDN-PSD",ROSE,":D",.95),
        ("kda","KDA","#457657","--+",.95), ("gla_fixed","Fixed GLA",GREY,":x",.95)]:
        trace(a, arms[k]["depths"],label,color,fmt,w)
    key(fig,a,n=2,xpos=.201,y=12)
    for k,label,col,fmt,w in [
        ("full","Full CDA",BLUE,"-o",1.65), ("no_R_write_all","No write rotation",GREY,"--s",1),
        ("no_R_old_other_chains_all","Spectator rotations off",GREEN,"-^",1.3),
        ("no_R_old_query_path","Query rotations off",ROSE,"-v",1.35),
        ("reverse_R_old_query_path","Query transposed",PURPLE,"-.d",1.05)]:
        trace(b,replay[k],label,col,fmt,w)
    key(fig,b)
    x = np.arange(1,7)
    for k,label,color,m,dx in [("query_chain_edge","Query",ROSE,"v",-.1),
                               ("distractor_chain_edge","Spectator",GREEN,"^",.1)]:
        y,s = extract(edge[k],[f"hop_{i}" for i in x])
        c.errorbar(x+dx,y,yerr=s,fmt=m,color=color,label=label,capsize=2,ms=4,elinewidth=.9)
    y0 = replay["full"]["h6"]["paired_4choice_pct"]["mean"]
    c.axhline(y0,color=BLUE,ls="--",lw=.85,label=f"Full ({y0:.1f}%)")
    c.axhline(100/16,color=GREY,ls=":",lw=.85,label="Guess (6.25%)")
    c.set(xlabel="Disabled hop $j$",xticks=x,xlim=(.5,6.5),ylim=(-4,72),yticks=[0,20,40,60])
    key(fig,c,y=12)
    return finish(fig,"fig8_pointer_replay")

def fig4():
    data = load("tier1_microscopes")
    specs = [
        ("exp_1a_trained_multihop_pointer_chaining","Hops $h$",[1,2,3,4,6],lambda d,x:d[f"h={x}"]),
        ("exp_1b_mqar_aliasing_2d_phase_transition","Base width $d_h$",[16,24,32,48],lambda d,x:d[f"dh={x}"]["N=512"]),
        ("exp_1c_non_abelian_s5_word_tracking","Word length $N$",[32,64,160],lambda d,x:d[f"N={x}"]),
        ("exp_1d_anisotropy_and_two_error_quantization","Fractional bits $b$",[2,3,4,5,7],lambda d,x:d[f"b={x}_bits"]),
    ]
    fig,axes = panels([(27,89),(130,89),(233,89),(336,89)],
                      ["a  One chain","b  Three hops","c  $S_5$ tracking","d  Rounding"],base=45,height=84)
    traces = {}
    for i,(ax,(keyname,xlab,x,fn)) in enumerate(zip(axes,specs)):
        rows = data[keyname]
        if i==3:
            rows = rows["two_error_state_quantization"]
        for k,label,color,fmt in [
            ("fcm","CDA",BLUE,"o-"),("gdn","GDN",ORANGE,"s--"),("gla","Diagonal",GOLD,"v:"),
            ("kda","KDA",ROSE,"x--"),("deltaproduct2","DeltaProduct-2",GREEN,"d-."),
            ("gla_2x_state",r"Diagonal, $2d_h$",PURPLE,"^-.")]:
            if k not in rows:
                continue
            values = [fn(rows[k],u) for u in x]
            line, = ax.plot(x,values,fmt,color=color,lw=1.45 if k=="fcm" else 1.0,label=label)
            traces[k] = line
        ax.set(xticks=x, xlabel=xlab, ylim=(-5,105), yticks=[0,25,50,75,100])
        ax.margins(x=.08)
        if i:
            ax.set_yticklabels([])
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(handles=list(traces.values()),loc="lower center",ncols=6,
               bbox_to_anchor=(.5,.035),borderaxespad=0,columnspacing=1.3)
    return finish(fig,"fig2_tier1_microscopes")

def h100(name):
    return load("h100/" + name)

def fig5():
    w = baseline("check_schur")["chunk_sweep_and_stateful_decode"]
    m3_dec = h100("m3_h100_roofline")["part4_equal_init_state_triton_decode"]["steps=1024"]
    m2_32 = {r["kind"]: r for r in h100("m2_h100_foundation")["runs_32b_bf16"]}
    fig,(a,b,c) = panels([(31,105),(170,105),(308,121)],
                         ["a  Decode vs GDN", "b  A100 fwd + bwd", "c  Stage 2, stride 4"],
                         base=66, height=92)
    batches = [1,16,64,256]
    x = np.arange(4)
    for model, col, marker in [("A100",BLUE,"-o"),("L40S",GREEN,"-s"),("H200",ROSE,"-^"),
                               ("A100 ×256",PURPLE,"--d"),("H100 ×1024",ORANGE,"-D")]:
        if model=="A100 ×256":
            r = w["stateful_256step_decode"]
            val = np.array([[r[f"H{h}_B{batch}"]["parity_pct"] for h in (8,32,40)]
                             for batch in batches])
        elif model=="H100 ×1024":
            val = np.array([[m3_dec[f"H={h}"][f"B={batch}"]["cda_pct_of_gdn"] for h in (8,32,40)]
                             for batch in batches])
        else:
            geom = baseline("k2_roofline_"+model)["geometries"]
            assert len(geom)==3
            rows = [[v["decode_triton"][f"B={batch}"] for v in geom.values()]
                    for batch in batches]
            val = np.array([[100*v["fcm_tok_s"]/v["gdn_tok_s"] for v in g] for g in rows])
        a.plot(x,np.median(val,axis=1),marker,color=col,label=model,
               lw=1.45 if "1024" in model else 1.15)
        a.fill_between(x,np.min(val,axis=1),np.max(val,axis=1),color=col,alpha=.08)
    a.axhline(100,color=GREY,lw=.75,ls=":")
    a.set(xticks=x,xticklabels=batches,ylim=(70,104),yticks=[70,80,90,100],
          xlabel="Batch size",ylabel="CDA / GDN (%)")
    key(fig,a,n=2)
    tests = w["chunk_sweep_fwd_and_fb"]
    y = [tests[g]["fwd_bwd"] for g in ("350M_H8","8B_H32","32B_H40")]
    def speed(name):
        return np.array([v[name+"_fb"]["p50_tok_s"] for v in y])
    scale = 100/speed("gdn_c64")
    x = np.arange(3)
    for k,col,label,dx in [
        ("wy_2c_c32","#9DAABB","WY 32",-.30),("schur_1c_c32","#926228","Schur 32",-.10),
        ("wy_2c_c64",GREEN,"WY 64",.10),("schur_1c_c64",BLUE,"Schur 64",.30)]:
        b.bar(x+dx,scale*speed(k),.195,color=col,label=label)
    gain = 100*(speed("schur_1c_c64")/speed("wy_2c_c64")-1)
    for i, inc in enumerate(gain):
        b.text(i+.12,scale[i]*speed("schur_1c_c64")[i]+3,f"+{inc:.1f}%",ha="center",
               va="bottom",color=BLUE,fontsize=6.2)
    b.set(xticks=x,xticklabels=["350M","8B","32B"],ylim=(0,104),yticks=[0,25,50,75,100],
          xlabel="Layer width",ylabel=r"% of GDN ($C=64$)")
    b.axhline(100,color=GREY,lw=.75,ls=":")
    key(fig,b,n=2)
    # Treat different base precisions as different groups. Q32 BF16 populated from matched M2 H100/H200 runs.
    slots = ["O7\nBF16","Q7\nBF16","Q8\nBF16","Q32\nNF4","Q32\nBF16"]
    z = np.full((4,5),np.nan)
    for j,model in enumerate(("olmo2_7b","qwen25_7b","qwen3_8b","qwen25_32b")):
        for i,method in enumerate(("gla","gdn","fcm")):
            suffix = "_s2" if j==3 and i in (1,2) else ""
            data = baseline(f"k4_{model}_{method}{suffix}")
            slot = 4 if j==3 and not data["quantized_4bit"] else j
            assert data["quantized_4bit"] == (slot==3)
            z[i,slot] = data["stage2_end_to_end_qlora"]["3_to_1"][method]["wikitext2_ppl"]
            if i==2 or slot==4:
                z[3,slot] = data["teacher_full_softmax_0_to_1"]["wikitext2_ppl"]
    z[0,4] = m2_32["gla"]["stage2_distilled"]["3_to_1"]["wikitext2_ppl"]
    z[1,4] = m2_32["gdn_refl"]["stage2_distilled"]["3_to_1"]["wikitext2_ppl"]
    z[2,4] = m2_32["cda_small"]["stage2_distilled"]["3_to_1"]["wikitext2_ppl"]
    z[3,4] = m2_32["cda_small"]["teacher_bf16"]["wikitext2_ppl"]
    c.axvspan(2.5,3.5,color="#F4EEE4",zorder=-3)
    for i,(label,color,marker,dx) in enumerate([("GLA",GOLD,"^",-.22),("GDN",ORANGE,"s",0),
                                               ("CDA",BLUE,"o",.22),("Teacher",INK,"*",0)]):
        c.scatter(np.arange(5)+dx,z[i],s=26 if i==3 else 15,marker=marker,
                  color=color,label=label,lw=.55)
    c.set(xticks=np.arange(5),xticklabels=slots,xlim=(-.58,4.58),ylim=(4,17),yticks=[5,10,15],
          ylabel="WikiText-2 PPL")
    key(fig,c,n=2)
    return finish(fig,"fig_systems_and_conversion")

def decode(ax, pairs, names, ylim):
    x = np.arange(len(pairs))
    g, c = np.array(pairs).T/1000
    ax.bar(x-.18,g,width=.36,color=ORANGE,label="GDN")
    ax.bar(x+.18,c,width=.36,color=BLUE,label="CDA")
    for pos,ref,val in zip(x,g,c):
        ax.text(pos,max(ref,val)+.025*ylim,f"{val/ref:.1%}",ha="center",va="bottom",
                fontsize=6.2,color=BLUE)
    ax.set(xticks=x,xticklabels=names,ylim=(0,ylim),ylabel="Thousands of tok/s")

def fig6():
    log = load("hybrid_7b_32b_results")
    fig,(a,b,c) = panels([(31,110),(171,112),(319,108)],
                          ["a  L4 decode", "b  Near-collinear keys", "c  Stage 1, NF4"],
                          base=43, height=91)
    raw = log["exp_c1_triton_8b_32b_kernels"]
    assert "L4" in raw["device_name"]
    g = raw["geometries"]
    pairs = []
    for batch in (16,64):
        for geom in ("8B_Geometry_H32_D4096","32B_Geometry_H40_D5120"):
            v = g[geom][f"decode_B{batch}"]
            pairs.append((v["gdn_tok_s"],v["fcm_tok_s"]))
    decode(a,pairs,["8B\nB16","32B\nB16","8B\nB64","32B\nB64"],730)
    key(fig,a,n=2)
    runs = [log[f"exp_{k}_foundation_model"] for k in ("7b_8b","30b_32b")]
    assert all(v["quantized_4bit_base"] for v in runs)
    for f,col,lab,off in [("content_keys_pre_rope",GREY,"Pre-RoPE",-.20),("post_rope_keys",GREEN,"Post-RoPE",.20)]:
        d = [v["collinearity_audit"][f] for v in runs]
        assert all(v["total_consecutive_key_pairs"]==65280 for v in d)
        y = [v["frac_below_fitting_tau_pct"] for v in d]
        b.bar(np.arange(2)+off,y,.39,color=col,label=lab)
        for j,v in enumerate(y):
            b.text(j+off,v+.06,f"{v:.2f}",fontsize=6.25,color=col,va="bottom",ha="center")
    b.set(xticks=[0,1],xticklabels=["Qwen3\n8B","Qwen2.5\n32B"],ylim=(0,2.65),yticks=[0,1,2],
          ylabel=r"$\sin\theta<\tau$ (%)")
    key(fig,b,n=2)
    for k,col,m,lab,off in [("gla",GOLD,"^","GLA",-.22),("gdn",ORANGE,"s","GDN",0),
                            ("fcm",BLUE,"o","CDA",.22)]:
        y = [v["hybrid_linearization"][s][k]["val_ppl"] for v in runs for s in ("3_to_1","15_to_1")]
        c.scatter(np.arange(4)+off,y,color=col,marker=m,s=15,label=lab)
    c.set(yscale="log",xticks=np.arange(4),xticklabels=["8B\n3:1","8B\n15:1","32B\n3:1","32B\n15:1"],
          xlim=(-.6,3.6),ylim=(9,340),ylabel="WikiText-2 PPL")
    c.set_yticks([10,30,100,300],["10","30","100","300"])
    c.minorticks_off()
    key(fig,c,n=3,xpos=.858,columnspacing=.7,handlelength=1)
    return finish(fig,"fig7_foundation_8b_32b")

def fig8():
    bench = load("round2_upgrades")
    tiny = load("hardware_benchmarks")["decode_B64"]
    budget = load("budget_roofline_8b_32b")
    fig,(a,b,c) = panels([(17,113),(167,107),(319,108)],
                        ["a  Synthetic head probe", "b  Metal decode", "c  Cache-only estimate"],
                        base=41, height=103)
    probe = bench["fcm_monodromy_head_specialization"]
    assert probe["seed"]==708
    a.grid(False)
    for layer in probe["layers"]:
        i = layer["layer"]
        for h in layer["heads"]:
            j = h["head"]
            p, angle = h["complex_monodromy_frac"], h["mean_rotation_deg"]
            col = mpl.colormaps["Blues"](p/100)
            rgb = np.array(col[:3])
            Y = np.dot(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
            a.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=col,edgecolor="white",lw=.6))
            a.text(j,i,f"{p:.0f}%\n{angle:.1f}°",ha="center",va="center",fontsize=6.3,
                   color="white" if Y<.18 else "#000000")
    a.set(xlim=(-.5,3.5),ylim=(3.5,-.5),xticks=range(4),yticks=range(4),xlabel="Head",ylabel="Layer")
    a.tick_params(length=0)
    for spine in a.spines.values():
        spine.set_visible(False)
    models = ["8B_Llama3_Qwen3","32B_Qwen25_Qwen3"]
    pairs = [(tiny["gdn_decode_tok_s"],tiny["fcm_decode_tok_s"])]
    assert "metal" in tiny["kernel_backend"]
    for k in models:
        v = bench["production_8b_32b_benchmarks"][k]["decode_B16_interleaved_tok_s"]
        assert "metal" in v["backend"]
        pairs.append((v["gdn_tok_s"],v["fcm_tok_s"]))
    decode(b,pairs,["340M\nB64","8B\nB16","32B\nB16"],198)
    key(fig,b,n=2)
    sched = ["full_gqa8_0_1","hybrid_3_1_fcm","hybrid_15_1_fcm","pure_16_0_fcm"]
    for k,lab,marker,col,dx in zip(models,["8B","32B"],["o","s"],[GREEN,BLUE],[-.18,.18]):
        vals = budget[k]["max_concurrent_128k_seqs_on_1xH100_80GB"]
        for i,s in enumerate(sched):
            v = vals[s]
            if v==0:
                # No fake positive observation on the logarithmic axis.
                c.text(i+dx,.55,"0",ha="center",va="center",color=col)
                continue
            c.scatter([i+dx],[v],marker=marker,color=col,s=13,
                      label=lab if i==1 else "_nolegend_")
            c.text(i+dx,v*1.45,str(v),ha="center",va="bottom",fontsize=6.15,color=col)
    c.set(yscale="log",xticks=range(4),xticklabels=["GQA","3:1","15:1","CDA"],
          xlim=(-.5,3.50),ylim=(.33,7400),ylabel="128K sequences")
    c.set_yticks([1,10,100,1000],["1","10","100","1000"])
    c.minorticks_off()
    key(fig,c,n=2)
    return finish(fig,"fig6_monodromy_and_scale")

def fig9():
    m1 = h100("m1_h100_pretrain")["all_evaluated_h100_checkpoints"]
    m2 = h100("m2_h100_foundation")
    m3 = h100("m3_h100_roofline")["part3_32b_2k_to_128k_scaling"]
    fig,(a,b,c) = panels([(32,110),(175,108),(316,110)],
                         ["a  350M zero-shot code", "b  32B 128K peak HBM", "c  4-shot GSM8K (BF16)"],
                         base=60, height=94)

    # Panel a: 350M Pure-Web at full 2,500 steps (81.92M tokens) — Web PPL vs Zero-Shot Python Code PPL
    arms_350 = [
        ("gla","GLA"), ("deltaproduct2","DP2"), ("gdn","GDN"),
        ("kda","KDA"), ("cda_small","CDA\nSm"), ("cda_mup","CDA\nmuP"),
        ("cda_sel","CDA\nSel"), ("attn","Attn"),
    ]
    xa = np.arange(len(arms_350))
    py_vals = [m1[f"pure_web|350M|{k}"]["2500"]["python_code_val_ppl"] for k,_ in arms_350]
    web_vals = [m1[f"pure_web|350M|{k}"]["2500"]["fineweb_val_ppl"] for k,_ in arms_350]
    a.bar(xa-.17, web_vals, width=.33, color="#CBD6E2", label="FineWeb-Edu")
    a.bar(xa+.17, py_vals, width=.33, color=BLUE, label="Python (0-shot)")
    a.text(6+.17, py_vals[6]+6, f"{py_vals[6]:.1f}", ha="center", va="bottom", fontsize=5.8, color=BLUE, fontweight="bold")
    a.set(xticks=xa, xticklabels=[lab for _,lab in arms_350], ylim=(0,350), yticks=[0,100,200,300],
          ylabel="Perplexity (82M tok)")
    a.tick_params(axis="x", labelsize=5.3)
    key(fig,a,n=2)

    # Panel b: 32B-width H100 six-input F+B peak HBM scaling 4K -> 128K
    ctx_list = [4096, 16384, 32768, 65536, 131072]
    ctx_labs = ["4K","16K","32K","64K","128K"]
    xb = np.arange(len(ctx_list))
    for k_op, lab, col, fmt, lw in [
        ("wy_2c_c64","CDA WY",ROSE,"--^",1.15),
        ("schur_1c_c64","CDA Schur",PURPLE,"-.s",1.15),
        ("gdn_c64","GDN",ORANGE,"-d",1.25),
        ("schur_1c_ckpt8_c64","Schur Ckpt-8",BLUE,"-o",1.75),
    ]:
        xs, ys = [], []
        for idx_c, nl in enumerate(ctx_list):
            rec = m3[f"N={nl}"][k_op]
            if rec.get("status") == "ok":
                xs.append(idx_c)
                ys.append(rec["peak_gib"])
        b.plot(xs, ys, fmt, color=col, lw=lw, label=lab, ms=3.2)
    b.axhline(80, color=GREY, lw=.75, ls=":")
    b.text(4, 19.47+3.0, "19.5G", ha="center", va="bottom", fontsize=6.0, color=BLUE, fontweight="bold")
    b.set(xticks=xb, xticklabels=ctx_labs, ylim=(0,86), yticks=[0,20,40,60,80],
          xlabel="Context length", ylabel="Peak HBM (GiB)")
    key(fig,b,n=2)

    # Panel c: Full 1,319-problem 4-shot GSM8K on Qwen2.5-7B & Qwen3-8B-Base (3:1 BF16) + 32B 300-item
    r7 = {r["kind"]: r["stage2_distilled"]["3_to_1"]["gsm8k_4shot"]["strict_exact_match"]
          for r in m2["runs_7b_8b"] if "2.5-7B" in r["model_id"]}
    r8 = {r["kind"]: r["stage2_distilled"]["3_to_1"]["gsm8k_4shot"]["strict_exact_match"]
          for r in m2["runs_7b_8b"] if "3-8B" in r["model_id"]}
    r32 = {r["kind"]: r["stage2_distilled"]["3_to_1"]["gsm8k_4shot"]["strict_exact_match"]
           for r in m2["runs_32b_bf16"]}
    xc = np.arange(3)
    for k_m, lab, col, dx in [
        ("gla","GLA",GOLD,-.28), ("gdn_psd","GDN-PSD",ORANGE,-.14),
        ("gdn_refl","GDN-Refl",GREEN,.00), ("cda_small","CDA-Sm",PURPLE,.14),
        ("cda_mup","CDA-muP",BLUE,.28),
    ]:
        recs = [r7[k_m], r8[k_m], r32[k_m]]
        for gi, rc in enumerate(recs):
            v = rc["mean"]
            c.bar(gi+dx, v, width=.13, color=col, label=lab if gi==0 else "_nolegend_")
            c.errorbar([gi+dx], [v], yerr=[[v-rc["ci95_low"]], [rc["ci95_high"]-v]],
                       fmt="none", ecolor=INK, elinewidth=.65, capsize=1.3)
    c.set(xticks=xc, xticklabels=["Q2.5-7B\n(1,319)", "Q3-8B\n(1,319)", "Q2.5-32B\n(300)"],
          ylim=(0,27), yticks=[0,10,20], ylabel="4-shot GSM8K (%)")
    key(fig,c,n=3,columnspacing=.55,handlelength=.9)
    return finish(fig,"fig9_h100_scaling")

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--install",action="store_true",help="also update both paper figure directories")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    pdfs = [draw() for draw in (fig2,fig3,fig4,fig5,fig6,fig8,fig9)]
    if args.install:
        for tree in ["arxiv_paper","paper"]:
            for pdf in pdfs:
                shutil.copyfile(pdf,ROOT/tree/"figures"/pdf.name)

if __name__=="__main__":
    main()

