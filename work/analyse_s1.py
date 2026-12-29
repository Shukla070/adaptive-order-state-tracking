"""S1 analysis (PLAN "S1, per-layer order on modular arithmetic — result, 20 December"): registered verdicts,
then exploratory statistics and validation-curve summaries. Usage: python work/analyse_s1.py [results_dir]"""
import json, os, statistics as st, numpy as np, sys
from scipy.stats import mannwhitneyu, wilcoxon, spearmanr
R=(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")) + "/"
runs=json.load(open(R+"chomsky_mod_arith_shapes.json"))["runs"]+json.load(open(R+"chomsky_mod_arith_v2.json"))["runs"]
by={}
for r in runs: by.setdefault(r["model"],{})[r["seed"]]=r
def sc(m): return [by[m][s]["test_scaled"] for s in sorted(by[m])]
for m in ["dp1","dp2-1","dp1-2","dp2","dp4"]:
    v=sc(m); print(f"{m:6s} n{len(v):2d} median {st.median(v):.3f} mean {np.mean(v):.3f} sd {np.std(v,ddof=1):.3f} solved {sum(x>=0.9 for x in v)} fit>=0.99 {sum(by[m][s]['indist_scaled']>=0.99 for s in by[m])} sorted {[round(x,3) for x in sorted(v)]}")
a,b=sc("dp2-1"),sc("dp1-2")
print("\nREGISTERED")
print("FIRST LAYER test: MW [2,1] > [1,2] one-sided:", mannwhitneyu(a,b,alternative="greater",method="exact"))
print("medians", st.median(a), st.median(b))
print("NOT SHOWN LOWER: dp2 median - [2,1] median =", round(st.median(sc("dp2"))-st.median(a),3))
print("  [2,1] > dp1 MW one-sided:", mannwhitneyu(a,sc("dp1"),alternative="greater",method="exact"))
# exploratory
print("\nEXPLORATORY")
rng=np.random.default_rng(0)
def boot_med_diff(x,y,n=20000):
    x,y=np.array(x),np.array(y); d=[np.median(rng.choice(x,len(x)))-np.median(rng.choice(y,len(y))) for _ in range(n)]
    return np.percentile(d,[2.5,97.5])
print("median diff [2,1]-[1,2] 95% bootstrap", boot_med_diff(a,b).round(3))
print("median diff [2,1]-dp2 95% bootstrap", boot_med_diff(a,sc("dp2")).round(3))
hl=np.median([x-y for x in a for y in b]); print("Hodges-Lehmann [2,1]-[1,2]", round(hl,3))
# paired by seed (same data stream per seed)
seeds=sorted(by["dp2-1"]); pa=[by["dp2-1"][s]["test_scaled"] for s in seeds]; pb=[by["dp1-2"][s]["test_scaled"] for s in seeds]
print("paired Wilcoxon [2,1] vs [1,2] by seed (two-sided):", wilcoxon(pa,pb))
print("per-seed", [(s, round(x,3), round(y,3)) for s,x,y in zip(seeds,pa,pb)])
print("seed correlation [2,1] vs [1,2] spearman:", spearmanr(pa,pb))
s5=range(11,16)
for m1,m2 in [("dp2-1","dp2"),("dp1-2","dp2"),("dp2","dp4"),("dp2-1","dp1")]:
    x=[by[m1][s]["test_scaled"] for s in s5]; y=[by[m2][s]["test_scaled"] for s in s5]
    print(f"seeds 11-15 {m1} vs {m2}: spearman {spearmanr(x,y)[0]:.2f}")
# pooled: extra factor anywhere vs none; by total factors
print("\nby total factors per step (layer sum):")
for m,t in [("dp1",2),("dp2-1",3),("dp1-2",3),("dp2",4),("dp4",8)]:
    print(f"  {m:6s} total {t}  median {st.median(sc(m)):.3f}")
# curves: peak and decline
print("\nCURVES (validation scaled, every 2000 steps)")
for m in ["dp1","dp2-1","dp1-2","dp2","dp4"]:
    pk,fin,pkstep,late,drop=[],[],[],[],[]
    for s in sorted(by[m]):
        c=by[m][s]["curve"]; v=[x[2] for x in c]; i=int(np.argmax(v))
        pk.append(v[i]); pkstep.append(c[i][0]); fin.append(v[-1]); late.append(np.mean(v[-4:])); drop.append(v[i]-np.mean(v[-4:]))
    print(f"  {m:6s} peak median {np.median(pk):.3f}  peak step median {int(np.median(pkstep)):6d}  late4 median {np.median(late):.3f}  peak-minus-late median {np.median(drop):.3f}  peaks {[round(x,2) for x in sorted(pk)]}")
