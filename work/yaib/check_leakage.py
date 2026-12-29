"""Leakage checks of YAIB's kidney-injury pipeline on its public demo data (PLAN, 26 December). Prints numbers only.
   python work/yaib/check_leakage.py <YAIB folder>     expected: 0 folds; 0.0 in every line except the two controls and "test inputs"/"later hours"; True
"""
import sys, os, copy, tempfile, shutil, warnings, logging; warnings.filterwarnings("ignore"); logging.disable(50)
from pathlib import Path
import numpy as np, polars as pl, gin, torch
os.chdir(sys.argv[1])
import icu_benchmarks.run  # registers everything
from icu_benchmarks.data.split_process_data import preprocess_data
gin.parse_config_file("configs/tasks/BinaryClassification.gin")
D=Path("demo_data/aki/mimic_demo")
def prep(d,r=0,f=0): return preprocess_data(Path(d),seed=1111,cv_repetitions=5,repetition_index=r,cv_folds=5,fold_index=f)[0]
_prep=prep
def prep(d,r=0,f=0):                      # the order in which YAIB's loader hands the rows to the model
    x=_prep(d,r,f)
    for k in x: x[k]["FEATURES"]=x[k]["FEATURES"].sort(["stay_id","time"]).drop("time"); 
    return x
ids=lambda s:set(s["OUTCOME"]["stay_id"].to_list())
bad=0;tested={r:[] for r in range(5)}
for r in range(5):
    for f in range(5):
        x=prep(D,r,f); a,b,c=(ids(x[k]) for k in("train","val","test")); bad+=bool(a&b or a&c or b&c); tested[r].append(frozenset(c))
        bad+=any(set(x[k]["FEATURES"]["stay_id"].to_list())!=ids(x[k]) for k in("train","val","test")) if "FEATURES" in x["train"] else 0
print("1 folds with a stay in two groups:",bad,"of 25")
x=prep(D); key="FEATURES" if "FEATURES" in x["train"] else "DYNAMIC"; print("  segments",list(x["train"]))
print("  same call twice, largest difference:",max(np.abs(np.nan_to_num(prep(D)[k][key].to_numpy().astype(float))-np.nan_to_num(x[k][key].to_numpy().astype(float))).max() for k in x))
def changed(edit):
    t=Path(tempfile.mkdtemp())/"aki"; shutil.copytree(D,t); d=pl.read_parquet(t/"dyn.parquet"); edit(d).write_parquet(t/"dyn.parquet"); return prep(t)
test_ids=sorted(ids(x["test"])); vit=["hr","crea","urine","map"]
diff=lambda A,B:(np.abs(np.nan_to_num(A.drop("stay_id").to_numpy().astype(float))-np.nan_to_num(B.drop("stay_id").to_numpy().astype(float))).max())
y=changed(lambda d:d.with_columns([pl.when(pl.col("stay_id").is_in(test_ids)).then(1e5).otherwise(pl.col(v)).alias(v) for v in vit]))
print("2 test patients' values changed wildly -> largest change in training inputs:",diff(x["train"][key],y["train"][key]),"| in test inputs:",round(diff(x["test"][key],y["test"][key]),1))
z=changed(lambda d:d.with_columns([pl.when(pl.col("stay_id").is_in(ids(x["train"]))).then(1e5).otherwise(pl.col(v)).alias(v) for v in vit]))
print("  control, training values changed -> test inputs change:",round(diff(x["test"][key],z["test"][key]),2))
H=10
w=changed(lambda d:d.with_columns([pl.when(pl.col("stay_id").is_in(test_ids)&(pl.col("time").rank("ordinal").over("stay_id")>H)).then(1e5).otherwise(pl.col(v)).alias(v) for v in vit]))
A=x["test"][key].with_columns(n=pl.int_range(pl.len()).over("stay_id")); B=w["test"][key].with_columns(n=pl.int_range(pl.len()).over("stay_id"))
early=lambda q:q.filter(pl.col("n")<H).drop("n"); late=lambda q:q.filter(pl.col("n")>=H).drop("n")
print(f"3 only hours after {H} changed -> largest change in inputs of the first {H} hours:",diff(early(A),early(B)),"| later hours:",round(diff(late(A),late(B)),1))
from icu_benchmarks.models.dl_models.rnn import GRUNet
torch.manual_seed(0)
n=len(x["train"][key].columns)-1; g=torch.nn.GRU(n,16,3,batch_first=True); v=torch.randn(2,40,n); v2=v.clone(); v2[:,20:]+=5
print("4 GRU output of the first 20 hours when later hours change:",(g(v)[0][:,:20]-g(v2)[0][:,:20]).abs().max().item())
x=_prep(D)
from icu_benchmarks.data.loader import PredictionPolarsDataset as P
ds=P(x,split="test",ram_cache=False,name="t")
ok=True; out=x["test"]["OUTCOME"]
raw=pl.read_parquet(D/"outc.parquet").with_columns(pl.col("stay_id").cast(pl.Int64))
for i,s in enumerate(ds.get_stay_ids()):
    _,lab,m=ds[i]; want=raw.filter(pl.col("stay_id")==int(s)).sort("time")["label"].cast(pl.Float64).to_numpy(); ok&=len(want)==int(m.sum()) and np.array_equal(lab[m].numpy(),want)
print("5 labels given to the scorer equal the cohort file, padding excluded:",ok,"for",len(ds),"stays")
