#!/usr/bin/env python3
"""Matched-budget architecture comparison on the Chen et al. PRESENT setting.

This experiment is deliberately separate from the published-protocol
reimplementation.  It reuses exactly the same generated groups, then trains
Chen2022MultiPairCNN and InvariantMLP with one shared BCE/Adam protocol.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from present_perm.models import InvariantMLP, count_trainable_parameters
from present_perm.published_nd import (
    Chen2022MultiPairCNN,
    MatchedAuditTrainSpec,
    evaluate_all_row_permutations,
    train_binary_model_bce,
)

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--source-output", type=Path, default=Path("outputs/revision/published_nd/chen2022_present_r6_k4"))
    p.add_argument("--output", type=Path, default=Path("outputs/revision/published_nd/chen2022_present_r6_k4/matched_standard"))
    p.add_argument("--seeds", type=int, nargs="+", default=[9001,9002,9003])
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=30)
    return p.parse_args()

def resolve_device(v):
    if v=="auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(v)

def load(path):
    with np.load(path, allow_pickle=False) as d: return d["X"], d["y"]

def clean(o):
    if isinstance(o,dict): return {k:clean(v) for k,v in o.items()}
    if isinstance(o,list): return [clean(v) for v in o]
    if isinstance(o,np.generic): return o.item()
    return o

def main():
    a=parse_args(); dev=resolve_device(a.device)
    source=a.source_output if a.source_output.is_absolute() else PROJECT_ROOT/a.source_output
    out=a.output if a.output.is_absolute() else PROJECT_ROOT/a.output
    out.mkdir(parents=True, exist_ok=True)
    data=source/"data"
    needed=[data/f"{n}.npz" for n in ("train","validation","test")]
    missing=[str(p) for p in needed if not p.exists()]
    if missing: raise SystemExit("missing source data; run the published audit first: "+", ".join(missing))
    Xtr,ytr=load(needed[0]); Xv,yv=load(needed[1]); Xt,yt=load(needed[2])
    print(f"device: {dev}")
    print(f"data: train={len(ytr):,} val={len(yv):,} test={len(yt):,}")
    spec=MatchedAuditTrainSpec(epochs=a.epochs)
    rows=[]
    for seed in a.seeds:
        for name in ("chen2022_matched","invariant_matched"):
            print("="*80); print(f"model={name} seed={seed}")
            torch.manual_seed(seed)
            if name.startswith("chen"):
                model=Chen2022MultiPairCNN(k=4)
            else:
                model=InvariantMLP(k=4,block_bits=128,row_hidden_dims=(128,),row_embedding_dim=64,classifier_hidden_dims=(128,),dropout=0.0,pooling="mean")
            params=count_trainable_parameters(model); print(f"trainable parameters: {params:,}")
            model,h=train_binary_model_bce(model,Xtr,ytr,Xv,yv,seed=seed,spec=spec,device=dev)
            rd=out/f"{name}_seed{seed}"; rd.mkdir(parents=True,exist_ok=True)
            torch.save({"state_dict":model.state_dict(),"model_name":name,"seed":seed},rd/"checkpoint.pt")
            (rd/"history.json").write_text(json.dumps(h,indent=2)+"\n")
            audit=evaluate_all_row_permutations(model,Xt,yt,device=dev,batch_size=spec.evaluation_batch_size)
            (rd/"permutation_audit.json").write_text(json.dumps(clean(audit),indent=2)+"\n")
            keys=["canonical_auc","worst_auc","canonical_minus_worst_auc","auc_range","canonical_accuracy","worst_accuracy","canonical_minus_worst_accuracy","permutation_averaged_auc","permutation_averaged_accuracy","max_flip_rate_vs_canonical","mean_flip_rate_vs_canonical","mean_per_sample_probability_range","p95_per_sample_probability_range","max_per_sample_probability_range"]
            row={"model":name,"seed":seed,"trainable_parameters":params,**{k:audit[k] for k in keys}}
            rows.append(row); print(json.dumps(row,indent=2))
    with (out/"runs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    agg={}
    for name in sorted({r["model"] for r in rows}):
        rs=[r for r in rows if r["model"]==name]; agg[name]={}
        for k in rows[0]:
            if k in ("model","seed","trainable_parameters"): continue
            v=np.array([float(r[k]) for r in rs]); agg[name][k+"_mean"]=float(v.mean()); agg[name][k+"_std"]=float(v.std(ddof=1)) if len(v)>1 else 0.0
    meta={"purpose":"matched architecture comparison on identical Chen-setting data","loss":"BCEWithLogitsLoss","optimizer":"Adam","learning_rate":spec.learning_rate,"weight_decay":spec.weight_decay,"epochs":spec.epochs,"batch_size":spec.batch_size,"seeds":a.seeds,"source_data":str(data)}
    (out/"aggregate.json").write_text(json.dumps(agg,indent=2)+"\n")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(f"[done] {len(rows)} runs -> {out}")
if __name__=="__main__": main()
