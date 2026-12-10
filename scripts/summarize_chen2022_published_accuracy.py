#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=Path("outputs/revision/published_nd/chen2022_present_r6_k4")); a=p.parse_args()
out=a.output if a.output.is_absolute() else ROOT/a.output
rows=[]
for f in sorted(out.glob("chen2022_seed*/permutation_audit.json")):
    d=json.loads(f.read_text())
    c=d["permutations"][0]
    accs=np.array([float(x["accuracy"]) for x in d["permutations"]])
    rows.append((f.parent.name,float(c["accuracy"]),float(accs.min()),float(accs.max())))
if not rows: raise SystemExit("no existing chen2022 permutation_audit.json files found")
for name,can,worst,best in rows: print(f"{name}: canonical_acc={can:.6f} worst_acc={worst:.6f} best_acc={best:.6f}")
v=np.array([r[1] for r in rows]); print(f"mean canonical accuracy: {v.mean():.6f} +/- {v.std(ddof=1):.6f}")
print("paper-reported k=4, r=6 accuracy: 0.795300")
