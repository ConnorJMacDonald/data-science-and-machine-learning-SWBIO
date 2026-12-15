#!/usr/bin/env python3
"""Minimal paired Random Forest: WT vs V267M on d = mean(Mut) - mean(WT) per system (40 pairs).
Each training pair is used as +d (label 1, V267M-like) and -d (label 0); a held-out pair is
correct if f(+d) > f(-d). 10 random 80:20 splits by system (stratified by hotspot).
Runs:all blocks combined + each block left out. Outputs CSVs only (no plots).
"""
import os
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

#loads data (located in this dir) - this can be defined as elsewhere tho 
DATA_DIR, OUT_DIR = ".", "rf_paired_out"
FILES = {
    "attack": "attack_geometry_blocks.csv",
    "gyrate": "gyrate_blocks.csv",
    "rmsd":   "protein_rmsd_per_replicate.csv",
    "rmsf":   "rmsf_per_replicate.csv",
    "sasa":   "sasa_per_replicate.csv",
    "chi1":   "chi1_blocks.csv",
}
#Metadata the model needs to ignore
NON_FEATURES = ["replicate", "block", "block_start_ns", "block_end_ns", "n_frames"]
MASK = (265, 269) #drop residues 267 +/- 2
N_TREES, N_SEEDS = 500, 10 #specifies specifics 

#loads average replicates/blocks > one row per (label, system, hotspot)
blocks = []

for name, f in FILES.items():
    d = pd.read_csv(os.path.join(DATA_DIR, f)).drop(columns=NON_FEATURES, errors="ignore")
    blocks.append(d.groupby(["label", "system", "hotspot"]).mean().add_prefix(name + "__"))
df = pd.concat(blocks, axis=1)

#mask drop per-residue columns whose name ends in a residue number within MASK, if not dropped
#the model will just look at VDW of 267 and neighbouring residues and see the size difference
#as the strongest predictor, we however care about how the rest of the protein works
res = df.columns.str.extract(r"_(\d+)$")[0].astype(float)
df = df.loc[:, ~res.between(*MASK).to_numpy()]

#paired difference Mut - WT (index: system, hotspot)
D = df.xs(1, level="label") - df.xs(0, level="label")
hotspot = D.index.get_level_values("hotspot")

#runs combined + leave one block out
#creates the dictionary and loops through making a header eg leave_out_RMSD and all 
#.csvs associated with that run ie all but the RMSD.csv - loops over and does this for all
#creates the coombined first
runs = {"combined": list(D.columns)}
runs.update({f"leave_out_{b}": [c for c in D.columns if not c.startswith(b + "__")] for b in FILES})

os.makedirs(OUT_DIR, exist_ok=True)
metrics, preds, importance = [], [], []

#for each run (its name and feature list) the script starts an empty shap_rows list
for run, feats in runs.items():
    shap_rows = []
    for seed in range(N_SEEDS):
#train tets split 
        tr, te = train_test_split(D[feats], test_size=0.2, stratify=hotspot, random_state=seed)
#train on +d (V267M-like, 1) and -d (WT, 0)
        rf = RandomForestClassifier(N_TREES, random_state=seed, n_jobs=-1)
        rf.fit(pd.concat([tr, -tr]), [1] * len(tr) + [0] * len(tr))
#score held-out pairs both ways round
#This gives the probability of "V267M-like" (column 1) for each test pair in its true orientation (f_pos) and flipped (f_neg)
        f_pos, f_neg = rf.predict_proba(te)[:, 1], rf.predict_proba(-te)[:, 1]
#makes the metrics
    metrics.append({"run": run, "seed": seed, "roc_auc": roc_auc_score([1] * len(te) + [0] * len(te), np.r_[f_pos, f_neg]), "pair_acc": np.mean(f_pos > f_neg)})
#save per pair predictions        
    preds.append(te.index.to_frame(index=False).assign(run=run, seed=seed, f_pos=f_pos, f_neg=f_neg))
#SHAP for the held-out +d rows (class 1 = V267M-like)
    sv = shap.TreeExplainer(rf)(te).values[..., 1]
    shap_rows.append(pd.DataFrame(sv, index=te.index, columns=feats).assign(seed=seed))
#combine across seeds and save
    S = pd.concat(shap_rows)
    S.to_csv(os.path.join(OUT_DIR, f"shap_values_{run}.csv"))
    S = S.drop(columns="seed")
#feature importance table
    importance.append(pd.DataFrame({"run": run, "mean_abs_shap": S.abs().mean(), "mean_shap": S.mean(),
                                    "mean_diff": D[feats].mean()}).sort_values("mean_abs_shap", ascending=False))
    print(run, pd.DataFrame(metrics).query("run == @run")[["roc_auc", "pair_acc"]].mean().round(3).to_dict())
#saving outputs
m = pd.DataFrame(metrics)
m.to_csv(os.path.join(OUT_DIR, "metrics_per_seed.csv"), index=False)
m.groupby("run", sort=False)[["roc_auc", "pair_acc"]].agg(["mean", "std"]).to_csv(os.path.join(OUT_DIR, "metrics_summary.csv"))
pd.concat(preds).to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)
pd.concat(importance).rename_axis("feature").to_csv(os.path.join(OUT_DIR, "shap_importance.csv"))
D.to_csv(os.path.join(OUT_DIR, "paired_differences.csv"))
