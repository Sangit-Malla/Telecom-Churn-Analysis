"""Reproducible Stage 3 churn analysis. Run --help for training and prediction.

The ANN is scikit-learn's feed-forward MLP, trained with Adam. No TensorFlow
installation, external download or machine-specific path is required.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

# Container CPU topology can be hidden; this avoids a harmless joblib warning.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
    roc_curve, precision_recall_curve, silhouette_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

RAW = ["gender", "SeniorCitizen", "Dependents", "tenure", "PhoneService",
       "MultipleLines", "InternetService", "Contract", "MonthlyCharges"]
NUM = ["tenure", "MonthlyCharges", "estimated_total_charges"]
CAT = ["gender", "Dependents", "PhoneService", "MultipleLines",
       "InternetService", "Contract", "tenure_group"]
SEEDS = [7, 42, 123]
RISK_ORDER = ["High", "Medium", "Low"]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def validate_raw(frame, require_target=False):
    """Reject missing fields and invalid values instead of silently training on them."""
    required = RAW + (["Churn"] if require_target else [])
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    out = frame[required].copy()
    allowed = {"gender": {"Female", "Male"}, "Dependents": {"No", "Yes"},
               "PhoneService": {"No", "Yes"}, "MultipleLines": {"No", "Yes"},
               "InternetService": {"DSL", "Fiber optic"},
               "Contract": {"Month-to-month", "One year", "Two year"}}
    for col, values in allowed.items():
        out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        bad = set(out[col].dropna().unique()) - values
        if bad:
            raise ValueError(f"Unexpected values in {col}: {sorted(map(str, bad))}")
    for col in ["tenure", "MonthlyCharges", "SeniorCitizen"]:
        out[col] = pd.to_numeric(out[col], errors="raise")
        if not np.isfinite(out[col].dropna()).all():
            raise ValueError(f"Non-finite values in {col}")
    if (out.tenure.dropna() < 0).any() or (out.MonthlyCharges.dropna() < 0).any():
        raise ValueError("Tenure and monthly charges must be non-negative")
    if not set(out.SeniorCitizen.dropna().unique()).issubset({0, 1}):
        raise ValueError("SeniorCitizen must be 0 or 1")
    if require_target:
        out["Churn"] = out["Churn"].map(lambda x: x.strip() if isinstance(x, str) else x)
        y = out.Churn.map({"No": 0, "Yes": 1, 0: 0, 1: 1})
        if y.isna().any() or y.nunique() != 2:
            raise ValueError("Training target must contain both No/Yes (or 0/1), with no missing labels")
        out["Churn"] = y.astype(int)
    return out


def feature_frame(raw):
    """Stateless transformations; estimated charges are a proxy, not billing history."""
    x = raw[RAW].copy()
    x["estimated_total_charges"] = x.tenure * x.MonthlyCharges
    x["tenure_group"] = pd.cut(x.tenure, [-1, 12, 24, 48, np.inf],
        labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"]).astype(object)
    return x


def preprocessor(scaling):
    scaler = StandardScaler() if scaling == "standard" else MinMaxScaler()
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("scale", scaler)]), NUM),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
        ("binary", SimpleImputer(strategy="most_frequent"), ["SeniorCitizen"])
    ], verbose_feature_names_out=False)


def group_ids(x):
    return pd.util.hash_pandas_object(x[RAW], index=False).to_numpy()


def grouped_holdout(x, y, groups, seed):
    return next(StratifiedGroupKFold(n_splits=5, shuffle=True,
        random_state=seed).split(x, y, groups))


def train_member(x, y, xv, yv, layers, alpha, seed, max_epochs, patience=18):
    """One partial_fit = one epoch; restore the checkpoint with best validation loss."""
    net = MLPClassifier(hidden_layer_sizes=tuple(layers), activation="relu",
        solver="adam", alpha=alpha, batch_size=min(128, len(y)),
        learning_rate_init=0.001, max_iter=1, shuffle=True,
        random_state=seed, early_stopping=False)
    best, checkpoint, best_epoch, stale = np.inf, None, 0, 0
    rows = []
    for epoch in range(1, max_epochs + 1):
        net.partial_fit(x, y, classes=np.array([0, 1]))
        tp, vp = net.predict_proba(x)[:, 1], net.predict_proba(xv)[:, 1]
        tl, vl = log_loss(y, tp, labels=[0, 1]), log_loss(yv, vp, labels=[0, 1])
        rows.append({"epoch": epoch, "train_log_loss": tl, "validation_log_loss": vl})
        if vl < best - 0.0001:
            best, checkpoint, best_epoch, stale = vl, copy.deepcopy(net), epoch, 0
        else:
            stale += 1
        if stale >= patience:
            break
    return checkpoint, {"seed": seed, "best_epoch": best_epoch,
        "epochs_run": len(rows), "best_validation_log_loss": best}, rows


def ensemble_train(x, y, xv, yv, config, max_epochs):
    pre = preprocessor(config["scaling"])
    xt, vt = pre.fit_transform(feature_frame(x)), pre.transform(feature_frame(xv))
    nets, logs, histories = [], [], []
    for seed in SEEDS:
        net, log, history = train_member(xt, y, vt, yv, config["layers"],
            config["alpha"], seed, max_epochs)
        nets.append(net); logs.append(log); histories.append(history)
    bundle = {"preprocessor": pre, "models": nets, "config": config,
              "member_training": logs, "input_features": list(pre.get_feature_names_out())}
    return bundle, histories


def probabilities(bundle, raw):
    xt = bundle["preprocessor"].transform(feature_frame(raw))
    return np.mean([m.predict_proba(xt)[:, 1] for m in bundle["models"]], axis=0)


def metrics(y, prob, cutoff):
    pred = (prob >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"cutoff": float(cutoff), "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "log_loss": float(log_loss(y, prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y, prob)),
        "flagged": int(pred.sum()), "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp)}


def choose_cutoff(y, p):
    rows = [metrics(y, p, t) for t in np.arange(0.10, 0.801, 0.01)]
    # A deterministic tie-break prefers precision, then the larger cutoff.
    return max(rows, key=lambda m: (m["f1"], m["precision"], m["cutoff"])), pd.DataFrame(rows)


def risk_tiers(p, boundaries):
    return np.where(p >= boundaries[1], "High", np.where(p >= boundaries[0], "Medium", "Low"))


def bootstrap_intervals(y, p, groups, cutoff, draws=1000):
    """Profile-group bootstrap retains both outcomes for conflicting profiles."""
    rng = np.random.default_rng(2026)
    unique = np.unique(groups)
    positions = {g: np.flatnonzero(groups == g) for g in unique}
    rows = []
    for _ in range(draws):
        idx = np.concatenate([positions[g] for g in rng.choice(unique, len(unique), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        m = metrics(y[idx], p[idx], cutoff)
        rows.append([m[k] for k in ["roc_auc", "average_precision", "recall", "precision", "f1", "accuracy"]])
    arr = np.asarray(rows)
    return {k: [float(v) for v in np.quantile(arr[:, i], [0.025, 0.975])]
            for i, k in enumerate(["roc_auc", "average_precision", "recall", "precision", "f1", "accuracy"])}


def raw_permutation(bundle, raw, y, repeats=20):
    """Permute raw attributes, recomputing dependent engineered features each time."""
    rng = np.random.default_rng(2026)
    base = roc_auc_score(y, probabilities(bundle, raw))
    rows = []
    for col in RAW:
        drops = []
        for _ in range(repeats):
            shuffled = raw.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            drops.append(base - roc_auc_score(y, probabilities(bundle, shuffled)))
        rows.append({"attribute": col, "auc_drop_mean": float(np.mean(drops)),
            "auc_drop_sd": float(np.std(drops, ddof=1)), "repeats": repeats})
    return pd.DataFrame(rows).sort_values("auc_drop_mean", ascending=False)


def subgroup_rates(raw, y):
    d = raw.copy(); d["Churn"] = y
    d["Tenure band"] = pd.cut(d.tenure, [-1, 12, 24, 48, np.inf],
        labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"])
    d["Monthly charge band"] = pd.cut(d.MonthlyCharges, [-np.inf, 40, 80, np.inf],
        labels=["Up to 40", "Over 40 to 80", "Over 80"])
    rows = []
    for col in ["Tenure band", "Monthly charge band", "Contract", "InternetService",
                "SeniorCitizen", "Dependents", "gender"]:
        for label, g in d.groupby(col, observed=True, dropna=False):
            n, events = len(g), int(g.Churn.sum())
            phat, z = events / n, 1.96
            centre = (phat + z*z/(2*n)) / (1+z*z/n)
            half = z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/(1+z*z/n)
            rows.append({"attribute": col, "group": str(label), "customers": n,
                "churners": events, "churn_rate": phat, "wilson_low": centre-half,
                "wilson_high": centre+half})
    return pd.DataFrame(rows)


def descriptive_clustering(xtrain, xtest, ytest, directory):
    features = ["tenure", "MonthlyCharges"]
    scaler = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    train, test = scaler.fit_transform(xtrain[features]), scaler.transform(xtest[features])
    options = []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(train)
        options.append({"k": k, "inertia": float(model.inertia_),
            "silhouette": float(silhouette_score(train, model.labels_, sample_size=min(2000, len(train)), random_state=42))})
    selection = pd.DataFrame(options)
    k = int(selection.loc[selection.silhouette.idxmax(), "k"])
    model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(train)
    centres = scaler.named_steps["scale"].inverse_transform(model.cluster_centers_)
    names = {}
    for i, c in enumerate(centres):
        names[i] = ("Longer" if c[0] >= xtrain.tenure.mean() else "Shorter") + \
            " tenure / " + ("higher" if c[1] >= xtrain.MonthlyCharges.mean() else "lower") + " charges"
    d = xtest.copy(); d["Churn"] = ytest; d["Cluster"] = model.predict(test)
    d["Segment"] = d.Cluster.map(names)
    profile = d.groupby(["Cluster", "Segment"]).agg(customers=("Churn", "size"),
        churners=("Churn", "sum"), churn_rate=("Churn", "mean"),
        avg_tenure=("tenure", "mean"), avg_monthly_charge=("MonthlyCharges", "mean")).reset_index()
    selection.to_csv(directory/"cluster_selection.csv", index=False)
    profile.to_csv(directory/"cluster_test_profile.csv", index=False)
    joblib.dump({"scaler": scaler, "model": model, "labels": names}, directory/"customer_clusters.joblib")
    return selection, profile, d, k


def save_figures(out, bundle, history, ytest, ptest, selected, sweep, importance,
                 risk, selection, clusters, cluster_data, groups, xtest):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                        "axes.spines.right": False, "figure.dpi": 140})
    navy, teal, coral = "#203852", "#007f82", "#d26742"
    def save(fig, name):
        fig.tight_layout(); fig.savefig(out/name, dpi=180, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    for i, hist in enumerate(history):
        h = pd.DataFrame(hist)
        ax.plot(h.epoch, h.validation_log_loss, label=f"Validation, seed {SEEDS[i]}")
    h = pd.DataFrame(history[1]); ax.plot(h.epoch, h.train_log_loss, "--", color="gray", label="Training, seed 42")
    ax.set(xlabel="Epoch", ylabel="Binary log loss", title="Learning curves and early stopping")
    ax.legend(fontsize=8);save(fig,"01_learning_curves.png")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    cm = confusion_matrix(ytest, ptest >= selected)
    axes[0].imshow(cm, cmap="Blues")
    for (i,j),v in np.ndenumerate(cm): axes[0].text(j,i,str(v),ha="center",va="center",color="white" if v>cm.max()/2 else navy,fontsize=14)
    axes[0].set(xticks=[0,1],yticks=[0,1],xticklabels=["Stay","Churn"],yticklabels=["Stay","Churn"],xlabel="Predicted",ylabel="Observed",title=f"Confusion matrix (cutoff {selected:.2f})")
    fpr,tpr,_ = roc_curve(ytest,ptest);axes[1].plot(fpr,tpr,color=teal,label=f"AUC {roc_auc_score(ytest,ptest):.3f}")
    axes[1].plot([0,1],[0,1],"--",color="gray");axes[1].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC curve");axes[1].legend()
    pr,re,_=precision_recall_curve(ytest,ptest);axes[2].plot(re,pr,color=coral,label=f"AP {average_precision_score(ytest,ptest):.3f}")
    axes[2].axhline(np.mean(ytest),ls="--",color="gray",label="Churn prevalence")
    axes[2].set(xlabel="Recall",ylabel="Precision",title="Precision–recall curve");axes[2].legend(fontsize=8)
    save(fig,"02_test_performance.png")
    fig,ax=plt.subplots(figsize=(8.2,3.6))
    for col in ["precision","recall","f1","accuracy"]: ax.plot(sweep.cutoff,sweep[col],label=col.capitalize())
    ax.axvline(selected,color="black",ls="--",lw=1,label=f"Selected {selected:.2f}")
    ax.set(xlabel="Decision cutoff",ylabel="Validation score",ylim=(0,1),title="Cutoff selected on validation data only");ax.legend(ncol=3,fontsize=8)
    save(fig,"03_validation_cutoff.png")
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.6))
    rr=risk.set_index("risk_tier").loc[RISK_ORDER]
    axes[0].bar(rr.index,rr.churn_rate*100,color=[coral,"#d4aa48",teal]);axes[0].axhline(np.mean(ytest)*100,color=navy,ls="--",label="Test average")
    axes[0].set(ylabel="Observed churn (%)",title="ANN risk bands on held-out profiles");axes[0].legend(fontsize=8)
    idx=np.arange(3);axes[1].bar(idx-.17,rr.customers/len(ytest)*100,.34,label="Customers",color=navy)
    axes[1].bar(idx+.17,rr.churners/np.sum(ytest)*100,.34,label="Churners",color=coral)
    axes[1].set(xticks=idx,xticklabels=RISK_ORDER,ylabel="Share (%)",title="Workload versus churn concentration");axes[1].legend(fontsize=8)
    save(fig,"04_ann_risk_bands.png")
    fig,ax=plt.subplots(figsize=(8.6,4.2));q=importance.iloc[::-1]
    ax.barh(q.attribute,q.auc_drop_mean,xerr=q.auc_drop_sd,color=teal,capsize=3)
    ax.axvline(0,color=navy,lw=1);ax.set(xlabel="Drop in test ROC-AUC (mean ± permutation SD)",title="Importance of raw attributes to the fitted ANN")
    save(fig,"05_raw_attribute_importance.png")
    dd=xtest.copy();dd["Churn"]=ytest
    dd["Tenure"]=pd.cut(dd.tenure,[-1,12,24,48,np.inf],labels=["0–12","13–24","25–48","49+"])
    dd["Charges"]=pd.cut(dd.MonthlyCharges,[-np.inf,40,80,np.inf],labels=["≤40","40–80",">80"])
    rate=dd.pivot_table(index="Tenure",columns="Charges",values="Churn",aggfunc="mean",observed=False)
    counts=dd.pivot_table(index="Tenure",columns="Charges",values="Churn",aggfunc="count",observed=False)
    fig,ax=plt.subplots(figsize=(7.8,3.8));im=ax.imshow(rate.to_numpy()*100,cmap="YlOrRd",vmin=0,vmax=100,aspect="auto")
    for (i,j),val in np.ndenumerate(rate.to_numpy()):ax.text(j,i,f"{val:.0%}\n(n={counts.iloc[i,j]})",ha="center",va="center",color="black")
    ax.set(xticks=range(3),xticklabels=rate.columns,yticks=range(4),yticklabels=rate.index,xlabel="Monthly charge (dataset units)",ylabel="Tenure (months)",title="Observed test churn: tenure and charges together")
    fig.colorbar(im,ax=ax,label="Churn (%)");save(fig,"06_tenure_charge_heatmap.png")
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.8))
    axes[0].plot(selection.k,selection.silhouette,"o-",color=teal);axes[0].set(xlabel="k",ylabel="Training silhouette (sample)",title="K-Means selection uses training inputs")
    axes[1].barh(clusters.Segment,clusters.churn_rate*100,color=navy)
    axes[1].set(xlabel="Observed test churn (%)",title="Descriptive customer segments");axes[1].tick_params(axis="y",labelsize=7)
    save(fig,"07_customer_clusters.png")
    # Calibration is diagnostic; no post-test adjustment or probability recalibration.
    from sklearn.calibration import calibration_curve
    obs,pred=calibration_curve(ytest,ptest,n_bins=8,strategy="quantile")
    fig,ax=plt.subplots(figsize=(6.3,3.5));ax.plot(pred,obs,"o-",color=teal,label="ANN")
    ax.plot([0,1],[0,1],"--",color="gray",label="Ideal")
    ax.set(xlabel="Mean predicted churn probability",ylabel="Observed churn rate",title="Calibration on the untouched test partition");ax.legend()
    save(fig,"08_calibration.png")
    layers=[len(bundle["input_features"])]+list(bundle["config"]["layers"])+[1]
    fig,ax=plt.subplots(figsize=(9.0,2.5));ax.axis("off")
    labels=[f"Input\n{layers[0]} features"]+[f"Hidden {i+1}\n{n} ReLU units" for i,n in enumerate(layers[1:-1])]+["Output\n1 sigmoid unit"]
    xs=np.linspace(.11,.89,len(labels))
    for i,(xx,label) in enumerate(zip(xs,labels)):
        ax.text(xx,.55,label,ha="center",va="center",transform=ax.transAxes,bbox=dict(boxstyle="round,pad=.7",fc="#edf3f7",ec=navy),fontsize=11)
        if i:ax.annotate("",xy=(xx-.08,.55),xytext=(xs[i-1]+.08,.55),xycoords="axes fraction",arrowprops=dict(arrowstyle="->",color=teal,lw=2))
    ax.text(.5,.05,"Three independently initialised networks; mean probability is the ensemble output",ha="center",transform=ax.transAxes,fontsize=9)
    save(fig,"09_architecture.png")


def run(args):
    started=time.time();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    figures=out/"figures";figures.mkdir(exist_ok=True)
    source=Path(args.data).resolve()
    original=pd.read_csv(source)
    raw=validate_raw(original,require_target=True)
    removed=int(raw.duplicated().sum())
    clean=raw.drop_duplicates().reset_index(drop=True)
    x,y=clean[RAW],clean.Churn.to_numpy();groups=group_ids(x)
    dev,test=grouped_holdout(x,y,groups,42)
    fit_rel,val_rel=grouped_holdout(x.iloc[dev],y[dev],groups[dev],43)
    fit,val=dev[fit_rel],dev[val_rel]
    for a,b in [(fit,val),(fit,test),(val,test)]:
        assert not np.intersect1d(groups[a],groups[b]).size, "Profile leakage between partitions"
    xfit,xval,xtest=x.iloc[fit],x.iloc[val],x.iloc[test]
    audit={"source_file":source.name,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
        "raw_rows":len(raw),"exact_duplicate_rows_removed":removed,"clean_rows":len(clean),
        "missing_raw_cells":int(raw.isna().sum().sum()),"unique_input_profiles":int(len(np.unique(groups))),
        "conflicting_profiles":int(pd.DataFrame({"group":groups,"y":y}).groupby("group").y.nunique().eq(2).sum()),
        "churners":int(y.sum()),"churn_rate":float(y.mean()),
        "fit_rows":len(fit),"validation_rows":len(val),"test_rows":len(test),
        "cross_partition_shared_profiles":0,"split_seed":42,"inner_split_seed":43}
    write_json(out/"data_audit.json",audit)
    split=np.full(len(clean),"fit",dtype=object);split[val]="validation";split[test]="test"
    pd.DataFrame({"clean_row_id":np.arange(len(clean)),"profile_hash":groups.astype(str),"partition":split,"Churn":y}).to_csv(out/"split_manifest.csv",index=False)
    print(f"DATA: {len(raw)} source rows; {len(clean)} unique full records; splits {len(fit)}/{len(val)}/{len(test)}",flush=True)
    candidates=[];best_bundle=None;best_loss=np.inf;best_history=None
    for scaling in ["standard","minmax"]:
        for layers in [(16,), (32,16)]:
            for alpha in [0.001,0.01]:
                config={"scaling":scaling,"layers":list(layers),"alpha":alpha}
                bundle,history=ensemble_train(xfit,y[fit],xval,y[val],config,args.max_epochs)
                p=probabilities(bundle,xval)
                score=metrics(y[val],p,0.5)
                candidates.append({**config,"validation_log_loss":score["log_loss"],
                    "validation_auc":score["roc_auc"],"validation_ap":score["average_precision"],
                    "best_epochs":[r["best_epoch"] for r in bundle["member_training"]]})
                print(f"CANDIDATE {config}: validation loss {score['log_loss']:.5f}, AUC {score['roc_auc']:.4f}",flush=True)
                if score["log_loss"]<best_loss:
                    best_bundle,best_loss,best_history=bundle,score["log_loss"],history
    bundle=best_bundle
    selected,sweep=choose_cutoff(y[val],probabilities(bundle,xval))
    cutoff=selected["cutoff"]
    boundaries=[float(z) for z in np.quantile(probabilities(bundle,xval),[.50,.80])]
    bundle.update({"cutoff":cutoff,"risk_boundaries":boundaries,"raw_columns":RAW,
        "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__},
        "target":{"0":"No churn","1":"Churn"},"max_epochs":args.max_epochs})
    write_json(out/"candidate_comparison.json",candidates)
    pd.DataFrame(candidates).to_csv(out/"candidate_comparison.csv",index=False)
    sweep.to_csv(out/"validation_thresholds.csv",index=False)
    for i,h in enumerate(best_history):pd.DataFrame(h).to_csv(out/f"training_history_seed_{SEEDS[i]}.csv",index=False)
    # All model selection, checkpointing and cutoff decisions are complete before test scoring.
    ptest=probabilities(bundle,xtest)
    test_selected=metrics(y[test],ptest,cutoff);test_default=metrics(y[test],ptest,.5)
    ci=bootstrap_intervals(y[test],ptest,groups[test],cutoff,draws=args.bootstrap)
    lrpre=preprocessor("standard")
    lr=LogisticRegression(max_iter=2000,random_state=42).fit(lrpre.fit_transform(feature_frame(xfit)),y[fit])
    lrval=lr.predict_proba(lrpre.transform(feature_frame(xval)))[:,1]
    lrsel,_=choose_cutoff(y[val],lrval)
    lrp=lr.predict_proba(lrpre.transform(feature_frame(xtest)))[:,1]
    baseline=metrics(y[test],np.full(len(test),y[fit].mean()),.5)
    comparisons=pd.DataFrame([
        {"model":"ANN ensemble, selected cutoff",**test_selected},
        {"model":"ANN ensemble, cutoff 0.50",**test_default},
        {"model":"Logistic regression, selected cutoff",**metrics(y[test],lrp,lrsel["cutoff"])},
        {"model":"Logistic regression, cutoff 0.50",**metrics(y[test],lrp,.5)},
        {"model":"Constant training prevalence",**baseline}])
    comparisons.to_csv(out/"test_metrics.csv",index=False)
    cvrows=[]
    for fold,(itr,ite) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=314).split(x.iloc[dev],y[dev],groups[dev]),1):
        tr,te=dev[itr],dev[ite]
        inner,stop=grouped_holdout(x.iloc[tr],y[tr],groups[tr],500+fold)
        fi,va=tr[inner],tr[stop]
        cb,_=ensemble_train(x.iloc[fi],y[fi],x.iloc[va],y[va],bundle["config"],args.max_epochs)
        cs,_=choose_cutoff(y[va],probabilities(cb,x.iloc[va]))
        cm=metrics(y[te],probabilities(cb,x.iloc[te]),cs["cutoff"])
        cvrows.append({"fold":fold,"fit_rows":len(fi),"stopping_rows":len(va),"scored_rows":len(te),**cm})
        print(f"DEVELOPMENT CV {fold}/5: AUC {cm['roc_auc']:.4f}",flush=True)
    cv=pd.DataFrame(cvrows);cv.to_csv(out/"development_cv.csv",index=False)
    member_scores=[]
    xt=bundle["preprocessor"].transform(feature_frame(xtest))
    for net,seed in zip(bundle["models"],SEEDS):member_scores.append({"seed":seed,**metrics(y[test],net.predict_proba(xt)[:,1],cutoff)})
    pd.DataFrame(member_scores).to_csv(out/"seed_sensitivity.csv",index=False)
    importance=raw_permutation(bundle,xtest,y[test]);importance.to_csv(out/"raw_attribute_importance.csv",index=False)
    predictions=xtest.copy();predictions.insert(0,"clean_row_id",test)
    predictions["actual_churn"]=y[test];predictions["churn_probability"]=ptest
    predictions["predicted_churn"]=(ptest>=cutoff).astype(int)
    predictions["risk_tier"]=risk_tiers(ptest,boundaries)
    predictions.to_csv(out/"test_customer_predictions.csv",index=False)
    risk=predictions.groupby("risk_tier").agg(customers=("actual_churn","size"),
        churners=("actual_churn","sum"),churn_rate=("actual_churn","mean"),
        average_probability=("churn_probability","mean"),avg_tenure=("tenure","mean"),
        avg_monthly_charge=("MonthlyCharges","mean")).reindex(RISK_ORDER).reset_index()
    risk.to_csv(out/"risk_tier_profile.csv",index=False)
    rates=subgroup_rates(xtest,y[test]);rates.to_csv(out/"test_subgroup_churn_rates.csv",index=False)
    selection,clusters,cluster_data,k=descriptive_clustering(xfit,xtest,y[test],out)
    save_figures(figures,bundle,best_history,y[test],ptest,cutoff,sweep,importance,
        risk,selection,clusters,cluster_data,groups[test],xtest)
    bundle["audit"]=audit
    modelpath=out/"trained_ann.joblib";joblib.dump(bundle,modelpath,compress=3)
    restored=joblib.load(modelpath)
    np.testing.assert_allclose(probabilities(restored,xtest),ptest,rtol=0,atol=1e-12)
    architecture={"input_units":len(bundle["input_features"]),"feature_names":bundle["input_features"],
        "hidden_layers":bundle["config"]["layers"],"hidden_activation":"ReLU","output_units":1,
        "output_activation":"logistic sigmoid","ensemble_members":len(SEEDS),"seeds":SEEDS,
        "parameters_per_network":int(sum(m.size for m in bundle["models"][0].coefs_)+sum(m.size for m in bundle["models"][0].intercepts_)),
        "optimiser":"Adam","learning_rate":0.001,"batch_size":128,"loss":"binary cross-entropy",
        "alpha":bundle["config"]["alpha"],"numeric_scaling":bundle["config"]["scaling"],
        "early_stopping":"external group-disjoint validation log loss; min delta 0.0001; patience 18; best weights restored",
        "member_training":bundle["member_training"],"cutoff":cutoff,"risk_boundaries":boundaries}
    write_json(out/"architecture.json",architecture)
    cv_summary={col:{"mean":float(cv[col].mean()),"sd":float(cv[col].std(ddof=1))} for col in ["roc_auc","average_precision","f1","recall"]}
    result={"audit":audit,"architecture":architecture,"validation_selected":selected,
        "test_selected":test_selected,"test_default":test_default,"test_intervals":ci,
        "development_cv":cv_summary,"kmeans_k":k,"versions":bundle["versions"],
        "verification":{"model_reload_predictions_equal":True,"shared_profiles_between_splits":0},
        "runtime_seconds":time.time()-started}
    write_json(out/"results_summary.json",result)
    print("FINAL TEST",json.dumps(test_selected),flush=True)
    print(f"Saved model, tables and figures to {out}; elapsed {time.time()-started:.1f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    train=sub.add_parser("train",help="Train, evaluate and export all evidence")
    train.add_argument("--data",required=True);train.add_argument("--output",default="results")
    train.add_argument("--max-epochs",type=int,default=180);train.add_argument("--bootstrap",type=int,default=1000)
    predict=sub.add_parser("predict",help="Score a CSV using the saved bundle")
    predict.add_argument("--model",required=True);predict.add_argument("--data",required=True);predict.add_argument("--output",required=True)
    args=parser.parse_args()
    if args.command=="train":
        if args.max_epochs<2 or args.bootstrap<20:parser.error("Use at least 2 epochs and 20 bootstrap draws")
        with threadpool_limits(limits=1):run(args)
    else:
        model=joblib.load(args.model)
        source=pd.read_csv(args.data);raw=validate_raw(source)
        p=probabilities(model,raw)
        result=source.copy();result["churn_probability"]=p
        result["predicted_churn"]=(p>=model["cutoff"]).astype(int)
        result["risk_tier"]=risk_tiers(p,model["risk_boundaries"])
        dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
        result.to_csv(dest,index=False);print(f"Scored {len(result)} rows -> {dest}")


if __name__=="__main__":
    main()
