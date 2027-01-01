"""Reproducible, aggregated EDA and evaluation graphics from real observations."""
import json
import html
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .data_loader import NAMES, SPLITS, SEED
from .features import SignFeatures

plt.rcParams.update({"figure.dpi":120,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.grid":False,"savefig.facecolor":"white"})

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=145,bbox_inches="tight")
    plt.close(fig)

def heatmap(cm, title, path, normalized=False):
    cm=np.asarray(cm)
    fig,ax=plt.subplots(figsize=(10,8))
    image=ax.imshow(cm,cmap="Blues",vmin=0,vmax=1 if normalized else None)
    ax.set(xticks=range(len(NAMES)),yticks=range(len(NAMES)),xticklabels=NAMES,yticklabels=NAMES,xlabel="Predicted class",ylabel="Actual class",title=title)
    plt.setp(ax.get_xticklabels(),rotation=45,ha="right")
    threshold=cm.max()*.55
    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            ax.text(j,i,f"{cm[i,j]:.1%}" if normalized else str(cm[i,j]),ha="center",va="center",fontsize=7,color="white" if cm[i,j]>threshold else "#182b44")
    fig.colorbar(image,ax=ax,shrink=.75)
    save(fig,path)

def create_report(x,y,s,ids,meta,histories,output):
    output=Path(output)
    charts=output/"charts"
    charts.mkdir(exist_ok=True)
    counts=pd.DataFrame({name:[int(((y==i)&(s==j)).sum()) for i in range(len(NAMES))] for j,name in enumerate(SPLITS)},index=NAMES)
    counts.to_csv(output/"class_distribution.csv",index_label="class")
    ax=counts.plot.bar(figsize=(12,5),color=["#315f97","#74b6b9","#e4a74e"])
    ax.set(title="Class distribution and independent split sizes",ylabel="Number of images",xlabel="Traffic-sign class")
    ax.tick_params(axis="x",rotation=40)
    save(ax.figure,charts/"class_distribution.png")

    train=x[s==0].astype(np.float32)/255
    target=y[s==0]
    gray=train@np.array([.299,.587,.114],np.float32)
    features=pd.DataFrame({"class":[NAMES[i] for i in target],
                           "brightness":gray.mean(axis=(1,2)),
                           "contrast":gray.std(axis=(1,2)),
                           "red_excess":(train[...,0]-(train[...,1]+train[...,2])/2).mean(axis=(1,2)),
                           "color_range":(train.max(axis=-1)-train.min(axis=-1)).mean(axis=(1,2))})
    statistics=features.groupby("class").agg(["mean","std"]).reindex(NAMES)
    statistics.to_csv(output/"train_feature_statistics.csv")
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,col in zip(axes.flat,features.columns[1:]):
        ax.boxplot([features.loc[features["class"]==n,col] for n in NAMES],tick_labels=NAMES,showfliers=False,patch_artist=True,boxprops={"facecolor":"#b6d9ea"},medianprops={"color":"#ad5725"})
        ax.set_title(col.replace("_"," ").title())
        ax.tick_params(axis="x",rotation=65,labelsize=8)
    fig.suptitle("Training images: appearance features vs true class",fontsize=15,fontweight="bold")
    save(fig,charts/"feature_relationships.png")
    del train,gray
    rng=np.random.default_rng(SEED)
    indices=np.concatenate([rng.choice(np.flatnonzero((s==0)&(y==i)),min(160,int(((s==0)&(y==i)).sum())),replace=False) for i in range(len(NAMES))])
    f=SignFeatures().transform(x[indices])
    pca=PCA(n_components=2,random_state=SEED)
    points=pca.fit_transform(f)
    fig,ax=plt.subplots(figsize=(9,6))
    for i,name in enumerate(NAMES):
        mask=y[indices]==i
        ax.scatter(points[mask,0],points[mask,1],s=12,alpha=.6,label=name)
    ax.legend(bbox_to_anchor=(1.02,1),loc="upper left",fontsize=8)
    ax.set(title="PCA of training image descriptors (stratified sample)",xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    save(fig,charts/"training_feature_pca.png")

    keys=list(meta["models"])
    comparison=pd.DataFrame({k:{split:meta["models"][k][split]["macro_f1"] for split in ("train","validation","test")} for k in keys}).T
    comparison.index=[k.replace("_"," ") for k in comparison.index]
    ax=comparison.plot.bar(figsize=(10,5),color=["#315f97","#74b6b9","#e4a74e"],ylim=(0,1.05))
    ax.set(title="Model generalization — macro F1 on all three splits",ylabel="Macro F1",xlabel="")
    ax.tick_params(axis="x",rotation=20)
    save(ax.figure,charts/"model_generalization.png")
    test=pd.DataFrame({k:{m:meta["models"][k]["test"][m] for m in ("accuracy","macro_f1","roc_auc_macro_ovr","average_precision_macro")} for k in keys}).T
    test.index=[k.replace("_"," ") for k in test.index]
    ax=test.plot.bar(figsize=(10,5),ylim=(0,1.05),color=["#315f97","#74b6b9","#e4a74e","#975b96"])
    ax.set(title="Official test metrics — all models",ylabel="Score",xlabel="")
    ax.tick_params(axis="x",rotation=20)
    ax.legend(["Accuracy","Macro F1","Macro ROC AUC","Macro average precision"],loc="lower right",fontsize=8)
    save(ax.figure,charts/"test_model_comparison.png")

    for k,history in histories.items():
        if not history: continue
        df=pd.DataFrame(history)
        df.to_csv(output/f"{k}_learning_history.csv",index=False)
        ncols=3 if df.learning_rate.notna().any() else 2
        fig,axes=plt.subplots(1,ncols,figsize=(5*ncols,4))
        for ax,metric in zip(axes,("macro_f1","loss")):
            for split,color in (("train","#315f97"),("validation","#d28e33")):
                ax.plot(df.epoch,df[f"{split}_{metric}"],label=split,color=color)
            ax.axvline(meta["models"][k]["selected_epoch"],ls="--",c="#777",label="chosen epoch")
            ax.set(title=metric.replace("_"," ").title(),xlabel="Epoch"); ax.legend(fontsize=8)
        if ncols==3:
            axes[-1].plot(df.epoch,df.learning_rate,color="#6357a0")
            axes[-1].set(title="Triangular learning rate",xlabel="Epoch",ylabel="eta0")
        fig.suptitle(k.replace("_"," ").title(),fontweight="bold")
        save(fig,charts/f"{k}_learning_curves.png")

    for k in keys:
        d=json.loads((output/f"{k}_evaluation.json").read_text())
        heatmap(d["cm"],f"{k.replace('_',' ').title()}: official test confusion matrix",charts/f"{k}_confusion_matrix.png")
        heatmap(d["cm_normalized"],f"{k.replace('_',' ').title()}: row-normalized confusion matrix",charts/f"{k}_confusion_normalized.png",True)
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for name,curve in d["curves"].items():
            axes[0].plot(curve["fpr"],curve["tpr"],label=f"{name} ({curve['roc_auc']:.3f})")
            axes[1].plot(curve["recall"],curve["precision"],label=f"{name} ({curve['average_precision']:.3f})")
        axes[0].plot([0,1],[0,1],"k--",alpha=.5)
        axes[0].set(title=f"ROC · macro AUC {d['metrics']['roc_auc_macro_ovr']:.3f}",xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.03))
        axes[1].set(title=f"Precision–recall · macro AP {d['metrics']['average_precision_macro']:.3f}",xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.03))
        for ax in axes: ax.legend(fontsize=7,loc="lower right")
        fig.suptitle(f"{k.replace('_',' ').title()}: one-vs-rest curves",fontweight="bold")
        save(fig,charts/f"{k}_roc_pr.png")
    best=meta["best_model"]
    d=json.loads((output/f"{best}_evaluation.json").read_text())
    c=pd.DataFrame(d["per_class"]).set_index("class")
    ax=c[["precision","recall","f1-score","roc_auc_ovr"]].plot.bar(figsize=(12,5),ylim=(0,1.05))
    ax.set(title="Validation-selected model: per-class official test performance",ylabel="Score",xlabel="")
    ax.tick_params(axis="x",rotation=40)
    save(ax.figure,charts/"best_per_class.png")
    cm=np.asarray(d["cm"])
    errors=[(int(cm[i,j]),NAMES[i],NAMES[j]) for i in range(len(NAMES)) for j in range(len(NAMES)) if i!=j and cm[i,j]>0]
    errors.sort(reverse=True)
    pd.DataFrame(errors,columns=["count","actual","predicted"]).to_csv(output/"best_confusions.csv",index=False)
    pred=pd.read_csv(output/f"{best}_test_predictions.csv")
    pred.loc[~pred.correct].sort_values("confidence",ascending=False).to_csv(output/"best_misclassifications.csv",index=False)
    # A compact HTML report; plots and CSVs remain separate reusable files.
    esc=html.escape
    table=pd.DataFrame([{"Model":k,"Train F1":meta["models"][k]["train"]["macro_f1"],"Validation F1":meta["models"][k]["validation"]["macro_f1"],"Test accuracy":meta["models"][k]["test"]["accuracy"],"Test macro F1":meta["models"][k]["test"]["macro_f1"],"Test ROC AUC":meta["models"][k]["test"]["roc_auc_macro_ovr"],"Test log loss":meta["models"][k]["test"]["log_loss"]} for k in keys])
    def image(name,caption):
        return f'<figure><img src="charts/{name}.png" alt="{esc(caption)}"><figcaption>{esc(caption)}</figcaption></figure>'
    page=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>RoadVision experiment</title>
<style>body{{font:16px system-ui;color:#152d49;max-width:1100px;margin:40px auto;padding:0 20px;background:#f5f8fc}}h1{{font-size:42px}}section{{background:white;padding:24px;margin:20px 0;border:1px solid #dce4ec;border-radius:12px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;border-bottom:1px solid #dce4ec;text-align:right}}th:first-child,td:first-child{{text-align:left}}figure{{margin:22px 0}}img{{max-width:100%}}figcaption{{color:#536780;font-size:14px}}code{{word-break:break-word}}</style>
<h1>RoadVision · ML experiment</h1><p>GTSRB official benchmark subset · actual measured results · educational use only</p>
<section><h2>Experimental design</h2><p>12 classes, 22,740 RGB sign crops. Physical training tracks never cross train/validation. Official test held out until model selection. Deterministic 516-dimensional shape &amp; color descriptors; scaling fitted on train only. Validation-selected model: <b>{esc(best)}</b> (macro F1).</p><p>Train {meta['split_counts']['Train']:,} · validation {meta['split_counts']['Validation']:,} · official test {meta['split_counts']['Official test']:,}</p><code>Data cache SHA-256: {meta['dataset_sha256']}</code>{image('class_distribution','Class imbalance exists; macro scores weight each class equally.')}</section>
<section><h2>Relationship between input and target</h2>{image('feature_relationships','Train-only distributions of pixel intensity, contrast and color, grouped by actual target. These are descriptive associations, not causal relationships.')}{image('training_feature_pca','PCA is a visual projection of a stratified training sample; overlap illustrates why shape and color alone may not perfectly separate classes.')}</section>
<section><h2>Measured model performance</h2>{table.to_html(index=False,float_format=lambda v:f'{v:.4f}',border=0)}{image('model_generalization','Compare train and validation scores for generalization; test was not used to choose any model.')}{image('test_model_comparison','Held-out evaluation of the frozen model candidates.')}</section>
<section><h2>Iterative learning</h2>{image('cyclic_sgd_learning_curves','SGD uses a repeating triangular rate. Best epoch is chosen on validation macro F1.')}{image('mlp_learning_curves','MLP loss and F1 measured after each partial-fit epoch.')}</section>
<section><h2>Selected model: {esc(best)}</h2>{image(best+'_confusion_matrix','Counts; rows are actual and columns predicted.')}{image(best+'_confusion_normalized','Per-class recall on the diagonal; rows sum to one.')}{image(best+'_roc_pr','One-vs-rest curves use probabilities, not hard class predictions.')}{image('best_per_class','Rare classes may perform differently; inspect recall and support in the CSV.')}{pd.DataFrame(errors[:10],columns=['Count','Actual','Predicted']).to_html(index=False,border=0)}<p>High-confidence errors: <a href="best_misclassifications.csv">misclassification CSV</a>. Every prediction and score is saved with its unique image ID.</p></section>
<section><h2>All models and outputs</h2>"""
    for k in keys:
        page+=f"<h3>{esc(k)}</h3><p><a href='{k}_classification_report.csv'>Per-class metrics</a> · <a href='{k}_test_predictions.csv'>Predictions</a></p>{image(k+'_roc_pr','Class ROC/precision-recall curves')}{image(k+'_confusion_matrix','Official test confusion matrix')}"
    page+="<p><a href='run_summary.json'>Run summary</a> · <a href='model_comparison.csv'>Comparison</a> · <a href='split_manifest.csv'>Split manifest</a></p><p>Closed-set cropped-sign recognition only; probabilities are not guaranteed calibrated. Never use for driving decisions.</p></section></html>"
    (output/"RoadVision_Report.html").write_text(page,encoding="utf-8")
