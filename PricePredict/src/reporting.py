"""Generate real aggregated EDA, regression diagnostics and classifier evaluation."""
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .load_data import FEATURES,NUMERIC,CATEGORICAL,CATEGORIES,TARGET
from .evaluation import BANDS,price_bands

plt.rcParams.update({"figure.dpi":120,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","savefig.facecolor":"white"})
COLORS=["#315f97","#ce8d37","#67a578"]

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=145,bbox_inches="tight")
    plt.close(fig)

def heatmap(m,labels,title,path,normalized=False):
    m=np.asarray(m)
    fig,ax=plt.subplots(figsize=(6.5,5.3))
    img=ax.imshow(m,cmap="Blues",vmin=0,vmax=1 if normalized else None)
    ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels,
           xlabel="Predicted band",ylabel="Actual band",title=title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v=m[i,j]; ax.text(j,i,f"{v:.1%}" if normalized else f"{v:d}",ha="center",va="center",
                              color="white" if v>m.max()*.55 else "#192f42",fontsize=12)
    fig.colorbar(img,ax=ax,shrink=.8)
    save(fig,path)

def create_report(frame,splits,meta,output):
    output=Path(output); charts=output/"figures"; charts.mkdir(exist_ok=True)
    train=frame.iloc[splits["train"]].copy()
    train.describe(include="all").T.to_csv(output/"training_descriptive_statistics.csv")
    pd.DataFrame({"field":frame.columns,"dtype":frame.dtypes.astype(str).values,"missing":frame.isna().sum().values,"unique":frame.nunique().values}).to_csv(output/"data_quality.csv",index=False)

    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].bar(list(meta["split_counts"]),list(meta["split_counts"].values()),color=COLORS)
    for i,n in enumerate(meta["split_counts"].values()): axes[0].text(i,n+4,str(n),ha="center")
    axes[0].set_ylim(0,max(meta["split_counts"].values())*1.17); axes[0].set(title="Disjoint property-record splits",ylabel="Rows")
    axes[1].hist(train.price/1e6,bins=22,color=COLORS[0],edgecolor="white")
    for q in meta["band_edges"]: axes[1].axvline(q/1e6,ls="--",color=COLORS[1])
    axes[1].set(title="Training price distribution and band cutoffs",xlabel="Recorded price (million source units)",ylabel="Properties")
    save(fig,charts/"dataset_overview.png")

    fig,axes=plt.subplots(2,3,figsize=(12,7.5))
    for ax,col in zip(axes.flat,NUMERIC):
        x=train[col].to_numpy(); y=train.price.to_numpy()/1e6
        ax.scatter(x,y,alpha=.50,s=14,color=COLORS[0])
        coef=np.polyfit(x,y,1)
        seq=np.linspace(x.min(),x.max(),50); ax.plot(seq,np.polyval(coef,seq),color=COLORS[1])
        r=train[[col,TARGET]].corr().iloc[0,1]
        ax.set(title=f"{col.title()} · Pearson r={r:.2f}",xlabel=col+(" (source units)" if col=="area" else ""),ylabel="Price (million)")
    axes.flat[-1].axis("off")
    fig.suptitle("Training-set numerical feature relationships with recorded price",fontweight="bold")
    save(fig,charts/"numeric_relationships.png")
    cor=train[[TARGET]+NUMERIC].corr()
    cor.to_csv(output/"training_numeric_correlation.csv")
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(cor,cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set(xticks=range(len(cor)),yticks=range(len(cor)),xticklabels=cor.columns,yticklabels=cor.index,title="Pearson correlation · training numeric fields")
    ax.tick_params(axis="x",rotation=35)
    for i in range(len(cor)):
        for j in range(len(cor)):
            ax.text(j,i,f"{cor.iloc[i,j]:.2f}",ha="center",va="center",color="white" if abs(cor.iloc[i,j])>.6 else "#222")
    fig.colorbar(im,ax=ax,shrink=.8)
    save(fig,charts/"correlation_heatmap.png")

    fig,axes=plt.subplots(2,4,figsize=(13,7.5))
    cat_rows=[]
    for ax,col in zip(axes.flat,CATEGORICAL):
        cats=[c for c in CATEGORIES[col] if (train[col]==c).any()]
        data=[train.loc[train[col]==c,TARGET]/1e6 for c in cats]
        ax.boxplot(data,tick_labels=cats,patch_artist=True,boxprops={"facecolor":"#a9c9e3"},medianprops={"color":"#a65116"})
        ax.set(title=col.replace("status"," status").replace("hotwaterheating","hot water heating").replace("airconditioning","air conditioning").title(),ylabel="Price (million)")
        if len(cats)>2: ax.tick_params(axis="x",rotation=20,labelsize=8)
        for c in cats:
            a=train.loc[train[col]==c,TARGET]
            cat_rows.append({"feature":col,"category":c,"n":len(a),"mean_price":a.mean(),"median_price":a.median(),"std_price":a.std()})
    axes.flat[-1].axis("off")
    fig.suptitle("Amenities and furnishing · training-set recorded prices",fontweight="bold")
    save(fig,charts/"categorical_relationships.png")
    pd.DataFrame(cat_rows).to_csv(output/"training_category_price_statistics.csv",index=False)

    reg=pd.read_csv(output/"regression_comparison.csv")
    table=reg.pivot(index="model",columns="split",values="mae").loc[list(meta["regression_models"])]/1e6
    table=table[["train","validation","test"]]
    table.index=table.index.str.replace("_"," ")
    ax=table.plot.bar(figsize=(13,5),color=COLORS)
    ax.set(title="Regression generalization: train, validation and test MAE",ylabel="MAE (million source units)",xlabel="")
    ax.tick_params(axis="x",rotation=25)
    save(ax.figure,charts/"regression_generalization.png")
    test=reg[reg.split=="test"].set_index("model").loc[list(meta["regression_models"])]
    test.index=test.index.str.replace("_"," ")
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    (test[["mae","rmse"]]/1e6).plot.bar(ax=axes[0],color=COLORS[:2])
    test.r2.plot.bar(ax=axes[1],color=COLORS[0])
    axes[0].set(title="Held-out absolute and squared-error metrics",ylabel="Error (million source units)",xlabel="")
    axes[1].set(title="Held-out R² (higher is better)",ylabel="R²",xlabel="")
    axes[1].axhline(0,c="#777",ls="--")
    for ax in axes: ax.tick_params(axis="x",rotation=45,labelsize=8)
    save(fig,charts/"regression_test_comparison.png")

    hist=pd.read_csv(output/"cyclic_sgd_history.csv")
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,metric in zip(axes[:2],("mae","rmse")):
        ax.plot(hist.epoch,hist[f"train_{metric}"]/1e6,label="Train",c=COLORS[0])
        ax.plot(hist.epoch,hist[f"validation_{metric}"]/1e6,label="Validation",c=COLORS[1])
        ax.axvline(meta["cyclic_selected_epoch"],ls="--",c="#677",label="Selected epoch")
        ax.set(title=metric.upper(),xlabel="Epoch",ylabel="Million source units"); ax.legend(fontsize=8)
    axes[2].plot(hist.epoch,hist.learning_rate,c="#8264a4")
    axes[2].set(title="Actual triangular learning rate",xlabel="Epoch",ylabel="eta0")
    fig.suptitle("Cyclic SGD learning dynamics",fontweight="bold")
    save(fig,charts/"cyclic_learning.png")

    best=meta["best_regressor"]
    selected=pd.read_csv(output/f"reg_{best}_test_predictions.csv")
    for k in meta["regression_models"]:
        p=pd.read_csv(output/f"reg_{k}_test_predictions.csv")
        y=p.actual_price/1e6; pred=p.predicted_price/1e6; r=y-pred
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        axes[0].scatter(y,pred,s=22,alpha=.65,c=COLORS[0])
        low=min(y.min(),pred.min()); high=max(y.max(),pred.max())
        axes[0].plot([low,high],[low,high],"--",c="#ce8d37")
        axes[0].set(title="Actual vs predicted",xlabel="Actual price (million)",ylabel="Predicted price (million)")
        axes[1].scatter(pred,r,s=22,alpha=.65,c=COLORS[0])
        axes[1].axhline(0,color=COLORS[1],ls="--")
        axes[1].set(title="Residuals vs predictions",xlabel="Predicted price (million)",ylabel="Actual − predicted (million)")
        axes[2].hist(r,bins=18,color=COLORS[0],edgecolor="white")
        axes[2].axvline(0,color=COLORS[1],ls="--")
        axes[2].set(title="Residual distribution",xlabel="Residual (million)",ylabel="Test rows")
        fig.suptitle(f"{k.replace('_',' ').title()} · group-separated test holdout",fontweight="bold")
        save(fig,charts/f"reg_{k}_diagnostics.png")

    imp=pd.read_csv(output/"validation_permutation_importance.csv").sort_values("mae_increase_mean")
    fig,ax=plt.subplots(figsize=(8,5.5))
    ax.barh(imp.feature,imp.mae_increase_mean/1e6,xerr=imp.mae_increase_std/1e6,color=COLORS[0],alpha=.9)
    ax.axvline(0,c="#888",ls="--")
    ax.set(title=f"{best.replace('_',' ').title()} · validation permutation importance",
           xlabel="Increase in MAE when feature shuffled (million source units)")
    save(fig,charts/"validation_feature_importance.png")
    selected["actual_band"]=[BANDS[i] for i in price_bands(selected.actual_price,meta["band_edges"])]
    errors=selected.groupby("actual_band").agg(n=("actual_price","size"),mae=("absolute_error","mean"),
             median_ape=("absolute_percentage_error","median"),mean_residual=("residual_actual_minus_predicted","mean")).reindex(BANDS)
    errors.to_csv(output/"best_error_by_price_band.csv")
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar(BANDS,errors.mae/1e6,color=COLORS)
    ax.set(title="Selected regression model: MAE by true price band",ylabel="MAE (million source units)")
    save(fig,charts/"regression_error_by_band.png")

    cls=pd.read_csv(output/"classification_comparison.csv")
    t=cls[cls.split=="test"].set_index("model").loc[list(meta["band_models"])]
    t.index=t.index.str.replace("_"," ")
    ax=t[["accuracy","macro_f1","roc_auc_macro_ovr"]].plot.bar(figsize=(9,5),ylim=(0,1.05),color=COLORS)
    ax.set(title="Separate price-band classification: held-out results",ylabel="Score",xlabel="")
    ax.tick_params(axis="x",rotation=20)
    ax.legend(["Accuracy","Macro F1","Macro ROC AUC"],fontsize=9)
    save(ax.figure,charts/"classification_test_comparison.png")
    for k in meta["band_models"]:
        d=json.loads((output/f"band_{k}_evaluation.json").read_text())
        heatmap(d["cm"],BANDS,f"{k.replace('_',' ').title()} · confusion counts",charts/f"band_{k}_cm.png")
        heatmap(d["normalized_cm"],BANDS,f"{k.replace('_',' ').title()} · row-normalized",charts/f"band_{k}_cm_norm.png",True)
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for color,(name,c) in zip(COLORS,d["curves"].items()):
            axes[0].plot(c["fpr"],c["tpr"],label=f"{name} ({c['roc_auc']:.3f})",color=color)
            axes[1].plot(c["recall"],c["precision"],label=f"{name} ({c['average_precision']:.3f})",color=color)
        axes[0].plot([0,1],[0,1],"--",c="#777")
        axes[0].set(title=f"ROC · macro AUC {d['metrics']['roc_auc_macro_ovr']:.3f}",xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.02))
        axes[1].set(title=f"Precision–recall · macro AP {d['metrics']['average_precision_macro']:.3f}",xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02))
        for ax in axes: ax.legend(fontsize=8,loc="lower right")
        fig.suptitle(f"{k.replace('_',' ').title()} · real price-band probabilities",fontweight="bold")
        save(fig,charts/f"band_{k}_roc_pr.png")
    clsbest=meta["best_band_classifier"]
    selected_cls=json.loads((output/f"band_{clsbest}_evaluation.json").read_text())
    ax=pd.DataFrame(selected_cls["per_class"]).set_index("band")[["precision","recall","f1-score","roc_auc"]].plot.bar(figsize=(8,4.5),ylim=(0,1.05))
    ax.set(title="Selected price-band classifier: per-class performance",ylabel="Score",xlabel="")
    ax.tick_params(axis="x",rotation=0)
    save(ax.figure,charts/"band_best_per_class.png")

    def img(name,caption):
        return f'<figure><img src="figures/{name}.png" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'
    def table(df): return df.to_html(index=False,border=0,float_format=lambda x:f"{x:,.4f}")
    q1,q2=meta["band_edges"]; rc=meta["regression_models"][best]["test"]; cc=meta["band_models"][clsbest]["test"]
    compact=pd.DataFrame([{"Model":k,"Validation MAE":d["validation"]["mae"],"Test MAE":d["test"]["mae"],"Test RMSE":d["test"]["rmse"],"Test R²":d["test"]["r2"],"MAPE (%)":d["test"]["mape_percent"]} for k,d in meta["regression_models"].items()])
    class_table=pd.DataFrame([{"Model":k,"Validation F1":d["validation"]["macro_f1"],"Test accuracy":d["test"]["accuracy"],"Test macro F1":d["test"]["macro_f1"],"Test macro ROC AUC":d["test"]["roc_auc_macro_ovr"],"Test log loss":d["test"]["log_loss"]} for k,d in meta["band_models"].items()])
    page=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>PricePredict · Measured ML evaluation</title>
<style>body{{font:16px system-ui;color:#182e45;background:#f3f6fa;max-width:1150px;margin:40px auto;padding:0 24px}}h1{{font-size:44px;line-height:1.1}}h2{{font-size:25px}}section{{padding:24px;background:white;border:1px solid #d7e1eb;border-radius:12px;margin:20px 0}}.metrics{{display:flex;flex-wrap:wrap;gap:16px}}.metric{{flex:1;min-width:150px;background:#eaf1fa;padding:18px;border-radius:8px}}.metric strong{{font-size:23px;display:block;color:#315f97}}figure{{margin:22px 0}}img{{max-width:100%}}figcaption{{color:#526a82;font-size:14px}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #dce4eb;text-align:right}}td:first-child,th:first-child{{text-align:left}}code{{word-break:break-word}}.scroll{{overflow-x:auto}}</style>
<h1>PricePredict · housing price ML experiment</h1><p>Measured on the supplied Housing Prices dataset · 545 properties · continuous prices in source units</p>
<section><h2>Results at a glance</h2><p>Regression model selected on minimum validation MAE: <b>{best}</b>. Separate band classifier selected on validation macro F1: <b>{clsbest}</b>.</p>
<div class="metrics"><div class="metric">Test MAE<strong>{rc['mae']:,.0f}</strong></div><div class="metric">Test RMSE<strong>{rc['rmse']:,.0f}</strong></div><div class="metric">Test R²<strong>{rc['r2']:.3f}</strong></div><div class="metric">Band ROC AUC<strong>{cc['roc_auc_macro_ovr']:.3f}</strong></div></div>
<p>All error amounts are source units, not a verified currency. Models estimate recorded prices and cannot establish market valuations.</p></section>
<section><h2>Data and split integrity</h2><p>All 12 numerical and categorical inputs; the original price is the regression target. Identical predictor vectors were grouped to prevent copies crossing splits. No target or test statistics enter preprocessing or estimator fitting.</p><p>Train {meta['split_counts']['train']} · validation {meta['split_counts']['validation']} · test {meta['split_counts']['test']}; {meta['duplicates_features']} repeated feature vectors beyond first occurrence, {meta['missing_cells']} missing cells. <code>SHA-256: {meta['dataset_sha256']}</code></p>{img('dataset_overview','Group-aware splits and training-price distribution. Dashed lines show training-only price-band thresholds.')}</section>
<section><h2>Feature-to-target relationships (training only)</h2>{img('numeric_relationships','Numerical predictors compared to the continuous target; fitted lines describe bivariate associations.')}{img('correlation_heatmap','Pearson correlations on train-only numerical fields.')}{img('categorical_relationships','Recorded prices by amenity and furnishing class; association is not causation.')}{img('validation_feature_importance','Permutation importance measured only on validation; positive MAE increase indicates useful signal for the selected model.')}</section>
<section><h2>Regression: actual model performance</h2><div class="scroll">{table(compact)}</div>{img('regression_generalization','MAE across train, validation and test. Lower is better; large gaps indicate possible overfitting.')}{img('regression_test_comparison','Test MAE, RMSE and R² of all frozen regressors.')}{img('cyclic_learning','Real cyclic SGD epochs: training and validation errors, selected epoch and triangular learning rate.')}{img('reg_'+best+'_diagnostics','Actual versus predicted price, residuals and error distribution for the validation-selected model.')}{img('regression_error_by_band','Absolute error by actual price band, using only the held-out rows.')}
<p><a href="best_regression_error_analysis.csv">Inspect actual and predicted test records with their full feature values and residuals.</a></p></section>
<section><h2>Separate classifier: lower / middle / upper recorded price</h2><p>Confusion matrices and ROC curves apply to classification, not to continuous regression. Lower ≤ {q1:,.0f}; middle &gt; {q1:,.0f} and ≤ {q2:,.0f}; upper &gt; {q2:,.0f}. Cutoffs are the training-price terciles, not externally defined housing-market categories.</p><div class="scroll">{table(class_table)}</div>{img('classification_test_comparison','Accuracy, macro F1, macro one-vs-rest ROC AUC.')}{img('band_'+clsbest+'_cm','Confusion matrix: rows actual, columns predicted.')}{img('band_'+clsbest+'_cm_norm','Row-normalized matrix: diagonal is recall.')}{img('band_'+clsbest+'_roc_pr','ROC and precision–recall use class probabilities, not predicted labels.')}{img('band_best_per_class','Per-class precision, recall, F1 and AUC.')}</section>
<section><h2>All generated diagnostics</h2>"""
    for k in meta["regression_models"]:
        page+=f"<h3>{html.escape(k)}</h3><p><a href='reg_{k}_test_predictions.csv'>Test prediction CSV</a></p>"+img("reg_"+k+"_diagnostics","Regression holdout diagnostics")
    for k in meta["band_models"]:
        page+=f"<h3>Band classifier · {html.escape(k)}</h3><p><a href='band_{k}_test_predictions.csv'>Probabilities and predictions</a> · <a href='band_{k}_class_report.csv'>Class metrics</a></p>"+img("band_"+k+"_cm","Confusion counts")+img("band_"+k+"_roc_pr","One-vs-rest ROC and PR")
    page+="<p><a href='run_summary.json'>Run summary</a> · <a href='split_manifest.csv'>Split manifest</a> · <a href='regression_comparison.csv'>Regression metrics</a> · <a href='classification_comparison.csv'>Classification metrics</a></p><p>Small, single-source dataset with unknown location, date, currency and area units; results do not imply real-world property appraisal accuracy.</p></section></html>"
    (output/"PricePredict_Report.html").write_text(page,encoding="utf-8")
