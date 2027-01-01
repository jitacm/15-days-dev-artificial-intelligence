"""RoadVision Streamlit lab: real models, dataset analysis, training and evaluation."""
import json
import numpy as np
import pandas as pd
import streamlit as st
from src.visualization import start, metrics, art
from src.data_loader import load_full, MODEL, MODELS, FILE, NAMES, IDS, REPORTS, SPLITS
from src.prediction import restore, scores
from src.preprocessing import read, resize
from train import train

@st.cache_resource
def model(path, version):
    return restore(path)

@st.cache_data
def dataset(version):
    return load_full()

def read_summary():
    p=REPORTS/"run_summary.json"
    return json.loads(p.read_text()) if p.exists() else None

def show_chart(name, caption=None):
    path=REPORTS/"charts"/f"{name}.png"
    if path.exists():
        st.image(str(path),caption=caption,width="stretch")

def format_metrics(m):
    return {label:f"{m[key]:.2%}" for label,key in [("Accuracy","accuracy"),("Macro F1","macro_f1"),("Macro ROC AUC","roc_auc_macro_ovr"),("Macro AP","average_precision_macro")]}

def csv_download(path,label):
    if path.exists():
        st.download_button(label,path.read_bytes(),file_name=path.name,mime="text/csv",key=str(path))

page=start()
summary=read_summary()
st.caption("Educational cropped-sign classifier • Never use for driving decisions.")
try:
    if page==0:
        art()
        metrics({"Classes":len(NAMES),"Image size":"32 × 32 RGB","Models":len(summary["models"]) if summary else "Train first",
                 "Test images":summary["split_counts"]["Official test"] if summary else "Prepare data"})
        st.write("Compare real scikit-learn classifiers on the official German Traffic Sign Recognition Benchmark. Models learn shape and spatial color descriptors from training data only.")
        if summary:
            best=summary["best_model"]
            st.subheader(f"Validation-selected model: {best.replace('_',' ').title()}")
            metrics(format_metrics(summary["models"][best]["test"]))
            show_chart("test_model_comparison")
    elif page==1:
        choices=["best_model"]+[k for k in (summary["models"] if summary else {}) if (MODELS/f"{k}.joblib").exists()]
        selected=st.selectbox("Classifier",choices,format_func=lambda k:f"Best · {summary['best_model']}" if k=="best_model" and summary else k.replace("_"," ").title())
        path=MODELS/f"{selected}.joblib"
        upload=st.file_uploader("Upload one tightly cropped sign",type=["png","jpg","jpeg","ppm"])
        if not upload:
            art(True)
        else:
            image=read(upload); small=resize(image)
            a,b=st.columns(2)
            a.image(image,caption=f"Original · {image.width} × {image.height}")
            b.image(small,width=160,caption="Preprocessed · 32 × 32 RGB")
            if not path.exists():
                st.info("Prepare data, then train.")
            elif st.button("Predict",type="primary"):
                p=scores(model(path,path.stat().st_mtime_ns),small)
                st.subheader(NAMES[p.argmax()])
                for i in p.argsort()[::-1][:3]:
                    st.progress(float(p[i]),text=f"{NAMES[i]} · GTSRB {IDS[i]} · {p[i]:.2%}")
                st.caption("Closed-set class score; not a guarantee of correctness or calibrated confidence.")
    elif page==2:
        if summary:
            st.subheader("Dataset distributions")
            show_chart("class_distribution")
            show_chart("feature_relationships","Train-only associations between image features and true class.")
            show_chart("training_feature_pca")
            csv_download(REPORTS/"class_distribution.csv","Class counts CSV")
        if FILE.exists():
            x,y,s,g,ids=dataset(FILE.stat().st_mtime_ns)
            kind=st.selectbox("Split",SPLITS,index=0)
            name=st.selectbox("Actual class",NAMES)
            rows=np.flatnonzero((s==SPLITS.index(kind))&(y==NAMES.index(name)))
            n=st.slider("Example",1,len(rows),1) if len(rows)>1 else 1
            i=rows[n-1]
            st.image(x[i],width=224,caption=f"{name} · {ids[i]} · {g[i]}")
        else:
            st.info("Run python prepare_data.py to inspect individual images; the shipped aggregate EDA is already available.")
    elif page==3:
        st.write("Training uses the fixed track-separated train and validation partitions. The official test is evaluated only after the model and checkpoints are selected.")
        epochs=st.slider("Epochs for cyclic SGD and MLP",4,48,24,4)
        trees=st.slider("Extra Trees estimators",25,200,100,25)
        if not FILE.exists():
            st.info("Run python prepare_data.py before starting a new experiment.")
        elif st.button("Train all models",type="primary"):
            bar=st.progress(0.0)
            with st.spinner("Fitting classifiers and exporting evaluation…"):
                train(epochs,trees,progress=lambda fraction:bar.progress(float(fraction)))
            st.cache_resource.clear()
            st.success("Trained models, evaluation reports and charts saved.")
            summary=read_summary()
        if summary:
            st.subheader("Training versus validation")
            show_chart("model_generalization")
            for k in ("cyclic_sgd","mlp"):
                show_chart(k+"_learning_curves")
                p=REPORTS/f"{k}_learning_history.csv"
                if p.exists():
                    with st.expander(f"{k.replace('_',' ').title()} epoch history"):
                        st.dataframe(pd.read_csv(p),hide_index=True)
    elif page==4:
        if not summary:
            st.info("Run python prepare_data.py and python train.py first.")
        else:
            st.write(f"Selected by validation macro F1: **{summary['best_model']}**")
            show_chart("test_model_comparison")
            table=pd.read_csv(REPORTS/"model_comparison.csv")
            st.dataframe(table[table.split=="test"].drop(columns="split"),hide_index=True)
            k=st.selectbox("Inspect classifier",list(summary["models"]),index=list(summary["models"]).index(summary["best_model"]),format_func=lambda x:x.replace("_"," ").title())
            detail=json.loads((REPORTS/f"{k}_evaluation.json").read_text())
            metrics(format_metrics(detail["metrics"]))
            st.caption(f"{detail['metrics']['n']:,} official test images · log loss {detail['metrics']['log_loss']:.4f}")
            show_chart(k+"_confusion_matrix")
            show_chart(k+"_confusion_normalized")
            show_chart(k+"_roc_pr")
            st.dataframe(pd.DataFrame(detail["per_class"]),hide_index=True)
            csv_download(REPORTS/f"{k}_classification_report.csv","Per-class metrics CSV")
            csv_download(REPORTS/f"{k}_test_predictions.csv","Test predictions CSV")
            p=REPORTS/f"{k}_test_predictions.csv"
            errors=pd.read_csv(p)
            errors=errors.loc[~errors.correct].sort_values("confidence",ascending=False)
            st.subheader("High-score incorrect predictions")
            st.dataframe(errors[["image_id","actual_class","predicted_class","confidence"]].head(30),hide_index=True)
            if FILE.exists() and len(errors):
                x,y,s,g,ids=dataset(FILE.stat().st_mtime_ns)
                chosen=st.selectbox("Inspect individual error",errors.image_id.head(50))
                ix=np.flatnonzero(ids==chosen)
                if len(ix): st.image(x[ix[0]],width=180,caption=chosen)
except Exception as exc:
    st.error(f"Check the local setup in README.md: {exc}")
