"""Interactive regression and price-band classification lab."""
import json
import numpy as np
import pandas as pd
import streamlit as st
from src.load_data import ROOT,REPORTS,MODELS,FEATURES,NUMERIC,CATEGORIES,PROCESSED,load_data
from src.predict import restore,make_sample,predict
from src.evaluation import aligned_proba,BANDS
from src.train import train

st.set_page_config(page_title="PricePredict",page_icon="🏡",layout="wide")

@st.cache_resource
def model(path,version):
    return restore(path)

def get_model(filename):
    p=MODELS/filename
    return model(p,p.stat().st_mtime_ns)

def run_data():
    p=REPORTS/"run_summary.json"
    return json.loads(p.read_text()) if p.exists() else None

def chart(name):
    p=REPORTS/"figures"/f"{name}.png"
    if p.exists(): st.image(str(p),width="stretch")

def download(path,label):
    if path.exists(): st.download_button(label,path.read_bytes(),file_name=path.name,mime="text/csv",key=str(path))

def metric_row(m,kind="reg"):
    pairs=[("MAE",f"{m['mae']:,.0f}"),("RMSE",f"{m['rmse']:,.0f}"),("R²",f"{m['r2']:.3f}"),("MAPE",f"{m['mape_percent']:.2f}%")] if kind=="reg" else [("Accuracy",f"{m['accuracy']:.1%}"),("Macro F1",f"{m['macro_f1']:.3f}"),("ROC AUC",f"{m['roc_auc_macro_ovr']:.3f}"),("Macro AP",f"{m['average_precision_macro']:.3f}")]
    for c,(k,v) in zip(st.columns(4),pairs): c.metric(k,v,border=True)

page=st.sidebar.radio("Workspace",["Overview","Predict price","Dataset & EDA","Training","Regression evaluation","Price-band classification"])
st.sidebar.caption("PricePredict · Housing ML lab")
run=run_data()
st.title(page if page!="Overview" else "PricePredict")
st.caption("Educational recorded-price estimates in source units. Not a property valuation.")
if run is None and page!="Training":
    st.info("Run python train.py, or use the Training page.")
    st.stop()
try:
    if page=="Overview":
        st.write("Predict house prices with trained scikit-learn regressors, inspect feature relationships, and compare a separate price-band classifier.")
        columns=st.columns(4)
        for c,(k,v) in zip(columns,[("Properties",run["rows"]),("Predictors",len(run["features"])),("Regressors",len(run["regression_models"])),("Held-out rows",run["split_counts"]["test"])]):c.metric(k,v,border=True)
        best=run["best_regressor"]
        st.subheader(f"Validation-selected model · {best.replace('_',' ').title()}")
        metric_row(run["regression_models"][best]["test"])
        chart("regression_test_comparison")
    elif page=="Predict price":
        k=st.selectbox("Regression model",list(run["regression_models"]),index=list(run["regression_models"]).index(run["best_regressor"]),format_func=lambda k:k.replace("_"," ").title())
        st.write("Enter all property measurements and amenities. Area and price use the dataset's unspecified source units.")
        with st.form("property"):
            row={}
            cols=st.columns(3)
            row["area"]=cols[0].number_input("Area (source units)",min_value=1.0,value=4600.0,step=100.0)
            row["bedrooms"]=cols[1].number_input("Bedrooms",min_value=1,value=3,step=1)
            row["bathrooms"]=cols[2].number_input("Bathrooms",min_value=1,value=2,step=1)
            row["stories"]=cols[0].number_input("Stories",min_value=1,value=2,step=1)
            row["parking"]=cols[1].number_input("Parking spaces",min_value=0,value=1,step=1)
            for i,(key,options) in enumerate(CATEGORIES.items()):
                row[key]=cols[i%3].selectbox(key.replace("status"," status").title(),options)
            submit=st.form_submit_button("Estimate price",type="primary")
        if submit:
            sample=make_sample(row)
            estimate=predict(get_model(f"reg_{k}.joblib"),row)
            st.metric("Estimated recorded price (source units)",f"{estimate:,.0f}")
            if estimate<=0: st.warning("The model extrapolated to a nonpositive price; this estimate is not plausible.")
            train_data=pd.read_csv(PROCESSED/"train.csv")
            outside=[key for key in NUMERIC if not train_data[key].min()<=row[key]<=train_data[key].max()]
            if outside: st.warning("Outside training ranges: "+", ".join(outside)+". Estimates may be unreliable.")
            band=get_model("best_band_classifier.joblib")
            p=aligned_proba(band,sample)[0]
            st.subheader("Separate price-band model")
            for idx in np.argsort(p)[::-1]: st.progress(float(p[idx]),text=f"{BANDS[idx]} · {p[idx]:.1%}")
            st.caption("Band probabilities are from a different classifier and need not agree with the regression estimate.")
    elif page=="Dataset & EDA":
        chart("dataset_overview")
        st.dataframe(pd.read_csv(REPORTS/"data_quality.csv"),hide_index=True)
        chart("numeric_relationships"); chart("correlation_heatmap");chart("categorical_relationships")
        chart("validation_feature_importance")
        manifest=pd.read_csv(REPORTS/"split_manifest.csv")
        frame=load_data().assign(row_id=np.arange(run["rows"])).merge(manifest[["row_id","split"]],on="row_id")
        split=st.selectbox("Explore partition",["train","validation","test"])
        st.dataframe(frame[frame.split==split],hide_index=True)
        download(PROCESSED/f"{split}.csv","Download partition")
    elif page=="Training":
        st.write("All model choices and cyclical checkpoints are selected using validation only; the test partition is not used for fitting.")
        epochs=st.slider("Cyclic SGD epochs",16,192,96,16)
        if st.button("Train all models",type="primary"):
            progress=st.progress(0.0)
            with st.spinner("Fitting and evaluating all models…"):
                run=train(epochs=epochs,progress=lambda p:progress.progress(p))
            st.cache_resource.clear()
            st.success("New models, split CSVs and reports saved.")
        if run:
            chart("cyclic_learning");chart("regression_generalization")
            st.dataframe(pd.read_csv(REPORTS/"cyclic_sgd_history.csv"),hide_index=True)
    elif page=="Regression evaluation":
        chart("regression_test_comparison")
        comparison=pd.read_csv(REPORTS/"regression_comparison.csv")
        st.dataframe(comparison[comparison.split=="test"].drop(columns="split"),hide_index=True)
        selected=st.selectbox("Inspect model",list(run["regression_models"]),index=list(run["regression_models"]).index(run["best_regressor"]),format_func=lambda x:x.replace("_"," ").title())
        metric_row(run["regression_models"][selected]["test"])
        chart("reg_"+selected+"_diagnostics")
        chart("regression_error_by_band")
        path=REPORTS/f"reg_{selected}_test_predictions.csv"
        st.dataframe(pd.read_csv(path).sort_values("absolute_error",ascending=False),hide_index=True)
        download(path,"Test predictions CSV")
        download(REPORTS/"best_regression_error_analysis.csv","Selected model error analysis with features")
    else:
        q1,q2=run["band_edges"]
        st.write(f"Train-derived thresholds: Lower ≤ {q1:,.0f}; Middle ≤ {q2:,.0f} and above first cutoff; Upper > {q2:,.0f} source units.")
        st.caption("Classification is a distinct task. Confusion matrices and AUC do not measure continuous price regression.")
        chart("classification_test_comparison")
        k=st.selectbox("Inspect classifier",list(run["band_models"]),index=list(run["band_models"]).index(run["best_band_classifier"]),format_func=lambda x:x.replace("_"," ").title())
        d=json.loads((REPORTS/f"band_{k}_evaluation.json").read_text())
        metric_row(d["metrics"],"classification")
        a,b=st.columns(2)
        with a: chart("band_"+k+"_cm")
        with b: chart("band_"+k+"_cm_norm")
        chart("band_"+k+"_roc_pr")
        st.dataframe(pd.DataFrame(d["per_class"]),hide_index=True)
        path=REPORTS/f"band_{k}_test_predictions.csv"
        st.dataframe(pd.read_csv(path),hide_index=True)
        download(path,"Band predictions and probabilities CSV")
except Exception as exc:
    st.error(f"Check the local project setup: {exc}")
