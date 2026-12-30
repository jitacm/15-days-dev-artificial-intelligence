"""Launch the AnomalyWatch Streamlit interface from the project directory."""

import streamlit as st
import pandas as pd
import plotly.express as px
from src.visualization import start, metrics, art
from src.data_loader import load, FEATURES
from src.preprocessing import split
from src.anomaly_detector import fit
from src.prediction import score, inspect
from src.evaluation import evaluate, failure_modes
from src.review import queue, queue_modes, reference, workload


@st.cache_resource
def trained(train, rate):
    return fit(train, rate)


page = start()
state = st.session_state
try:
    df = st.cache_data(load)()
    train, test = split(df)
    state.setdefault("rate", 0.04)
    if page == 2:
        with st.form("settings"):
            rate = st.slider("Training contamination", 0.01, 0.2, state.rate, 0.01)
            if st.form_submit_button("Train model"):
                state.rate = rate
    with st.spinner("Fitting reference forest…"):
        model = trained(train, state.rate)
        out = score(model, test)
    st.caption(
        f"AI4I 2020 · Synthetic records · Fitted on {len(train):,} rows · {state.rate:.1%} contamination · Alerts refer to the last {len(test):,} rows"
    )
    if page == 0:
        metrics(
            {
                "Total records": len(df),
                "Sensors": len(FEATURES),
                "Normal": int((~out.flag).sum()),
                "Unusual": int(out.flag.sum()),
                "Alert rate": f"{out.flag.mean():.2%}",
            }
        )
        a, b = st.columns([2, 1])
        with a:
            art()
        with b:
            st.subheader("Reference profile")
            st.write(
                "The forest isolates unusual sensor combinations. Inspect a reading or compare alerts with recorded failure labels."
            )
            st.success("Forest trained")
    elif page == 1:
        sensor = st.selectbox("Measurement", FEATURES)
        st.plotly_chart(px.histogram(df, x=sensor, color_discrete_sequence=["#0F766E"]))
        st.dataframe(
            df[FEATURES].describe().T.assign(missing=df[FEATURES].isna().sum())
        )
        st.plotly_chart(
            px.imshow(
                df[FEATURES].corr(),
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
            )
        )
        st.dataframe(df)
    elif page == 2:
        flags = out[out.flag]
        st.write(
            f"{len(flags)} held-out alerts at {state.rate:.1%} training contamination. Higher settings move the cutoff toward more common readings."
        )
        st.plotly_chart(px.histogram(out, x="score", color="flag"))
        st.plotly_chart(
            px.scatter(
                out,
                x=FEATURES[2],
                y=FEATURES[3],
                color="flag",
                hover_data=["UDI", "score"],
                color_discrete_map={True: "#DC2626", False: "#0F766E"},
            )
        )
        st.dataframe(flags)
        if len(flags):
            with st.expander("Inspect alert"):
                st.write(flags.set_index("UDI").loc[[st.selectbox("UDI", flags.UDI)]])
        st.subheader("Review queue")
        checks = st.number_input("Readings you can check", 1, len(out), 50, 10)
        waiting = queue(out, reference(train), checks)
        st.dataframe(
            waiting,
            column_config={
                "Score": st.column_config.NumberColumn(format="%.3f"),
                "Deviation": st.column_config.NumberColumn(format="%+.1f"),
            },
        )
        st.caption(
            "The most unusual readings come first, including some below the alert cutoff. Deviation compares one sensor with its training median, in robust standard deviations. It is a starting point for a check, not the reason for the score."
        )
        st.download_button(
            "Download queue",
            waiting.to_csv().encode("utf-8"),
            f"review-queue-{checks}.csv",
            "text/csv",
        )
    elif page == 3:
        with st.form("reading"):
            values = [
                st.number_input(f, value=float(train[f].median())) for f in FEATURES
            ]
            submitted = st.form_submit_button("Inspect reading")
        if submitted:
            result = inspect(model, values)
            st.dataframe(result)
            st.write(
                "Review unusual reading"
                if result.flag.iloc[0]
                else "Within the fitted range"
            )
            st.caption(
                "Positive scores cross the alert cutoff. Magnitude is a margin, not a failure probability."
            )
        else:
            art(True)
    else:
        report, cm = evaluate(out)
        metrics(report)
        st.write(
            f"{len(out)} evaluation rows · {out['Machine failure'].sum()} labeled failures. A failure can look typical."
        )
        st.plotly_chart(
            px.imshow(
                cm,
                text_auto=True,
                x=["Normal", "Alert"],
                y=["No failure", "Failure"],
                labels=dict(x="Detector", y="Recorded"),
            )
        )
        st.subheader("Recall by failure mode")
        st.dataframe(
            failure_modes(out),
            column_config={"Recall": st.column_config.NumberColumn(format="%.3f")},
        )
        st.caption(
            "None means the held-out rows contain no failure of that mode. One failure can have several modes or none, so the rows need not add up to the total."
        )
        st.subheader("Failures found by queue length")
        checks = st.slider("Readings checked", 10, 500, 100, 10)
        rates = {
            name: st.column_config.NumberColumn(format="%.3f")
            for name in ("Precision", "Recall", "Lift")
        }
        st.dataframe(
            workload(out, [int(out.flag.sum()) or 1, 50, 100, 200, 400, checks]),
            column_config=rates,
        )
        st.write(f"Failure modes in the first {checks} readings")
        st.dataframe(queue_modes(out, checks), column_config=rates)
        st.caption(
            "Lift compares precision with checking rows at random, which gives 1. These figures use the held-out labels, so they describe this holdout and are not a tuned setting. Contamination moves the alert cutoff but not the order of the queue."
        )
except Exception as exc:
    st.error(f"Check the local data, dependencies and model setup in README.md. {exc}")
