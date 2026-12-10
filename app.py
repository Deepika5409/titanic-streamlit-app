import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
LABELS = {"pclass": "Ticket class", "sex": "Sex", "age": "Age", "fare": "Fare"}

st.set_page_config(page_title="Titanic Survival AI Analyst", page_icon="🚢", layout="wide")

st.markdown(
    """
    <style>
    .hero {background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
           padding: 28px 32px; border-radius: 16px; color: #ffffff; margin-bottom: 18px;}
    .hero h1 {margin: 0; font-size: 2rem; color: #ffffff;}
    .hero p {margin: 6px 0 12px 0; color: #cfe3ee;}
    .badge {display: inline-block; background: rgba(255,255,255,0.14); color: #ffffff;
            padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; margin-right: 8px;}
    .verdict {padding: 16px 18px; border-radius: 12px; font-size: 1.05rem; color: #0b1f2a;}
    .good {background: #d6f5e3; border-left: 6px solid #1fa463;}
    .bad {background: #fde2e2; border-left: 6px solid #d64545;}
    .step {background: #f1f5f9; color: #0b1f2a; padding: 10px 14px; border-radius: 10px;
           margin-bottom: 8px; border-left: 4px solid #2c5364;}
    </style>
    <div class="hero">
      <h1>🚢 Titanic Survival AI Analyst</h1>
      <p>Enter a passenger profile and the model estimates survival odds and shows the rules behind its decision.</p>
      <span class="badge">Decision Tree · depth 4</span>
      <span class="badge">79.7% test accuracy</span>
      <span class="badge">Trained on 714 passengers</span>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


try:
    model = load_model()
except FileNotFoundError:
    st.error("The model file is missing. Please add model.joblib next to app.py.")
    st.stop()

with st.sidebar:
    st.header("Passenger profile")
    with st.form("profile"):
        pclass = st.selectbox("Ticket class", [1, 2, 3], index=0)
        sex = st.radio("Sex", ["female", "male"], horizontal=True)
        age = st.slider("Age (years)", 1, 80, 30)
        fare = st.slider("Fare paid (GBP)", 0, 300, 60)
        run = st.form_submit_button("Run analysis", width="stretch")
    st.caption("Change the inputs and press Run analysis.")


def make_row(c, s, a, f):
    return pd.DataFrame([[c, 1 if s == "female" else 0, a, f]], columns=FEATURES)


try:
    row = make_row(pclass, sex, age, fare)
    chance = float(model.predict_proba(row)[0][1])
except Exception:
    st.error("Something went wrong with these inputs. Please change them and try again.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Prediction", "What-if analysis", "Model insights", "About"])

with tab1:
    left, right = st.columns([1, 1])
    with left:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=chance * 100,
                number={"suffix": "%"},
                title={"text": "Estimated chance of survival"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2c5364"},
                    "steps": [
                        {"range": [0, 40], "color": "#fde2e2"},
                        {"range": [40, 60], "color": "#fff4d6"},
                        {"range": [60, 100], "color": "#d6f5e3"},
                    ],
                    "threshold": {"line": {"color": "#222", "width": 3}, "value": 50},
                },
            )
        )
        gauge.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
        st.plotly_chart(gauge, width="stretch")
        if chance >= 0.5:
            st.markdown('<div class="verdict good"><b>Likely to survive.</b> The model puts this passenger above the 50% line.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="verdict bad"><b>Likely not to survive.</b> The model puts this passenger below the 50% line.</div>', unsafe_allow_html=True)
    with right:
        st.subheader("How the model decided")
        st.caption("The exact rules this passenger followed through the decision tree.")
        tree = model.tree_
        for nid in model.decision_path(row).indices:
            if tree.children_left[nid] == tree.children_right[nid]:
                continue
            name = FEATURES[tree.feature[nid]]
            thr = tree.threshold[nid]
            val = row.iloc[0][name]
            if name == "sex":
                text = f"Sex is <b>{sex}</b>"
            elif val <= thr:
                text = f"{LABELS[name]} <b>{val:g}</b> is at most {thr:.1f}"
            else:
                text = f"{LABELS[name]} <b>{val:g}</b> is above {thr:.1f}"
            st.markdown(f'<div class="step">{text}</div>', unsafe_allow_html=True)
        st.metric("Final survival probability", f"{chance:.0%}")

with tab2:
    st.subheader("What if the passenger were a different age or class?")
    st.caption(f"Sex ({sex}) and fare (£{fare}) are held fixed; age and ticket class vary.")
    ages = list(range(1, 81))
    fig = go.Figure()
    for c in [1, 2, 3]:
        probs = [float(model.predict_proba(make_row(c, sex, a, fare))[0][1]) * 100 for a in ages]
        fig.add_trace(go.Scatter(x=ages, y=probs, mode="lines", name=f"Class {c}"))
    fig.add_trace(go.Scatter(x=[age], y=[chance * 100], mode="markers", name="Current passenger",
                             marker=dict(size=12, color="#d64545")))
    fig.update_layout(xaxis_title="Age (years)", yaxis_title="Survival chance (%)",
                      yaxis=dict(range=[0, 100]), height=420, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

with tab3:
    c1, c2, c3 = st.columns(3)
    c1.metric("Test accuracy", "79.7%")
    c2.metric("Baseline (always 'died')", "59.4%")
    c3.metric("Test passengers", "143")
    st.subheader("Which inputs matter most")
    imp = pd.Series(model.feature_importances_, index=[LABELS[f] for f in FEATURES]).sort_values()
    bar = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#2c5364"))
    bar.update_layout(xaxis_title="Importance", height=300, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(bar, width="stretch")
    st.subheader("Confusion matrix (test set)")
    cm = pd.DataFrame([[72, 13], [16, 42]], index=["Actually died", "Actually survived"],
                      columns=["Predicted died", "Predicted survived"])
    st.dataframe(cm, width="stretch")

with tab4:
    st.subheader("About this app")
    st.write(
        "A decision tree classifier (scikit-learn, max depth 4) trained on the Titanic passenger "
        "dataset from seaborn. Rows with a missing age were dropped, leaving 714 passengers, "
        "split 80/20 into training and test sets."
    )
    st.write("**Limitations:** small dataset, only four inputs, a single train/test split, and 177 passengers removed for missing age.")
    st.caption("Educational example. It describes a historical dataset and is not advice.")
