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
    footer {visibility: hidden;}
    .hero {background: radial-gradient(circle at 88% 15%, rgba(245,166,35,0.25), transparent 42%),
                       linear-gradient(135deg, #0b1d2e 0%, #12354f 60%, #1b4a6b 100%);
           border: 1px solid rgba(245,166,35,0.35); padding: 30px 34px; border-radius: 18px; margin-bottom: 16px;}
    .hero .tag {letter-spacing: 0.2em; color: #f5a623; font-weight: 600; font-size: 0.72rem;}
    .hero h1 {margin: 6px 0 6px 0; font-size: 2.3rem; color: #ffffff; letter-spacing: -0.5px;}
    .hero p {color: #b8cddd; margin: 0 0 16px 0; max-width: 720px;}
    .badge {display: inline-block; border: 1px solid rgba(245,166,35,0.6); color: #f5c76b;
            padding: 4px 12px; border-radius: 999px; font-size: 0.78rem; margin-right: 8px;}
    .kpi {background: #12293f; border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 14px 18px;}
    .kpi .v {font-size: 1.7rem; font-weight: 700; color: #f5a623;}
    .kpi .l {font-size: 0.8rem; color: #9db4c6;}
    .chip {display: inline-block; background: #12293f; border: 1px solid rgba(255,255,255,0.12);
           color: #e8eef4; padding: 4px 14px; border-radius: 999px; font-size: 0.85rem; margin: 6px 8px 6px 0;}
    .verdict {padding: 14px 18px; border-radius: 12px; font-size: 1.02rem; margin: 6px 0 10px 0;}
    .good {background: #0f3d2e; border-left: 5px solid #1fa463; color: #d9f5e6;}
    .bad {background: #4a1a1f; border-left: 5px solid #d64545; color: #fbdcdc;}
    .step {background: #12293f; color: #e8eef4; padding: 10px 14px; border-radius: 10px; margin-bottom: 8px;
           border-left: 4px solid #f5a623; display: flex; align-items: center;}
    .step .n {background: #f5a623; color: #0b1d2e; font-weight: 700; border-radius: 50%; width: 24px; height: 24px;
              display: inline-flex; align-items: center; justify-content: center; margin-right: 12px; font-size: 0.8rem;}
    </style>
    <div class="hero">
      <div class="tag">MACHINE LEARNING · EXPLAINABLE PREDICTION</div>
      <h1>Titanic Survival Analyst</h1>
      <p>Describe a passenger and the model estimates their survival odds, then shows the exact rules behind the decision.</p>
      <span class="badge">Decision Tree · depth 4</span>
      <span class="badge">scikit-learn</span>
      <span class="badge">Streamlit · Plotly</span>
    </div>
    """,
    unsafe_allow_html=True,
)

kpis = [("79.7%", "Test accuracy"), ("+20.3 pts", "Gain over 59.4% baseline"),
        ("714", "Passengers analysed"), ("143", "Unseen test passengers")]
for col, (value, label) in zip(st.columns(4), kpis):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)
st.write("")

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
    BASE_RATE = 0.406  # overall survival rate in the training data
    st.markdown(
        f'<span class="chip">Class {pclass}</span><span class="chip">{sex.title()}</span>'
        f'<span class="chip">{age} years</span><span class="chip">£{fare} fare</span>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([1, 1])
    with left:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=chance * 100,
                number={"suffix": "%", "valueformat": ".1f", "font": {"size": 54, "color": "#f5a623"}},
                title={"text": "Estimated chance of survival"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#f5a623", "thickness": 0.35},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 40], "color": "rgba(214,69,69,0.30)"},
                        {"range": [40, 60], "color": "rgba(245,166,35,0.22)"},
                        {"range": [60, 100], "color": "rgba(31,164,99,0.30)"},
                    ],
                    "threshold": {"line": {"color": "#ffffff", "width": 3}, "value": 50},
                },
            )
        )
        gauge.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=10))
        st.plotly_chart(gauge, width="stretch")
        if chance >= 0.5:
            st.markdown('<div class="verdict good"><b>Likely to survive.</b> The model puts this passenger above the 50% line.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="verdict bad"><b>Likely not to survive.</b> The model puts this passenger below the 50% line.</div>', unsafe_allow_html=True)
        st.metric("Versus the average passenger (40.6%)", f"{chance:.1%}", f"{(chance - BASE_RATE) * 100:+.1f} pts")
    with right:
        st.subheader("How the model decided")
        st.caption("The exact rules this passenger followed through the decision tree.")
        tree = model.tree_
        steps = 0
        for nid in model.decision_path(row).indices:
            if tree.children_left[nid] == tree.children_right[nid]:
                continue
            steps += 1
            name = FEATURES[tree.feature[nid]]
            thr = tree.threshold[nid]
            val = row.iloc[0][name]
            if name == "sex":
                text = f"Sex is <b>{sex}</b>"
            elif val <= thr:
                text = f"{LABELS[name]} <b>{val:g}</b> is at most {thr:.1f}"
            else:
                text = f"{LABELS[name]} <b>{val:g}</b> is above {thr:.1f}"
            st.markdown(f'<div class="step"><span class="n">{steps}</span><span>{text}</span></div>', unsafe_allow_html=True)
        leaf = model.apply(row)[0]
        counts = tree.value[leaf][0]
        st.info(
            f"This path matched **{int(tree.n_node_samples[leaf])} training passengers**, "
            f"of whom **{counts[1] / counts.sum():.0%}** survived."
        )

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
    imp = pd.Series(model.feature_importances_, index=[LABELS[f] for f in FEATURES]).sort_values()
    bar = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#f5a623"))
    bar.update_layout(title="Which inputs matter most", xaxis_title="Importance", height=300,
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(bar, width="stretch")

    cm = [[72, 13], [16, 42]]
    heat = go.Figure(go.Heatmap(z=cm, x=["Predicted died", "Predicted survived"],
                                y=["Actually died", "Actually survived"], text=cm,
                                texttemplate="%{text}", textfont={"size": 22},
                                colorscale=[[0, "#12293f"], [1, "#f5a623"]], showscale=False))
    heat.update_yaxes(autorange="reversed")
    heat.update_layout(title="Confusion matrix (143 test passengers)", height=330,
                       margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(heat, width="stretch")
    st.caption("The model found 42 of the 58 real survivors (72% recall), and 42 of its 55 'survived' predictions were right (76% precision).")

with tab4:
    st.subheader("About this app")
    st.write(
        "A decision tree classifier (scikit-learn, max depth 4) trained on the Titanic passenger "
        "dataset from seaborn. Rows with a missing age were dropped, leaving 714 passengers, "
        "split 80/20 into training and test sets."
    )
    st.write("**Limitations:** small dataset, only four inputs, a single train/test split, and 177 passengers removed for missing age.")
    st.caption("Educational example. It describes a historical dataset and is not advice.")
