from __future__ import annotations

import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

st.set_page_config(page_title="IPL Oracle", page_icon="🏏", layout="wide", initial_sidebar_state="expanded")

MODEL_PATH = Path(__file__).resolve().parent / "ipl_rf_model.pkl"
PAGES = ["🏠 Home", "🎯 Match Predictor", "📊 Analytics", "🤖 Model Insights", "🏆 Teams", "📍 Venues", "ℹ️ About"]


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
        :root { --ink:#07131a; --panel:#10252a; --panel-2:#153238; --line:rgba(195,231,218,.15); --muted:#9bb5b2; --green:#7ee2ae; --gold:#f4c95d; --red:#ff8b7b; }
        .stApp { background: radial-gradient(circle at 80% 0%, #173e3c 0, transparent 34%), linear-gradient(135deg,#061116 0%,#0a191d 55%,#071217 100%); color:#f2f7f4; font-family:'DM Sans',sans-serif; }
        [data-testid='stHeader'] { background:transparent; }
        [data-testid='stSidebar'] { background:rgba(5,16,20,.88); border-right:1px solid var(--line); }
        [data-testid='stSidebar'] * { font-family:'DM Sans',sans-serif; }
        h1,h2,h3,h4 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:0 !important; }
        h1 { font-size:clamp(2.3rem,5vw,4.7rem) !important; line-height:1.02 !important; }
        h2 { margin-top:2rem !important; }
        .oracle-mark { font:700 1.22rem 'Space Grotesk',sans-serif; letter-spacing:.02em; color:#f5fbf7; margin:1rem 0 1.5rem; }
        .oracle-mark span { color:var(--gold); }
        .eyebrow { color:var(--green); font-weight:700; font-size:.74rem; letter-spacing:.16em; text-transform:uppercase; }
        .hero { padding:2rem 0 1.5rem; max-width:820px; }
        .hero p { color:var(--muted); font-size:1.08rem; line-height:1.7; max-width:700px; }
        .hero-accent { color:var(--gold); }
        .glass { background:linear-gradient(145deg,rgba(19,50,56,.82),rgba(11,29,34,.72)); border:1px solid var(--line); border-radius:18px; padding:1.35rem; box-shadow:0 18px 55px rgba(0,0,0,.17); }
        .glass h3 { margin:.2rem 0 .45rem; }
        .glass p { color:var(--muted); margin:0; line-height:1.55; }
        .stat-value { color:var(--gold); font:700 1.7rem 'Space Grotesk',sans-serif; }
        .stat-label,.muted { color:var(--muted); font-size:.84rem; }
        .section-label { color:var(--green); font:600 .78rem 'Space Grotesk',sans-serif; letter-spacing:.12em; text-transform:uppercase; margin:2rem 0 .8rem; }
        .winner { background:linear-gradient(120deg,rgba(244,201,93,.18),rgba(126,226,174,.09)); border:1px solid rgba(244,201,93,.43); border-radius:20px; padding:1.7rem; text-align:center; }
        .winner .name { color:var(--gold); font:700 clamp(1.8rem,4vw,3rem) 'Space Grotesk',sans-serif; margin:.3rem 0; }
        .winner .label { color:var(--muted); text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; }
        .pipeline { display:flex; gap:.65rem; align-items:stretch; flex-wrap:wrap; }
        .pipeline-step { flex:1 1 140px; background:rgba(126,226,174,.07); border:1px solid var(--line); border-radius:12px; padding:1rem; color:#e9f5ef; font-weight:600; text-align:center; }
        .pipeline-step small { display:block; color:var(--muted); font-weight:400; margin-top:.35rem; }
        .footer { border-top:1px solid var(--line); color:var(--muted); margin-top:3rem; padding:1.4rem 0 2rem; text-align:center; font-size:.83rem; }
        .footer a { color:var(--green); text-decoration:none; }
        div[data-testid='stMetric'] { background:rgba(16,37,42,.68); border:1px solid var(--line); padding:1rem; border-radius:14px; }
        div[data-testid='stMetricLabel'] { color:var(--muted); }
        .stButton > button, .stFormSubmitButton > button { border-radius:10px; border:1px solid rgba(126,226,174,.35); font-weight:700; min-height:2.7rem; }
        .stButton > button[kind='primary'], .stFormSubmitButton > button { background:var(--gold); color:#101b19; border:0; }
        @media (max-width:640px) { .block-container { padding:1.2rem 1rem 2rem; } .hero { padding-top:.5rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("ipl_rf_model.pkl is missing")
    with MODEL_PATH.open("rb") as model_file:
        bundle = pickle.load(model_file)
    required = {"model", "label_encoders", "feature_cols", "teams", "cities"}
    if not required.issubset(bundle):
        raise ValueError("The model bundle is missing expected metadata")
    return bundle


def model_error() -> None:
    st.error("The prediction engine is unavailable. Please verify that ipl_rf_model.pkl is present and valid.")
    LOGGER.exception("Model bundle could not be loaded")


def derived_metrics(target: float, score: float, overs: float, wickets: int) -> dict[str, float | int]:
    balls = max(0, int((20 - overs) * 6))
    runs_needed = max(0, target - score)
    return {
        "runs_needed": runs_needed,
        "balls_remaining": balls,
        "wickets_remaining": max(0, 10 - wickets),
        "current_run_rate": round(score / max(overs, 0.1), 2),
        "required_run_rate": round((runs_needed * 6) / max(balls, 1), 2),
    }


def predict_winner(input_values: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    model = bundle["model"]
    encoders = bundle["label_encoders"]
    encoded = input_values.copy()
    categorical = ["batting_team", "bowling_team", "city", "toss_winner", "toss_decision"]
    for column in categorical:
        encoder = encoders[column]
        value = encoded[column]
        encoded[column] = encoder.transform([value])[0] if value in encoder.classes_ else 0
    metrics = derived_metrics(input_values["target"], input_values["score"], input_values["overs"], input_values["wickets"])
    encoded.update(metrics)
    encoded["run_rate_diff"] = round(metrics["required_run_rate"] - metrics["current_run_rate"], 2)
    encoded["toss_match_bat"] = int(input_values["toss_winner"] == input_values["batting_team"] and input_values["toss_decision"] == "bat")
    features = pd.DataFrame([encoded])[bundle["feature_cols"]]
    prediction_index = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    winner = encoders["result"].inverse_transform([prediction_index])[0]
    win_probability = round(float(probabilities[prediction_index]) * 100, 2)
    return {"winner": str(winner), "win_probability": win_probability, "lose_probability": round(100 - win_probability, 2), "metrics": metrics}


def validate_inputs(values: dict[str, Any], teams: list[str]) -> list[str]:
    errors = []
    if values["batting_team"] == values["bowling_team"]: errors.append("Batting and bowling teams must be different.")
    if values["target"] <= 0: errors.append("Target score must be positive.")
    if values["score"] < 0: errors.append("Current score cannot be negative.")
    if values["score"] > values["target"]: errors.append("Current score cannot exceed the target.")
    if not 0 <= values["overs"] <= 20: errors.append("Overs completed must be between 0 and 20.")
    if values["score"] > 0 and values["overs"] == 0: errors.append("Overs must be greater than zero when runs have been scored.")
    if not 0 <= values["wickets"] <= 9: errors.append("Wickets out must be between 0 and 9.")
    if values["toss_winner"] not in teams: errors.append("Toss winner must be a supported team.")
    return errors


def metrics_row(metrics: dict[str, Any]) -> None:
    items = [("🏏 Current score", metrics["score"]), ("🎯 Target", metrics["target"]), ("🏃 Runs required", metrics["runs_needed"]), ("⏱ Overs", f"{metrics['overs']:.1f}"), ("⚡ Current RR", f"{metrics['current_run_rate']:.2f}"), ("📈 Required RR", f"{metrics['required_run_rate']:.2f}"), ("🎱 Balls left", metrics["balls_remaining"]), ("🛡 Wickets left", metrics["wickets_remaining"])]
    for start in range(0, len(items), 4):
        columns = st.columns(4)
        for column, (label, value) in zip(columns, items[start:start + 4]): column.metric(label, value)


def probability_chart(result: dict[str, Any], opponent: str) -> None:
    labels = [result["winner"], opponent]
    values = [result["win_probability"], result["lose_probability"]]
    figure = go.Figure(go.Pie(labels=labels, values=values, hole=.68, marker={"colors":["#f4c95d", "#4f7775"]}, textinfo="label+percent", sort=False))
    figure.update_layout(showlegend=False, margin={"t":10,"b":10,"l":10,"r":10}, height=280, paper_bgcolor="rgba(0,0,0,0)", font={"color":"#f2f7f4"})
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})


def render_result(result: dict[str, Any], inputs: dict[str, Any]) -> None:
    opponent = inputs["bowling_team"] if result["winner"] == inputs["batting_team"] else inputs["batting_team"]
    st.markdown(f"<div class='winner'><div class='label'>Predicted winner</div><div class='name'>{result['winner']}</div><div class='muted'>Model confidence · {result['win_probability']:.2f}%</div></div>", unsafe_allow_html=True)
    left, right = st.columns([1, 1])
    with left: probability_chart(result, opponent)
    with right:
        st.markdown("<div class='section-label'>Probability readout</div>", unsafe_allow_html=True)
        st.metric(result["winner"], f"{result['win_probability']:.2f}%")
        st.metric(opponent, f"{result['lose_probability']:.2f}%")
    match_metrics = {**result["metrics"], "score": inputs["score"], "target": inputs["target"], "overs": inputs["overs"]}
    st.markdown("<div class='section-label'>Match situation</div>", unsafe_allow_html=True)
    metrics_row(match_metrics)


def render_history() -> None:
    history = st.session_state.get("history", [])
    st.markdown("<div class='section-label'>Session history</div>", unsafe_allow_html=True)
    if not history:
        st.info("Predictions made in this session will appear here.")
        return
    if st.button("Clear history", key="clear_history"):
        st.session_state.history = []
        st.rerun()
    st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)


def render_home(bundle: dict[str, Any]) -> None:
    st.markdown("<div class='hero'><div class='eyebrow'>Cricket intelligence desk</div><h1>IPL <span class='hero-accent'>ORACLE</span></h1><p>Predict the Match. Read the Game.</p><p>An AI-powered IPL match prediction platform that analyzes match conditions, team information and game situations to estimate the likely winner.</p></div>", unsafe_allow_html=True)
    if st.button("🎯 Start Prediction", type="primary"):
        st.session_state.page = PAGES[1]
        st.rerun()
    st.markdown("<div class='section-label'>The engine at a glance</div>", unsafe_allow_html=True)
    cols = st.columns(3)
    stats = [("Random Forest", f"{getattr(bundle['model'], 'n_estimators', '—')} trees"), ("Input space", f"{len(bundle['feature_cols'])} features"), ("Recorded accuracy", f"{bundle.get('accuracy', 0) * 100:.1f}%")]
    for column, (value, label) in zip(cols, stats):
        with column: st.markdown(f"<div class='glass'><div class='stat-value'>{value}</div><div class='stat-label'>{label}</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>How IPL Oracle works</div>", unsafe_allow_html=True)
    cols = st.columns(3)
    for column, number, title, copy in zip(cols, ["01", "02", "03"], ["Match conditions", "Feature engineering", "AI prediction"], ["Enter the live match situation.", "Derived cricket metrics join team and venue signals.", "Two hundred decision trees vote on the likely result."]):
        with column: st.markdown(f"<div class='glass'><div class='eyebrow'>{number}</div><h3>{title}</h3><p>{copy}</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>Why use IPL Oracle?</div><div class='glass'><p>Fast prediction · Probability-based results · Match situation analysis · Explainable model insights · Session-only history</p></div>", unsafe_allow_html=True)


def render_predictor(bundle: dict[str, Any]) -> None:
    st.title("Match Predictor")
    st.caption("Enter the current match situation and let the model estimate the likely winner.")
    teams, cities = list(bundle["teams"]), list(bundle["cities"])
    with st.form("prediction_form"):
        first, second = st.columns(2)
        with first:
            batting = st.selectbox("Batting team", teams, key="batting_team")
            city = st.selectbox("City", cities, key="city")
            target = st.number_input("Target score", min_value=1, max_value=500, value=180, step=1, key="target")
            overs = st.number_input("Overs completed", min_value=0.0, max_value=20.0, value=14.0, step=0.1, format="%.1f", key="overs")
        with second:
            bowling_options = [team for team in teams if team != batting]
            default_bowling = bowling_options[0] if bowling_options else teams[0]
            bowling = st.selectbox("Bowling team", bowling_options, index=0, key="bowling_team")
            score = st.number_input("Current score", min_value=0, max_value=500, value=120, step=1, key="score")
            wickets = st.number_input("Wickets out", min_value=0, max_value=9, value=4, step=1, key="wickets")
        toss_winner = st.selectbox("Toss winner", [batting, bowling], key="toss_winner")
        toss_decision = st.selectbox("Toss decision", ["bat", "field"], key="toss_decision", format_func=lambda value: value.title())
        submitted = st.form_submit_button("⚡ Predict Winner", type="primary", use_container_width=True)
    if submitted:
        values = {"batting_team": batting, "bowling_team": bowling, "city": city, "target": target, "score": score, "overs": overs, "wickets": wickets, "toss_winner": toss_winner, "toss_decision": toss_decision}
        errors = validate_inputs(values, teams)
        if errors:
            for error in errors: st.error(error)
        else:
            try:
                with st.spinner("Analyzing match conditions..."): result = predict_winner(values, bundle)
                st.session_state.last_prediction = {"result": result, "inputs": values}
                st.session_state.history = st.session_state.get("history", []) + [{"Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), "Batting team": batting, "Bowling team": bowling, "City": city, "Target": target, "Score": score, "Overs": overs, "Wickets": wickets, "Predicted winner": result["winner"], "Win probability": f"{result['win_probability']:.2f}%"}]
            except Exception:
                LOGGER.exception("Prediction failed")
                st.error("Unable to generate prediction. Please verify the match inputs.")
    prediction = st.session_state.get("last_prediction")
    if prediction: render_result(prediction["result"], prediction["inputs"])
    render_history()


def render_analytics(bundle: dict[str, Any]) -> None:
    st.title("Match Analytics")
    prediction = st.session_state.get("last_prediction")
    if not prediction:
        st.info("Make a prediction to unlock match-specific analytics.")
        return
    inputs, result = prediction["inputs"], prediction["result"]
    match_metrics = {**result["metrics"], "score": inputs["score"], "target": inputs["target"], "overs": inputs["overs"]}
    metrics_row(match_metrics)
    left, right = st.columns([1.25, .75])
    with left:
        st.markdown("<div class='section-label'>Run rate comparison</div>", unsafe_allow_html=True)
        chart = pd.DataFrame({"Metric":["Current run rate", "Required run rate"], "Runs per over":[result["metrics"]["current_run_rate"], result["metrics"]["required_run_rate"]]})
        figure = px.bar(chart, x="Runs per over", y="Metric", orientation="h", color="Metric", color_discrete_sequence=["#7ee2ae", "#f4c95d"])
        figure.update_layout(showlegend=False, height=250, margin={"t":10,"b":10,"l":10,"r":10}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color":"#f2f7f4"})
        st.plotly_chart(figure, use_container_width=True, config={"displayModeBar":False})
    with right:
        st.markdown("<div class='section-label'>Match progress</div>", unsafe_allow_html=True)
        progress = min(100, max(0, inputs["score"] / inputs["target"] * 100))
        st.progress(progress / 100, text=f"{progress:.1f}% of target reached")
        delta = result["metrics"]["current_run_rate"] - result["metrics"]["required_run_rate"]
        st.success("Current rate is ahead of the required rate." if delta >= 0 else "Current rate is below the required rate.")
        st.metric("Predicted winner", result["winner"], f"{result['win_probability']:.2f}%")
    st.markdown("<div class='section-label'>Win probability</div>", unsafe_allow_html=True)
    probability_chart(result, inputs["bowling_team"] if result["winner"] == inputs["batting_team"] else inputs["batting_team"])


def render_model_insights(bundle: dict[str, Any]) -> None:
    st.title("Inside the Prediction Engine")
    model = bundle["model"]
    st.write("Multiple decision trees analyze the match conditions and their combined prediction determines the final result.")
    cols = st.columns(3)
    cols[0].metric("Algorithm", type(model).__name__.replace("Classifier", " Classifier"))
    cols[1].metric("Decision trees", getattr(model, "n_estimators", "Unavailable"))
    cols[2].metric("Input features", len(bundle["feature_cols"]))
    st.markdown("<div class='section-label'>Pipeline</div><div class='pipeline'><div class='pipeline-step'>User input<small>Teams, venue, score</small></div><div class='pipeline-step'>Preprocessing<small>Label encoding</small></div><div class='pipeline-step'>Feature engineering<small>Cricket metrics</small></div><div class='pipeline-step'>Random Forest<small>Tree ensemble</small></div><div class='pipeline-step'>Probability<small>Class likelihoods</small></div></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>Features used</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({"Feature": bundle["feature_cols"]}), use_container_width=True, hide_index=True)
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({"Feature": bundle["feature_cols"], "Importance": model.feature_importances_}).sort_values("Importance")
        figure = px.bar(importance, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale=["#315d57", "#f4c95d"])
        figure.update_layout(height=520, margin={"t":10,"b":10,"l":10,"r":10}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color":"#f2f7f4"}, coloraxis_showscale=False)
        st.plotly_chart(figure, use_container_width=True)


def render_teams(bundle: dict[str, Any]) -> None:
    st.title("Supported Teams")
    query = st.text_input("Search teams", placeholder="Type a team name")
    teams = [team for team in bundle["teams"] if query.lower() in team.lower()]
    cols = st.columns(2)
    for index, team in enumerate(teams):
        initials = "".join(part[0] for part in team.split()[:3])
        with cols[index % 2]: st.markdown(f"<div class='glass' style='margin-bottom:1rem'><div class='stat-value'>{initials}</div><h3>{team}</h3><p>Available in the trained model</p></div>", unsafe_allow_html=True)


def render_venues(bundle: dict[str, Any]) -> None:
    st.title("Supported Venues")
    st.caption("Cities represented in the trained model's venue encoder.")
    cols = st.columns(3)
    for index, city in enumerate(bundle["cities"]):
        with cols[index % 3]: st.markdown(f"<div class='glass' style='margin-bottom:1rem'><div class='eyebrow'>Venue {index + 1:02d}</div><h3>📍 {city}</h3><p>Supported match location</p></div>", unsafe_allow_html=True)


def render_about(bundle: dict[str, Any]) -> None:
    st.title("About IPL Oracle")
    st.write("IPL Oracle is a machine learning based IPL match prediction application. It uses the existing trained model from this project to estimate match outcomes from match conditions.")
    st.markdown("<div class='section-label'>Technology</div><div class='glass'><p>Python · Streamlit · pandas · NumPy · scikit-learn · Random Forest · Plotly</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>Project workflow</div><div class='pipeline'><div class='pipeline-step'>Dataset</div><div class='pipeline-step'>Preprocessing</div><div class='pipeline-step'>Feature engineering</div><div class='pipeline-step'>Model training</div><div class='pipeline-step'>Prediction</div><div class='pipeline-step'>Streamlit interface</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>Limitations</div><div class='glass'><p>Predictions are analytical estimates generated by a machine learning model and are not guaranteed match outcomes.<br><br>Model performance depends on the quality, representativeness and recency of the training data. This repository documents the training dataset as synthetic and IPL-style, so results should be treated as a portfolio demonstration rather than live betting advice.</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-label'>Source</div>", unsafe_allow_html=True)
    st.link_button("View project on GitHub", "https://github.com/n-k08/IPL-Match-Predictor")


def main() -> None:
    inject_css()
    try:
        bundle = load_model_bundle()
    except Exception:
        model_error()
        return
    if "history" not in st.session_state: st.session_state.history = []
    if "page" not in st.session_state: st.session_state.page = PAGES[0]
    with st.sidebar:
        st.markdown("<div class='oracle-mark'>🏏 IPL <span>ORACLE</span></div>", unsafe_allow_html=True)
        st.caption("Predict the Match. Read the Game.")
        st.session_state.page = st.radio("Navigate", PAGES, index=PAGES.index(st.session_state.page), label_visibility="collapsed")
        st.divider()
        st.caption(f"{len(bundle['feature_cols'])} features · {getattr(bundle['model'], 'n_estimators', '—')} trees")
    page = st.session_state.page
    if page == PAGES[0]: render_home(bundle)
    elif page == PAGES[1]: render_predictor(bundle)
    elif page == PAGES[2]: render_analytics(bundle)
    elif page == PAGES[3]: render_model_insights(bundle)
    elif page == PAGES[4]: render_teams(bundle)
    elif page == PAGES[5]: render_venues(bundle)
    else: render_about(bundle)
    st.markdown("<div class='footer'><strong>IPL ORACLE</strong><br>Machine Learning × Cricket Analytics<br><br>Built with Python · Streamlit · scikit-learn · <a href='https://github.com/n-k08/IPL-Match-Predictor' target='_blank'>GitHub</a></div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
