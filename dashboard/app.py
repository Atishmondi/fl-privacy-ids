"""
FL-Privacy-IDS — Research Dashboard
Visualizes federated learning experiments on UNSW-NB15.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json
import glob
import os
import numpy as np

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="FL-Privacy-IDS",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Algorithm palette — Apple system colors, slightly muted
COLORS = {
    "FedAvg":  "#0A84FF",
    "FedProx": "#30D158",
    "FedOpt":  "#FF9F0A",
    "FedNova": "#FF453A",
}

ALGO_ORDER = ["FedAvg", "FedProx", "FedOpt", "FedNova"]

# ─────────────────────────────────────────────
# Custom CSS — Apple-inspired dark minimal
# ─────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Root overrides */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Dark background */
    .stApp {
        background-color: #0d0d0d;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1a1a1a;
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    section[data-testid="stSidebar"] .stRadio label {
        font-weight: 400;
        font-size: 0.95rem;
        letter-spacing: -0.01em;
        padding: 0.45rem 0;
    }

    /* Headers */
    h1, h2, h3, h4 {
        font-family: 'Inter', -apple-system, sans-serif !important;
        letter-spacing: -0.03em !important;
        font-weight: 600 !important;
    }
    h1 { font-size: 2.4rem !important; }
    h2 { font-size: 1.5rem !important; color: #e0e0e0 !important; }
    h3 { font-size: 1.15rem !important; color: #a0a0a0 !important; }

    /* Body text */
    p, li, span, div {
        color: #cccccc;
        letter-spacing: -0.01em;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        color: #888 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.9rem !important;
        font-weight: 600 !important;
        color: #f5f5f7 !important;
        letter-spacing: -0.03em;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.8rem !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: transparent;
        border-bottom: 1px solid rgba(255,255,255,0.08);
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Inter', sans-serif;
        font-size: 0.88rem;
        font-weight: 500;
        color: #777;
        padding: 0.7rem 1.3rem;
        border-radius: 0;
        background: transparent;
        border-bottom: 2px solid transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #f5f5f7 !important;
        border-bottom: 2px solid #f5f5f7 !important;
        background: transparent !important;
    }

    /* Divider */
    hr {
        border-color: rgba(255,255,255,0.06) !important;
        margin: 2rem 0 !important;
    }

    /* DataFrame */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Hide Streamlit branding but keep header for sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 500;
        font-size: 0.92rem;
        color: #bbb;
    }

    /* Selectbox / Radio */
    .stSelectbox label, .stRadio label, .stMultiSelect label {
        font-size: 0.82rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    /* Caption text */
    .caption-text {
        font-size: 0.78rem;
        color: #666;
        margin-top: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Plotly theme helper
# ─────────────────────────────────────────────

def apply_chart_theme(fig, height=420):
    """Apply a clean dark theme to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, sans-serif", size=12, color="#aaa"),
        title=dict(font=dict(size=16, color="#e0e0e0"), x=0, xanchor="left"),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#aaa"),
            orientation="h",
            y=-0.18,
            x=0.5,
            xanchor="center",
        ),
        margin=dict(l=48, r=24, t=56, b=64),
        height=height,
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            linecolor="rgba(255,255,255,0.1)",
            tickfont=dict(size=11, color="#777"),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.04)",
            zeroline=False,
            linecolor="rgba(255,255,255,0.1)",
            tickfont=dict(size=11, color="#777"),
        ),
        hoverlabel=dict(
            bgcolor="#1c1c1e",
            bordercolor="rgba(255,255,255,0.1)",
            font=dict(family="Inter", size=12, color="#f5f5f7"),
        ),
    )
    return fig


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────

@st.cache_data
def load_all_data():
    base = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base, "..", "results")

    if not os.path.isdir(results_dir):
        st.error("Cannot find results/ folder. Run from the project root.")
        st.stop()

    def load_json(name):
        with open(os.path.join(results_dir, name), "r") as f:
            return json.load(f)

    def load_csvs(pattern):
        files = sorted(glob.glob(os.path.join(results_dir, pattern)))
        if not files:
            return pd.DataFrame()
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    return {
        "baseline_json": load_json("baseline_summary.json"),
        "noniid_json":   load_json("noniid_summary.json"),
        "dp_json":       load_json("dp_summary.json"),
        "baseline":      load_csvs("*baseline_iid*.csv"),
        "noniid":        load_csvs("*noniid*.csv"),
        "dp":            load_csvs("*dp*.csv"),
    }


# ─────────────────────────────────────────────
# PAGE 1 — Overview
# ─────────────────────────────────────────────

def page_overview(data):
    st.markdown("## FL-Privacy-IDS")
    st.markdown(
        "A comparative study of federated intrusion detection with "
        "differential privacy under non-IID conditions."
    )

    st.markdown("---")

    # Key numbers
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("FL Algorithms", "4")
    c2.metric("Privacy Budgets", "5")
    c3.metric("Non-IID Splits", "3")
    c4.metric("Communication Rounds", "150")

    st.markdown("")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Training Samples", "82,332")
    c6.metric("Test Samples", "175,341")
    c7.metric("Features", "42")
    c8.metric("Classes", "2")

    st.markdown("---")

    st.markdown("### Experiment Matrix")
    matrix_data = {
        "Experiment": [
            "E1 — Baseline IID",
            "E2 — Non-IID",
            "E3 — Differential Privacy",
        ],
        "Variables": [
            "4 algorithms, 150 rounds",
            "3 Dirichlet alphas (0.3, 0.5, 1.0)",
            "5 per-round epsilon values (0.1, 0.5, 1, 10, inf)",
        ],
        "Total Runs": ["4", "12", "20"],
        "Status": ["Complete", "Complete", "Complete"],
    }
    st.dataframe(
        pd.DataFrame(matrix_data),
        width="stretch",
        hide_index=True,
    )

    st.markdown("---")

    st.markdown("### Model Architecture")
    arch_cols = st.columns([2, 1])
    with arch_cols[0]:
        st.code(
            "Input(42) → 512 → 256 → 128 → 64 → 2\n"
            "GroupNorm(8) + ReLU + Dropout(0.3) per hidden layer",
            language=None,
        )
    with arch_cols[1]:
        st.metric("Parameters", "196,418")
        st.metric("Model Size", "0.75 MB")


# ─────────────────────────────────────────────
# PAGE 2 — EDA
# ─────────────────────────────────────────────

def page_eda(data):
    st.markdown("## Dataset Overview")
    st.markdown("UNSW-NB15 — binary network intrusion classification.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure(go.Pie(
            labels=["Normal", "Attack"],
            values=[37000, 45332],
            marker=dict(colors=["#0A84FF", "#FF453A"]),
            hole=0.55,
            textinfo="label+percent",
            textfont=dict(size=13, color="#f5f5f7"),
            hovertemplate="%{label}: %{value:,} samples<extra></extra>",
        ))
        fig.update_layout(
            title="Class Distribution (Train)",
            showlegend=False,
        )
        apply_chart_theme(fig, height=370)
        st.plotly_chart(fig, width="stretch")

    with col2:
        fig = go.Figure(go.Bar(
            x=["Train", "Test"],
            y=[82332, 175341],
            marker=dict(
                color=["#0A84FF", "#30D158"],
                cornerradius=6,
            ),
            text=["82,332", "175,341"],
            textposition="outside",
            textfont=dict(size=13, color="#ccc"),
            hovertemplate="%{x}: %{y:,} samples<extra></extra>",
        ))
        fig.update_layout(title="Dataset Split")
        apply_chart_theme(fig, height=370)
        fig.update_yaxes(range=[0, 210000])
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    st.markdown("### Preprocessing Pipeline")
    p1, p2, p3 = st.columns(3)
    p1.markdown("**Dropped**\n\n`id`, `attack_cat`")
    p2.markdown("**Encoded**\n\n`proto`, `service`, `state` — label encoded")
    p3.markdown("**Scaled**\n\nStandardScaler applied to all 42 features")


# ─────────────────────────────────────────────
# PAGE 3 — Baseline
# ─────────────────────────────────────────────

def late_mean(sub):
    """Mean accuracy over the last 10 checkpoints; the best round is picked on the test set."""
    return sub.sort_values("round")["accuracy"].tail(10).mean()


def page_baseline(data):
    st.markdown("## Baseline Results")
    st.markdown("IID data distribution — 20 clients, 150 communication rounds.")

    st.markdown("---")

    df = data["baseline"]

    cols = st.columns(4)
    for col, algo in zip(cols, ALGO_ORDER):
        sub = df[df["algorithm"] == algo]
        peak = sub.loc[sub["accuracy"].idxmax()]
        col.metric(algo, f"{late_mean(sub):.2f}%",
                   delta=f"Peak {peak['accuracy']:.2f}% at round {int(peak['round'])}", delta_color="off")
    st.caption("Mean accuracy over the last 10 checkpoints (rounds 105 to 150).")

    st.markdown("---")

    # Tabs: Accuracy | Loss | Composite
    tab_acc, tab_loss, tab_comp = st.tabs(["Accuracy", "Loss", "Composite Score"])

    with tab_acc:
        fig = go.Figure()
        for algo in ALGO_ORDER:
            subset = df[df["algorithm"] == algo].sort_values("round")
            fig.add_trace(go.Scatter(
                x=subset["round"], y=subset["accuracy"],
                name=algo, mode="lines",
                line=dict(color=COLORS[algo], width=2),
                hovertemplate=f"{algo}<br>Round %{{x}}<br>Accuracy: %{{y:.2f}}%<extra></extra>",
            ))
        fig.update_layout(
            title="Accuracy Over Communication Rounds",
            xaxis_title="Round",
            yaxis_title="Accuracy (%)",
        )
        apply_chart_theme(fig, height=460)
        st.plotly_chart(fig, width="stretch")

    with tab_loss:
        fig = go.Figure()
        for algo in ALGO_ORDER:
            subset = df[df["algorithm"] == algo].sort_values("round")
            fig.add_trace(go.Scatter(
                x=subset["round"], y=subset["loss"],
                name=algo, mode="lines",
                line=dict(color=COLORS[algo], width=2),
                hovertemplate=f"{algo}<br>Round %{{x}}<br>Loss: %{{y:.4f}}<extra></extra>",
            ))
        fig.update_layout(
            title="Loss Over Communication Rounds",
            xaxis_title="Round",
            yaxis_title="Loss",
        )
        apply_chart_theme(fig, height=460)
        st.plotly_chart(fig, width="stretch")

    with tab_comp:
        fig = go.Figure()
        for algo in ALGO_ORDER:
            subset = df[df["algorithm"] == algo].sort_values("round")
            fig.add_trace(go.Scatter(
                x=subset["round"], y=subset["composite"],
                name=algo, mode="lines",
                line=dict(color=COLORS[algo], width=2),
                hovertemplate=f"{algo}<br>Round %{{x}}<br>Composite: %{{y:.2f}}<extra></extra>",
            ))
        fig.update_layout(
            title="Composite Score Over Rounds",
            xaxis_title="Round",
            yaxis_title="Composite (0.3F1 + 0.25P + 0.25R + 0.2A)",
        )
        apply_chart_theme(fig, height=460)
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    # Summary table
    with st.expander("Detailed Summary Table"):
        summary_df = pd.DataFrame(data["baseline_json"])
        st.dataframe(
            summary_df[["algorithm", "best_accuracy", "best_f1", "best_precision",
                         "best_recall", "best_composite", "best_round", "train_time", "type"]],
            width="stretch",
            hide_index=True,
        )


# ─────────────────────────────────────────────
# PAGE 4 — Non-IID
# ─────────────────────────────────────────────

def page_noniid(data):
    st.markdown("## Non-IID Analysis")
    st.markdown("Dirichlet-based heterogeneous data partitioning across 20 clients.")

    st.markdown("---")

    df = data["noniid"]
    if df.empty:
        st.warning("No Non-IID data found.")
        return

    # Parse alpha from experiment column
    def get_alpha(exp):
        for a in ["0.3", "0.5", "1.0"]:
            if f"alpha{a}" in exp:
                return float(a)
        return None
    df["alpha"] = df["experiment"].apply(get_alpha)

    # Interactive alpha selector
    alpha_val = st.select_slider(
        "Dirichlet Alpha",
        options=[1.0, 0.5, 0.3],
        value=1.0,
        format_func=lambda x: f"α = {x}  {'(mild)' if x == 1.0 else '(moderate)' if x == 0.5 else '(strong)'}",
    )

    df_sel = df[df["alpha"] == alpha_val]

    # Headline metrics for selected alpha
    st.markdown("")
    cols = st.columns(4)
    for i, algo in enumerate(ALGO_ORDER):
        sub = df_sel[df_sel["algorithm"] == algo]
        if sub.empty:
            cols[i].metric(algo, "—")
        else:
            best = sub["accuracy"].max()
            best_rnd = int(sub.loc[sub["accuracy"].idxmax(), "round"])
            late = late_mean(sub)
            cols[i].metric(algo, f"{late:.2f}%", delta=f"Peak {best:.2f}% at round {best_rnd}", delta_color="off")

    st.markdown("---")

    tab_curve, tab_compare = st.tabs(["Round-by-Round", "Cross-Alpha Comparison"])

    with tab_curve:
        fig = go.Figure()
        for algo in ALGO_ORDER:
            subset = df_sel[df_sel["algorithm"] == algo].sort_values("round")
            fig.add_trace(go.Scatter(
                x=subset["round"], y=subset["accuracy"],
                name=algo, mode="lines",
                line=dict(color=COLORS[algo], width=2),
                hovertemplate=f"{algo}<br>Round %{{x}}<br>Accuracy: %{{y:.2f}}%<extra></extra>",
            ))
        fig.update_layout(
            title=f"Accuracy at α = {alpha_val}",
            xaxis_title="Round",
            yaxis_title="Accuracy (%)",
        )
        apply_chart_theme(fig, height=460)
        st.plotly_chart(fig, width="stretch")

    with tab_compare:
        # Late-round accuracy per algo per alpha
        agg = df.groupby(["algorithm", "alpha"]).agg(
            late_acc=("accuracy", lambda s: s.tail(10).mean()),
            std_acc=("accuracy", "std"),
            worst_acc=("accuracy", "min"),
        ).reset_index()

        col_a, col_b = st.columns(2)

        with col_a:
            fig = go.Figure()
            for algo in ALGO_ORDER:
                sub = agg[agg["algorithm"] == algo].sort_values("alpha", ascending=False)
                fig.add_trace(go.Scatter(
                    x=sub["alpha"].astype(str), y=sub["late_acc"],
                    name=algo, mode="lines+markers",
                    line=dict(color=COLORS[algo], width=2.5),
                    marker=dict(size=8),
                    hovertemplate=f"{algo}<br>α=%{{x}}<br>Late-round mean: %{{y:.2f}}%<extra></extra>",
                ))
            fig.update_layout(
                title="Late-round Accuracy vs Alpha",
                xaxis_title="Alpha",
                yaxis_title="Accuracy, mean of last 10 checkpoints (%)",
            )
            apply_chart_theme(fig, height=400)
            st.plotly_chart(fig, width="stretch")

        with col_b:
            fig = go.Figure()
            for algo in ALGO_ORDER:
                sub = agg[agg["algorithm"] == algo].sort_values("alpha", ascending=False)
                fig.add_trace(go.Bar(
                    x=sub["alpha"].astype(str), y=sub["std_acc"],
                    name=algo,
                    marker=dict(color=COLORS[algo], cornerradius=4),
                    hovertemplate=f"{algo}<br>α=%{{x}}<br>Std: %{{y:.2f}}%<extra></extra>",
                ))
            fig.update_layout(
                title="Stability — Accuracy Std Dev",
                xaxis_title="Alpha",
                yaxis_title="Standard Deviation (%)",
                barmode="group",
            )
            apply_chart_theme(fig, height=400)
            st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    with st.expander("About FedNova on skewed data"):
        st.markdown(
            "FedNova reaches some of the highest peaks but is also the least stable. "
            "At α = 0.5, accuracy over the last 10 checkpoints ranges from 78.1% to 93.1%, "
            "averaging 86.6%. The best round is picked on the test set, so compare "
            "late-round averages rather than peaks."
        )


# ─────────────────────────────────────────────
# PAGE 5 — Differential Privacy
# ─────────────────────────────────────────────

def page_dp(data):
    st.markdown("## Privacy Tradeoff")
    st.markdown("Differential privacy with Opacus — IID data, CPU-only training.")
    st.info(
        "ε is the budget for ONE round on one client, not the whole training. A client joins about "
        "75 of the 150 rounds, so its total (RDP upper bound, δ = 1e-5) is roughly "
        "106, 11, 5.6 and 0.92 for per-round ε = 10, 1, 0.5 and 0.1."
    )

    st.markdown("---")

    df = data["dp"]
    if df.empty:
        st.warning("No DP data found.")
        return

    def get_eps(exp):
        return exp.split("eps")[-1]
    df["epsilon"] = df["experiment"].apply(get_eps)

    # Epsilon selector
    eps_val = st.select_slider(
        "Per-round privacy budget (ε)",
        options=["inf", "10", "1", "0.5", "0.1"],
        value="inf",
        format_func=lambda x: f"ε = {x}  {'(no DP)' if x == 'inf' else 'per round'}",
    )

    df_sel = df[df["epsilon"] == eps_val]

    # Headline metrics
    st.markdown("")
    cols = st.columns(4)
    for i, algo in enumerate(ALGO_ORDER):
        sub = df_sel[df_sel["algorithm"] == algo]
        if sub.empty:
            cols[i].metric(algo, "—")
        else:
            late = late_mean(sub)
            cols[i].metric(algo, f"{late:.2f}%")

    st.markdown("---")

    tab_curve, tab_cost = st.tabs(["Convergence Curves", "Privacy Cost Analysis"])

    with tab_curve:
        fig = go.Figure()
        for algo in ALGO_ORDER:
            subset = df_sel[df_sel["algorithm"] == algo].sort_values("round")
            fig.add_trace(go.Scatter(
                x=subset["round"], y=subset["accuracy"],
                name=algo, mode="lines",
                line=dict(color=COLORS[algo], width=2),
                hovertemplate=f"{algo}<br>Round %{{x}}<br>Accuracy: %{{y:.2f}}%<extra></extra>",
            ))
        fig.update_layout(
            title=f"Accuracy at ε = {eps_val}",
            xaxis_title="Round",
            yaxis_title="Accuracy (%)",
        )
        apply_chart_theme(fig, height=460)
        st.plotly_chart(fig, width="stretch")

    with tab_cost:
        # Mean of the last 10 checkpoints: the best round is picked on the test set
        late = df.sort_values("round").groupby(["algorithm", "epsilon"])["accuracy"].apply(
            lambda s: s.tail(10).mean()).reset_index()
        pivot = late.pivot(index="algorithm", columns="epsilon", values="accuracy")

        # Ensure column order
        for col in ["inf", "10", "1", "0.5", "0.1"]:
            if col not in pivot.columns:
                pivot[col] = None
        pivot = pivot[["inf", "10", "1", "0.5", "0.1"]]

        col_chart, col_table = st.columns([3, 2])

        with col_chart:
            fig = go.Figure()
            eps_labels = ["∞", "10", "1", "0.5", "0.1"]
            for algo in ALGO_ORDER:
                if algo in pivot.index:
                    vals = pivot.loc[algo].values
                    fig.add_trace(go.Scatter(
                        x=eps_labels, y=vals,
                        name=algo, mode="lines+markers",
                        line=dict(color=COLORS[algo], width=2.5),
                        marker=dict(size=9),
                        hovertemplate=f"{algo}<br>ε=%{{x}}<br>Acc: %{{y:.2f}}%<extra></extra>",
                    ))
            fig.update_layout(
                title="Late-round Accuracy vs Privacy Budget",
                xaxis_title="Per-round ε",
                xaxis_type="category",
                yaxis_title="Accuracy, mean of last 10 checkpoints (%)",
            )
            apply_chart_theme(fig, height=400)
            st.plotly_chart(fig, width="stretch")

        with col_table:
            st.markdown("#### Privacy Cost")
            cost_df = pivot.copy()
            cost_df.columns = ["ε = ∞", "ε = 10", "ε = 1", "ε = 0.5", "ε = 0.1"]
            for e in ["10", "1", "0.5", "0.1"]:
                cost_df[f"Cost (∞ → {e})"] = cost_df["ε = ∞"] - cost_df[f"ε = {e}"]
            st.dataframe(
                cost_df.round(2),
                width="stretch",
            )
            st.markdown(
                '<p class="caption-text">'
                'Accuracy points lost against the run without DP. One seed per setting.'
                '</p>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    with st.expander("Why stricter privacy does not cost steadily more here"):
        st.markdown(
            "Turning DP on costs about 0.5 to 2.6 accuracy points. Between ε = 10 and ε = 0.1 there is "
            "no clear further drop, and the order of the algorithms changes. The cause is not "
            "established, and with one seed per setting small gaps may be chance. FedOpt's 89.33% "
            "peak at ε = 1 came at round 10; its late-round average is 87.33%."
        )


# ─────────────────────────────────────────────
# PAGE 6 — FL vs Centralized
# ─────────────────────────────────────────────

def page_comparison(data):
    st.markdown("## Federated vs Centralized")
    st.markdown("How close do federated algorithms get to traditional baselines?")

    st.markdown("---")

    # Late-round FL accuracies
    df_base = data["baseline"]
    fl_late = {}
    for algo in ALGO_ORDER:
        sub = df_base[df_base["algorithm"] == algo]
        if not sub.empty:
            fl_late[algo] = late_mean(sub)

    centralized = {"RandomForest": 90.0867, "XGBoost": 90.1158}

    # Metrics row
    c1, c2, c3 = st.columns(3)
    xgb_val = centralized["XGBoost"]
    best_fl_name = max(fl_late, key=fl_late.get)
    best_fl_val = fl_late[best_fl_name]
    gap = xgb_val - best_fl_val

    c1.metric("Best Federated", f"{best_fl_val:.2f}%", delta=best_fl_name, delta_color="off")
    c2.metric("Best Centralized", f"{xgb_val:.2f}%", delta="XGBoost", delta_color="off")
    c3.metric("Gap", f"{gap:.2f}%", delta="centralized advantage", delta_color="off")

    st.markdown("---")

    # Bar chart
    all_models = list(fl_late.keys()) + list(centralized.keys())
    all_accs = list(fl_late.values()) + list(centralized.values())
    bar_colors = [COLORS.get(m, "#9467bd") for m in all_models]
    # Give centralized models a distinct neutral color
    bar_colors[-2] = "#8E8E93"  # RF — gray
    bar_colors[-1] = "#636366"  # XGB — darker gray

    fig = go.Figure(go.Bar(
        x=all_models,
        y=all_accs,
        marker=dict(color=bar_colors, cornerradius=6),
        text=[f"{a:.2f}%" for a in all_accs],
        textposition="outside",
        textfont=dict(size=13, color="#ccc"),
        hovertemplate="%{x}<br>Accuracy: %{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title="Accuracy Comparison (FL: mean of last 10 checkpoints)",
        xaxis_title="",
        yaxis_title="Accuracy (%)",
        yaxis_range=[86, 92],
        showlegend=False,
    )
    apply_chart_theme(fig, height=460)
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Training Time")
        summary = data["baseline_json"]
        time_data = {s["algorithm"]: s.get("train_time", 0) for s in summary}
        fig = go.Figure(go.Bar(
            x=list(time_data.keys()),
            y=list(time_data.values()),
            marker=dict(
                color=[COLORS.get(k, "#8E8E93") for k in time_data.keys()],
                cornerradius=6,
            ),
            text=[f"{v:.0f}s" if v > 10 else f"{v:.2f}s" for v in time_data.values()],
            textposition="outside",
            textfont=dict(size=12, color="#ccc"),
            hovertemplate="%{x}<br>Time: %{y:.1f}s<extra></extra>",
        ))
        fig.update_layout(
            title="Training Duration",
            xaxis_title="",
            yaxis_title="Seconds",
            showlegend=False,
        )
        apply_chart_theme(fig, height=380)
        st.plotly_chart(fig, width="stretch")

    with col_b:
        st.markdown("### Key Takeaway")
        st.markdown(
            "Centralized models outperform federated ones by about **1.2 to 1.4 points** in accuracy, "
            "while federated learning preserves data locality — no raw data leaves the client device. "
            "This is a single-seed simulation on one dataset."
        )
        st.markdown("")
        st.markdown(
            "Training times for FL are naturally higher due to multi-round "
            "client-server communication, but remain practical on consumer hardware "
            "(Apple M3, CPU-only)."
        )


# ─────────────────────────────────────────────
# Sidebar + Router
# ─────────────────────────────────────────────

def main():
    with st.sidebar:
        st.markdown(
            "<div style='padding:0.8rem 0 1.6rem 0; font-size:1.1rem; "
            "font-weight:600; letter-spacing:-0.02em; color:#f5f5f7;'>"
            "FL-Privacy-IDS</div>",
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Pages",
            [
                "Overview",
                "Dataset",
                "Baseline",
                "Non-IID",
                "Privacy",
                "Comparison",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown(
            '<p style="font-size:0.72rem; color:#555; line-height:1.5;">'
            "Atish Mondi — B.Tech CSE, LPU<br>"
            "</p>",
            unsafe_allow_html=True,
        )

    data = load_all_data()

    pages = {
        "Overview":   page_overview,
        "Dataset":    page_eda,
        "Baseline":   page_baseline,
        "Non-IID":    page_noniid,
        "Privacy":    page_dp,
        "Comparison": page_comparison,
    }

    pages[page](data)


if __name__ == "__main__":
    main()
