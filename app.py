
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap


# ============================================================
# CARDIOCARE | HEALTH INTELLIGENCE PLATFORM
# ============================================================

st.set_page_config(
    page_title="CardioCare | Health Intelligence",
    page_icon="💚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_PATH = DATA_DIR / "heart.csv"
LOG_MODEL_PATH = MODEL_DIR / "logistic_regression.pkl"
RF_MODEL_PATH = MODEL_DIR / "random_forest.pkl"
METRICS_PATH = DATA_DIR / "model_metrics.csv"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal"
]

# ============================================================
# PREMIUM DARK + GOLD DESIGN
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --bg: #10110e;
    --panel: #1a1b17;
    --panel2: #22231d;
    --gold: #d7c66b;
    --gold-light: #f0e6a1;
    --olive: #8b9250;
    --green: #91b58c;
    --muted: #a5a697;
    --white: #f5f3e9;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 90% 0%, rgba(160,145,65,.12), transparent 35%),
        linear-gradient(135deg, #10110e 0%, #151610 55%, #10110e 100%);
    color: var(--white);
}

[data-testid="stHeader"] {
    background: rgba(16,17,14,0.85);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #171813, #10110e);
    border-right: 1px solid rgba(215,198,107,.20);
}

[data-testid="stSidebar"] * {
    color: var(--white);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--muted);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: var(--white) !important;
    font-family: 'DM Sans', sans-serif !important;
}

p, label, span {
    color: inherit;
}

.brand {
    font-family: 'Playfair Display', serif;
    font-size: 29px;
    font-weight: 700;
    color: var(--gold-light);
    letter-spacing: 1px;
    padding: 12px 0 3px 0;
}

.brand-sub {
    font-size: 10px;
    letter-spacing: 3px;
    color: #a9a47b;
    text-transform: uppercase;
    margin-bottom: 28px;
}

.hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 90% 20%, rgba(231,218,139,.30), transparent 25%),
        linear-gradient(115deg, #27291e 0%, #3b3b25 50%, #777344 100%);
    border: 1px solid rgba(228,214,133,.45);
    border-radius: 23px;
    padding: 32px 35px;
    min-height: 190px;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(0,0,0,.25);
}

.hero:after {
    content: "✚";
    position: absolute;
    right: 55px;
    top: 10px;
    font-size: 150px;
    color: rgba(246,238,185,.10);
    transform: rotate(-15deg);
}

.hero-kicker {
    color: #e7d98e;
    text-transform: uppercase;
    letter-spacing: 3px;
    font-size: 10px;
    font-weight: 700;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    color: #fffbe7;
    font-size: 34px;
    font-weight: 600;
    margin-top: 12px;
    margin-bottom: 8px;
}

.hero-text {
    color: #e0ddc4;
    font-size: 13px;
    max-width: 560px;
    line-height: 1.7;
}

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 23px;
    color: #f1e9b8;
    margin: 22px 0 15px 0;
}

.section-subtitle {
    color: #aaa997;
    font-size: 12px;
    margin-top: -10px;
    margin-bottom: 17px;
}

.metric-card {
    background: linear-gradient(145deg, #25261f, #1a1b17);
    border: 1px solid rgba(215,198,107,.22);
    border-radius: 17px;
    padding: 19px 20px;
    min-height: 112px;
    box-shadow: 0 7px 20px rgba(0,0,0,.16);
    transition: all .25s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: rgba(215,198,107,.65);
    box-shadow: 0 10px 28px rgba(0,0,0,.3);
}

.metric-label {
    color: #aaa995;
    font-size: 11px;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: #f0e5a3;
    font-size: 29px;
    font-weight: 700;
    margin-top: 9px;
}

.metric-note {
    color: #8eaa8b;
    font-size: 10px;
    margin-top: 3px;
}

.panel {
    background: linear-gradient(145deg, #20211c, #191a16);
    border: 1px solid rgba(215,198,107,.17);
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 18px;
}

.panel-heading {
    color: #e8dfad;
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 3px;
}

.panel-caption {
    color: #969789;
    font-size: 10px;
    margin-bottom: 12px;
}

.feature-card {
    background: linear-gradient(145deg, #26271f, #1b1c17);
    border: 1px solid rgba(215,198,107,.20);
    border-radius: 16px;
    padding: 22px;
    min-height: 145px;
    transition: .25s ease;
}

.feature-card:hover {
    border-color: #b7a957;
    transform: translateY(-3px);
}

.feature-icon {
    font-size: 24px;
    margin-bottom: 12px;
}

.feature-title {
    color: #e8dfad;
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 7px;
}

.feature-text {
    color: #aaa997;
    font-size: 11px;
    line-height: 1.6;
}

div.stButton > button {
    background: linear-gradient(100deg, #c9b75c, #e5d58b);
    color: #171811;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 22px;
    transition: .2s ease;
}

div.stButton > button:hover {
    background: #f0e6a1;
    color: #10110e;
    transform: translateY(-2px);
}

.stDownloadButton button {
    background: #292a21;
    color: #e9dfaa;
    border: 1px solid rgba(215,198,107,.4);
    border-radius: 9px;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div {
    background: #22231e;
    border-color: #555541;
    color: #f5f3e9;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(215,198,107,.2);
    border-radius: 12px;
}

hr {
    border-color: rgba(215,198,107,.17);
}

.footer {
    border-top: 1px solid rgba(215,198,107,.18);
    padding-top: 18px;
    margin-top: 35px;
    color: #858675;
    font-size: 10px;
    text-align: center;
    letter-spacing: 1px;
}

div[data-testid="stMetric"] {
    background: #20211c;
    border: 1px solid rgba(215,198,107,.2);
    border-radius: 12px;
    padding: 15px;
}

div[data-testid="stMetric"] label {
    color: #aaa995;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #eee3a1;
}

.stRadio label {
    color: #dedbc9 !important;
}

.stAlert {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA AND MODEL LOADING
# ============================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None

    data = pd.read_csv(DATA_PATH)
    data = data.replace("?", np.nan)

    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.drop_duplicates()

    if "num" in data.columns:
        data["target"] = (data["num"] > 0).astype(int)
    elif "target" not in data.columns:
        return None

    return data


@st.cache_resource
def load_models():
    models = {}

    if LOG_MODEL_PATH.exists():
        models["Logistic Regression"] = joblib.load(LOG_MODEL_PATH)

    if RF_MODEL_PATH.exists():
        models["Random Forest"] = joblib.load(RF_MODEL_PATH)

    return models


df = load_data()
models = load_models()

@st.cache_resource
def get_shap_explainer(_model, background_data):
    classifier = _model.named_steps["classifier"]

    background = _model.named_steps["imputer"].transform(
        background_data
    )

    explainer = shap.TreeExplainer(
        classifier,
        data=background,
        feature_perturbation="interventional",
        model_output="probability"
    )

    return explainer

# ============================================================
# REUSABLE UI FUNCTIONS
# ============================================================

def metric_card(label, value, note, icon):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{icon} &nbsp; {label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def section_heading(title, subtitle=""):
    st.markdown(f"""
    <div class="section-title">{title}</div>
    <div class="section-subtitle">{subtitle}</div>
    """, unsafe_allow_html=True)


def panel_heading(title, caption=""):
    st.markdown(f"""
    <div class="panel-heading">{title}</div>
    <div class="panel-caption">{caption}</div>
    """, unsafe_allow_html=True)



def chart_layout(fig, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor="#20211c",
        plot_bgcolor="#20211c",

        font=dict(
            family="DM Sans",
            color="#F5F3E9",
            size=12
        ),

        title_font=dict(
            color="#F0E6A1",
            size=17
        ),

        margin=dict(l=45, r=25, t=40, b=45),

        legend=dict(
            orientation="h",
            y=-0.22,
            font=dict(color="#F5F3E9", size=11)
        ),

        xaxis=dict(
            color="#F5F3E9",
            gridcolor="#414137",
            zerolinecolor="#555544",
            title_font=dict(color="#F0E6A1", size=12),
            tickfont=dict(color="#F5F3E9", size=11)
        ),

        yaxis=dict(
            color="#F5F3E9",
            gridcolor="#414137",
            zerolinecolor="#555544",
            title_font=dict(color="#F0E6A1", size=12),
            tickfont=dict(color="#F5F3E9", size=11)
        ),

        hoverlabel=dict(
            bgcolor="#303126",
            font=dict(color="#FFFFFF", size=12),
            bordercolor="#D7C66B"
        )
    )

    return fig



# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown('<div class="brand">✚ CardioCare</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-sub">Health intelligence</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Patient Analysis",
            "Insights",
            "Model Performance",
            "About CardioCare"
        ],
        label_visibility="visible"
    )

    st.markdown("---")
    st.markdown("### ◈ Workspace")

    if df is not None:
        st.markdown(
            f"**Dataset status:** <span style='color:#91b58c'>● Connected</span>",
            unsafe_allow_html=True
        )
        st.caption(f"{len(df):,} records loaded")
    else:
        st.markdown(
            "**Dataset status:** Not found",
            help="Expected location: data/heart.csv"
        )

    st.markdown("---")
    st.caption("CARDIOCARE PLATFORM")
    st.caption("Version 2.0 | Academic Prototype")


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">CARDIOCARE • HEALTH INTELLIGENCE</div>
        <div class="hero-title">A smarter view of heart health.</div>
        <div class="hero-text">
            Explore cardiovascular health data, understand patient patterns
            and interact with machine-learning models through one integrated
            analytics platform.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if df is None:
        st.error(
            "Dataset not found. Please ensure your file is saved at "
            "`CardioCare/data/heart.csv`."
        )
        st.stop()

    total = len(df)
    positive = int(df["target"].sum())
    negative = total - positive
    positive_pct = (positive / total * 100) if total else 0
    avg_age = df["age"].mean() if "age" in df.columns else 0
    missing = int(df[FEATURES].isna().sum().sum())

    section_heading(
        "Platform overview",
        "A snapshot of the cardiovascular dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("Total patients", f"{total:,}", "Dataset records", "♙")
    with c2:
        metric_card("Positive cases", f"{positive:,}", f"{positive_pct:.1f}% of records", "♥")
    with c3:
        metric_card("Average age", f"{avg_age:.1f}", "Years", "◷")
    with c4:
        metric_card("Missing values", f"{missing:,}", "Across model features", "◈")

    section_heading(
        "Cardiovascular analytics",
        "Explore distributions and patterns across the dataset."
    )
    
    left, right = st.columns([1.55, 1])
    
    with left:
        with st.container(border=True):
            panel_heading("Patient age distribution", "Age profile of the dataset")
            if "age" in df.columns:
                fig = px.histogram(
                    df,
                    x="age",
                    color="target",
                    nbins=20,
                    barmode="overlay",
                    opacity=0.78,
                    color_discrete_map={
                        0: "#9a9b71",
                        1: "#d7c66b"
                    },
                    labels={"target": "Disease status", "age": "Age"}
                )
                fig.update_traces(marker_line_width=0)
                fig.update_layout(
                    legend_title_text="Status",
                    bargap=0.08
                )
                fig = chart_layout(fig, 310)
                st.plotly_chart(fig, use_container_width=True)
                
    with right:
        with st.container(border=True):
            panel_heading("Dataset composition", "Positive and negative cases")
            
            pie = go.Figure(data=[go.Pie(
                labels=["Negative", "Positive"],
                values=[negative, positive],
                hole=0.70,
                marker=dict(
                    colors=["#8b9250", "#d7c66b"],
                    line=dict(color="#1a1b17", width=3)
                ),
                textinfo="percent",
                textfont=dict(color="#ffffff", size=11)
            )])
            
            pie.update_layout(
                height=310,
                showlegend=True,
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e6e1c9"),
                margin=dict(l=5, r=5, t=20, b=5),
                annotations=[dict(
                    text=f"<b>{total}</b><br><span style='font-size:10px'>Patients</span>",
                    x=0.5, y=0.5,
                    font=dict(size=19, color="#eee3a1"),
                    showarrow=False
                )],
                legend=dict(orientation="h", y=-0.05)
            )
            st.plotly_chart(pie, use_container_width=True)
            
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            if "thalach" in df.columns:
                fig = px.box(
                    df,
                    x="target",
                    y="thalach",
                    color="target",
                    color_discrete_map={
                        0: "#91b58c",
                        1: "#d7c66b"
                    },
                    labels={
                        "target": "Disease status",
                        "thalach": "Maximum heart rate"
                    }
                )
                fig = chart_layout(fig, 280)
                st.plotly_chart(fig, use_container_width=True)
    with right:
        with st.container(border=True):
            if "chol" in df.columns and "age" in df.columns:
                fig = px.scatter(
                    df,
                    x="age",
                    y="chol",
                    color="target",
                    color_discrete_map={
                        0: "#91b58c",
                        1: "#d7c66b"
                    },
                    opacity=0.75,
                    labels={
                        "age": "Age",
                        "chol": "Cholesterol",
                        "target": "Disease status"
                    }
                )
                fig = chart_layout(fig, 280)
                st.plotly_chart(fig, use_container_width=True)

    section_heading("Explore patient records", "Filter and export dataset records.")

    age_min = int(df["age"].min())
    age_max = int(df["age"].max())

    selected_age = st.slider(
        "Select patient age range",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max)
    )

    filtered = df[
        (df["age"] >= selected_age[0]) &
        (df["age"] <= selected_age[1])
    ]

    st.caption(f"Showing {len(filtered)} of {total} records")
    st.dataframe(filtered, use_container_width=True, height=260)

    st.download_button(
        "⬇ Download filtered dataset",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="cardiocare_filtered_data.csv",
        mime="text/csv"
    )


# ============================================================
# PAGE 2: PATIENT ANALYSIS
# ============================================================

elif page == "Patient Analysis":

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">PATIENT INTELLIGENCE</div>
        <div class="hero-title">Patient analysis workspace.</div>
        <div class="hero-text">
            Enter cardiovascular parameters and explore the output
            generated by your trained machine-learning model.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "Patient parameters",
        "Enter the required clinical and demographic features."
    )

    if not models:
        st.error(
            "No trained models were found. Check that your model files are "
            "inside the CardioCare/models folder."
        )
        st.stop()

    with st.form("patient_form"):

        st.markdown("#### 01 · Patient demographics")
        a, b, c = st.columns(3)

        with a:
            age = st.number_input("Age", 1, 100, 45)

        with b:
            sex = st.selectbox(
                "Sex",
                [1, 0],
                format_func=lambda x: "Male" if x == 1 else "Female"
            )

        with c:
            cp = st.selectbox(
                "Chest pain type",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Typical angina",
                    2: "Atypical angina",
                    3: "Non-anginal pain",
                    4: "Asymptomatic"
                }[x]
            )

        st.markdown("---")
        st.markdown("#### 02 · Clinical measurements")

        a, b, c = st.columns(3)

        with a:
            trestbps = st.number_input(
                "Resting blood pressure (mm Hg)", 50, 250, 120
            )

        with b:
            chol = st.number_input(
                "Serum cholesterol (mg/dl)", 50, 700, 200
            )

        with c:
            fbs = st.selectbox(
                "Fasting blood sugar > 120 mg/dl",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        a, b, c = st.columns(3)

        with a:
            restecg = st.selectbox(
                "Resting ECG",
                [0, 1, 2],
                format_func=lambda x: {
                    0: "Normal",
                    1: "ST-T abnormality",
                    2: "Left ventricular hypertrophy"
                }[x]
            )

        with b:
            thalach = st.number_input(
                "Maximum heart rate achieved", 50, 250, 150
            )

        with c:
            exang = st.selectbox(
                "Exercise-induced angina",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        st.markdown("---")
        st.markdown("#### 03 · Additional parameters")

        a, b, c = st.columns(3)

        with a:
            oldpeak = st.number_input(
                "ST depression (oldpeak)",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1
            )

        with b:
            slope = st.selectbox(
                "Slope of peak exercise ST segment",
                [1, 2, 3],
                format_func=lambda x: {
                    1: "Upsloping",
                    2: "Flat",
                    3: "Downsloping"
                }[x]
            )

        with c:
            ca = st.selectbox(
                "Number of major vessels",
                [0, 1, 2, 3]
            )

        thal = st.selectbox(
            "Thalassemia",
            [3, 6, 7],
            format_func=lambda x: {
                3: "Normal",
                6: "Fixed defect",
                7: "Reversible defect"
            }[x]
        )

        st.markdown("---")
        selected_model = st.selectbox(
            "Select machine-learning model",
            list(models.keys())
        )

        submitted = st.form_submit_button(
            "✦ Analyse patient",
            use_container_width=True
        )

    if submitted:

        patient = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }], columns=FEATURES)

        try:
            model = models[selected_model]
            prediction = int(model.predict(patient)[0])

            probability = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(patient)[0]
                probability = float(probabilities[1]) * 100
                
            if selected_model == "Random Forest":
                st.markdown("---")
                section_heading(
                    "Why did the model make this prediction?",
                    "SHAP-based explanation of individual patient features."
                )
                
                background_data = df[FEATURES].sample(
                    n=min(30, len(df)),
                    random_state=42
                )

                explainer = get_shap_explainer(
                    model,
                    background_data
                )

                processed_patient = model.named_steps["imputer"].transform(
                    patient
                )

                shap_values = explainer(processed_patient)

                st.markdown(
                    "Each feature's contribution shows how it influences "
                    "the model's predicted probability."
                )

                st.caption(
                    "Positive SHAP values push the prediction towards "
                    "the positive class; negative values push it away."
                )
                
                explanation = shap.Explanation(
                    values=shap_values.values[0, :, 1],
                    base_values=shap_values.base_values[0, 1],
                    data=patient.iloc[0].values,
                    feature_names=FEATURES
                )

                import matplotlib.pyplot as plt

                fig = plt.figure(figsize=(10, 6))
                shap.plots.waterfall(explanation, show=False)
                st.pyplot(fig, clear_figure=True)
                plt.close(fig)

            st.markdown("---")
            section_heading("Analysis result", "Output from the selected trained model.")

            if prediction == 1:
                st.warning(
                    "The model classified this input in the positive "
                    "heart-disease class."
                )
            else:
                st.success(
                    "The model classified this input in the negative "
                    "heart-disease class."
                )

            r1, r2 = st.columns(2)

            with r1:
                metric_card(
                    "Model output",
                    "Positive" if prediction == 1 else "Negative",
                    selected_model,
                    "♥"
                )

            with r2:
                if probability is not None:
                    metric_card(
                        "Positive-class probability",
                        f"{probability:.1f}%",
                        "Model probability output",
                        "◈"
                    )
                else:
                    metric_card(
                        "Probability",
                        "Unavailable",
                        "Model does not provide predict_proba",
                        "◈"
                    )

            if probability is not None:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability,
                    number={"suffix": "%", "font": {"color": "#eee3a1"}},
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickcolor": "#aaa995"
                        },
                        "bar": {"color": "#d7c66b"},
                        "bgcolor": "#292a21",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 50], "color": "#343b2c"},
                            {"range": [50, 100], "color": "#56502d"}
                        ]
                    }
                ))

                fig.update_layout(
                    height=260,
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#eee3a1"},
                    margin=dict(l=20, r=20, t=20, b=10)
                )

                st.plotly_chart(fig, use_container_width=True)

            st.info(
                "This is an educational machine-learning demonstration using "
                "the UCI Heart Disease dataset. The output is not a clinical "
                "diagnosis, validated risk score or substitute for medical advice."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ============================================================
# PAGE 3: INSIGHTS
# ============================================================

elif page == "Insights":

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">DATA DISCOVERY</div>
        <div class="hero-title">Insights beyond the numbers.</div>
        <div class="hero-text">
            Explore relationships between cardiovascular features
            and identify patterns within the dataset.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if df is None:
        st.error("Dataset not found. Please check data/heart.csv.")
        st.stop()

    section_heading(
        "Feature exploration",
        "Select a feature to explore its distribution."
    )

    numeric_features = [
        col for col in FEATURES
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
    ]

    selected_feature = st.selectbox(
        "Choose a feature",
        numeric_features
    )

    left, right = st.columns([1.3, 1])

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Feature distribution", selected_feature)

        fig = px.histogram(
            df,
            x=selected_feature,
            color="target",
            nbins=20,
            barmode="overlay",
            opacity=0.75,
            color_discrete_map={
                0: "#91b58c",
                1: "#d7c66b"
            }
        )
        fig = chart_layout(fig, 340)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Summary statistics", "Selected feature")

        stats = df[selected_feature].describe().to_frame("Value")
        st.dataframe(stats, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    section_heading(
        "Correlation analysis",
        "Explore relationships between numerical variables."
    )

    correlation = df[FEATURES].corr(numeric_only=True)

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale=[
            "#202820", "#78804c", "#d7c66b"
        ]
    )

    fig.update_layout(
        height=550,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e3cf", size=9),
        margin=dict(l=10, r=10, t=20, b=10)
    )

    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 4: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">MACHINE LEARNING LAB</div>
        <div class="hero-title">Model performance centre.</div>
        <div class="hero-text">
            Review the machine-learning models integrated into CardioCare
            and compare their evaluation results.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "Available models",
        "Models loaded from your project's models directory."
    )

    if models:
        model_cols = st.columns(len(models))

        for i, (name, model) in enumerate(models.items()):
            with model_cols[i]:
                st.markdown(f"""
                <div class="feature-card">
                    <div class="feature-icon">✧</div>
                    <div class="feature-title">{name}</div>
                    <div class="feature-text">
                        Successfully loaded and available for patient analysis.
                    </div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.warning("No trained models found in the models folder.")

    section_heading(
        "Evaluation metrics",
        "Metrics are displayed only when actual evaluation results are available."
    )

    if METRICS_PATH.exists():

        metrics = pd.read_csv(METRICS_PATH)
        st.dataframe(metrics, use_container_width=True)

        if "Model" in metrics.columns and "Accuracy" in metrics.columns:
            fig = px.bar(
                metrics,
                x="Model",
                y="Accuracy",
                color="Model",
                color_discrete_sequence=["#d7c66b", "#91b58c"],
                text_auto=".3f"
            )
            fig.update_yaxes(range=[0, 1])
            fig = chart_layout(fig, 350)
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.info(
            "No model_metrics.csv file was found. Model evaluation scores "
            "are not displayed because performance values should come from "
            "actual test-set evaluation, not estimates."
        )

    st.markdown("""
    <div class="panel">
        <div class="panel-heading">Model methodology</div>
        <br>
        <div class="feature-text">
            <b>Logistic Regression</b><br>
            A supervised classification algorithm used as a baseline model.
            <br><br>
            <b>Random Forest</b><br>
            An ensemble learning method that combines multiple decision trees
            to produce a classification output.
            <br><br>
            <b>Preprocessing</b><br>
            The integrated pipelines can include missing-value imputation
            and feature scaling, depending on how the models were trained.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE 5: ABOUT
# ============================================================

elif page == "About CardioCare":

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">ABOUT THE PLATFORM</div>
        <div class="hero-title">Technology with a healthcare focus.</div>
        <div class="hero-text">
            CardioCare is an academic healthcare analytics project
            combining data science, visualization and machine learning
            to explore cardiovascular health data.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading("What is CardioCare?", "Project overview")

    st.markdown("""
    <div class="panel">
        <div class="panel-heading">The project</div>
        <br>
        <div class="feature-text">
            CardioCare is an interactive cardiovascular data analytics
            application developed using Python. It provides a unified
            workspace to explore patient data, visualize health-related
            patterns and interact with trained classification models.
            <br><br>
            The project demonstrates how biotechnology knowledge can
            be combined with programming, data analytics and machine
            learning to build healthcare-focused applications.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading("Core capabilities", "The key modules powering CardioCare.")

    cols = st.columns(3)

    features = [
        ("◈", "Data analytics", "Dataset exploration, filtering, descriptive statistics and visual analysis."),
        ("♥", "Patient analysis", "Interactive patient feature entry and trained model predictions."),
        ("✧", "Machine learning", "Logistic Regression and Random Forest classification models."),
        ("▤", "Visualization", "Interactive charts and cardiovascular feature comparisons."),
        ("⇩", "Data export", "Download filtered dataset records for further analysis."),
        ("⌘", "Modular design", "A structured Python application with separate data and model folders.")
    ]

    for i, (icon, title, description) in enumerate(features):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="feature-card">
                <div class="feature-icon">{icon}</div>
                <div class="feature-title">{title}</div>
                <div class="feature-text">{description}</div>
            </div>
            """, unsafe_allow_html=True)

    section_heading("Technology stack", "Tools used to build the application.")

    tech_cols = st.columns(4)

    technologies = [
        ("PYTHON", "Core programming"),
        ("PANDAS", "Data processing"),
        ("PLOTLY", "Interactive charts"),
        ("SCIKIT-LEARN", "Machine learning")
    ]

    for i, (name, desc) in enumerate(technologies):
        with tech_cols[i]:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">TECHNOLOGY</div>
                <div class="metric-value" style="font-size:19px">{name}</div>
                <div class="metric-note">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="panel" style="margin-top:22px">
        <div class="panel-heading">Dataset and responsible use</div>
        <br>
        <div class="feature-text">
            Dataset: UCI Heart Disease dataset.<br><br>
            This project is intended for academic learning and demonstration.
            The dataset and models are not a substitute for clinical validation,
            medical diagnosis or professional healthcare decisions.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    ✦ CARDIOCARE HEALTH INTELLIGENCE &nbsp; | &nbsp;
    DATA • DISCOVERY • TECHNOLOGY
    <br><br>
    <span style="color:#d7c66b; font-weight:600;">
        Designed & Developed by Saloni Behera
    </span>
    <br><br>
    <a href="https://github.com/Salukuhu/CardioCare-Healthcare-Analytics"
       target="_blank"
       style="color:#d7c66b; text-decoration:none;">
        ✧ View Project on GitHub
    </a>
    <br><br>
    Academic prototype · Not intended for clinical diagnosis
</div>
""", unsafe_allow_html=True)
