import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AcadPredict — Student Performance Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=Manrope:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp { background: #08090f; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 2rem 2.5rem; max-width: 1400px; }

[data-testid="stSidebar"] {
    background: #0e0f1a !important;
    border-right: 1px solid #1e2035 !important;
}
[data-testid="stSidebar"] * { color: #c9cde8 !important; }
[data-testid="stSidebar"] .stNumberInput input,
[data-testid="stSidebar"] .stSlider { accent-color: #7c5cfc; }

.metric-card {
    background: #0e0f1a;
    border: 1px solid #1e2035;
    border-radius: 14px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
}
.metric-card.total::before   { background: linear-gradient(90deg,#7c5cfc,#c94fff); }
.metric-card.excel::before   { background: #00e5a0; }
.metric-card.good::before    { background: #4e9eff; }
.metric-card.risk::before    { background: #ff4d6d; }
.metric-card.att::before     { background: #ffb830; }
.metric-card.remedial::before{ background: #ff6b35; }

.metric-label {
    font-size: 11px; font-weight: 700; letter-spacing: 0.09em;
    text-transform: uppercase; color: #5a5f7d; margin-bottom: 10px;
}
.metric-value {
    font-family: 'DM Mono', monospace;
    font-size: 34px; font-weight: 500; line-height: 1; margin-bottom: 6px;
}
.metric-value.purple { color: #a78bfa; }
.metric-value.green  { color: #00e5a0; }
.metric-value.blue   { color: #4e9eff; }
.metric-value.red    { color: #ff4d6d; }
.metric-value.orange { color: #ffb830; }
.metric-sub { font-size: 12px; color: #5a5f7d; }

.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 13px; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: #5a5f7d;
    margin: 28px 0 14px 0;
    display: flex; align-items: center; gap: 10px;
}
.section-title::after {
    content: ''; flex: 1; height: 1px; background: #1e2035;
}

.alert-risk {
    background: rgba(255,77,109,0.08);
    border: 1px solid rgba(255,77,109,0.25);
    border-left: 3px solid #ff4d6d;
    border-radius: 10px; padding: 14px 18px; margin-bottom: 10px;
}
.alert-remedial {
    background: rgba(255,107,53,0.08);
    border: 1px solid rgba(255,107,53,0.25);
    border-left: 3px solid #ff6b35;
    border-radius: 10px; padding: 14px 18px; margin-bottom: 10px;
}
.alert-name { font-weight: 700; font-size: 14px; color: #e8eaf6; margin-bottom: 3px; }
.alert-detail { font-size: 12px; color: #8890b5; font-family: 'DM Mono', monospace; }

.pred-box {
    border-radius: 12px; padding: 18px 20px;
    margin-top: 12px; text-align: center;
}
.pred-class {
    font-family: 'Syne', sans-serif;
    font-size: 22px; font-weight: 800; margin-bottom: 4px;
}
.pred-gpa { font-family: 'DM Mono', monospace; font-size: 14px; opacity: 0.75; }

/* ── AI Predictor tab specific ── */
.ai-pred-card {
    background: #0e0f1a;
    border: 1px solid #1e2035;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 20px;
}
.ai-result-box {
    border-radius: 14px;
    padding: 28px;
    text-align: center;
    margin: 16px 0;
}
.ai-class-label {
    font-family: 'Syne', sans-serif;
    font-size: 30px; font-weight: 800; margin-bottom: 6px;
}
.ai-gpa-label {
    font-family: 'DM Mono', monospace;
    font-size: 16px; opacity: 0.8; margin-bottom: 4px;
}
.ai-conf-label { font-size: 13px; opacity: 0.6; }

.feedback-box {
    background: rgba(124,92,252,0.07);
    border: 1px solid rgba(124,92,252,0.2);
    border-radius: 12px;
    padding: 20px 24px;
    margin-top: 10px;
}
.feedback-title {
    font-family: 'Syne', sans-serif;
    font-size: 13px; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: #7c5cfc; margin-bottom: 14px;
}
.feedback-item {
    display: flex; align-items: flex-start; gap: 12px;
    margin-bottom: 12px; color: #c9cde8; font-size: 13px; line-height: 1.5;
}
.feedback-icon { font-size: 16px; flex-shrink: 0; margin-top: 1px; }

.strength-pill {
    display: inline-block;
    background: rgba(0,229,160,0.1);
    border: 1px solid rgba(0,229,160,0.25);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 11px; font-weight: 600;
    color: #00e5a0; margin: 3px 4px 3px 0;
}
.weakness-pill {
    display: inline-block;
    background: rgba(255,77,109,0.1);
    border: 1px solid rgba(255,77,109,0.25);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 11px; font-weight: 600;
    color: #ff4d6d; margin: 3px 4px 3px 0;
}

.page-header {
    display: flex; align-items: flex-start; justify-content: space-between;
    margin-bottom: 28px; padding-bottom: 20px; border-bottom: 1px solid #1e2035;
}
.page-title { font-family: 'Syne', sans-serif; font-size: 26px; font-weight: 800; color: #e8eaf6; line-height: 1.1; }
.page-subtitle { font-size: 13px; color: #5a5f7d; margin-top: 5px; }

[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

[data-testid="stTabs"] button {
    font-family: 'Manrope', sans-serif; font-weight: 600; font-size: 13px; color: #5a5f7d;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #e8eaf6; border-bottom-color: #7c5cfc !important;
}
</style>
""", unsafe_allow_html=True)

# ── Plotly dark theme ─────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Manrope', color='#8890b5', size=12),
    margin=dict(t=30, b=10, l=10, r=10),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=11)),
    xaxis=dict(gridcolor='#1e2035', zerolinecolor='#1e2035'),
    yaxis=dict(gridcolor='#1e2035', zerolinecolor='#1e2035'),
)
CLASS_COLORS = {
    'Excellent': '#00e5a0',
    'Good':      '#4e9eff',
    'Average':   '#ffb830',
    'At Risk':   '#ff4d6d',
}
BG_MAP     = {'Excellent':'rgba(0,229,160,0.12)', 'Good':'rgba(78,158,255,0.12)',
              'Average':'rgba(255,184,48,0.12)',   'At Risk':'rgba(255,77,109,0.12)'}
BORDER_MAP = {'Excellent':'#00e5a0', 'Good':'#4e9eff', 'Average':'#ffb830', 'At Risk':'#ff4d6d'}

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_excel('cleaned_student_data.xlsx', index_col='Index')

try:
    df = load_data()
except Exception as e:
    st.error(
        f"Could not load **cleaned_student_data.xlsx** — run `model.py` first to generate it.\n\n"
        f"Error: {e}"
    )
    st.stop()

# ── Features used everywhere ──────────────────────────────────────────────────
FEATURES = ['SGPA', 'Major1_FA', 'Major1_SA', 'Core1_FA', 'Core1_SA',
            'Core2_FA', 'Core2_SA', 'Attendance_Pct']
FEATURE_LABELS = {
    'SGPA':           'Last Sem SGPA',
    'Major1_FA':      'Major Subject FA',
    'Major1_SA':      'Major Subject SA',
    'Core1_FA':       'Core 1 FA',
    'Core1_SA':       'Core 1 SA',
    'Core2_FA':       'Core 2 FA',
    'Core2_SA':       'Core 2 SA',
    'Attendance_Pct': 'Attendance %',
}

# ── Train models once — proper train/test split, cached ──────────────────────
@st.cache_resource
def train_models(data_hash):
    # data_hash is just a cache key (len of df), actual data is re-read inside
    _df = load_data()
    X   = _df[FEATURES]
    y   = _df['Actual_Class']

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)

    X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(
        X, _df['CGPA'], test_size=0.2, random_state=42
    )
    reg = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
    reg.fit(X_tr_r, y_tr_r)

    # Store test metrics for display
    y_pred_te    = clf.predict(X_te)
    y_pred_r_te  = reg.predict(X_te_r)
    clf_accuracy = accuracy_score(y_te, y_pred_te)
    reg_r2       = r2_score(y_te_r, y_pred_r_te)

    return clf, reg, clf_accuracy, reg_r2

clf, reg, clf_acc, reg_r2 = train_models(len(df))

# ═══════════════════════════════════════════════════════
#  SIDEBAR — Quick Predictor
# ═══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding:18px 0 10px 0'>
      <div style='font-family:Syne,sans-serif;font-size:17px;font-weight:800;color:#e8eaf6'>
        🎓 AcadPredict
      </div>
      <div style='font-size:11px;color:#5a5f7d;margin-top:3px'>
        Random Forest · Academic Intelligence
      </div>
    </div>
    <hr style='border-color:#1e2035;margin:0 0 18px 0'/>
    """, unsafe_allow_html=True)

    st.markdown("**🔍 Quick Predict**")
    st.caption("Enter marks for an instant prediction")

    in_sgpa = st.number_input("Last Semester SGPA", 0.0, 10.0, 7.5, 0.1)
    in_att  = st.slider("Attendance %", 0, 100, 75)

    st.markdown("**Subject Marks**")
    c1, c2 = st.columns(2)
    m1_fa = c1.number_input("Major FA",  0, 60, 30)
    m1_sa = c2.number_input("Major SA",  0, 40, 20)
    c1_fa = c1.number_input("Core1 FA",  0, 60, 30)
    c1_sa = c2.number_input("Core1 SA",  0, 40, 20)
    c2_fa = c1.number_input("Core2 FA",  0, 60, 30)
    c2_sa = c2.number_input("Core2 SA",  0, 40, 20)

    new_input  = np.array([[in_sgpa, m1_fa, m1_sa, c1_fa, c1_sa, c2_fa, c2_sa, in_att]])
    res_class  = clf.predict(new_input)[0]
    res_gpa    = reg.predict(new_input)[0]

    st.markdown(f"""
    <div class="pred-box" style="background:{BG_MAP[res_class]};
         border:1px solid {BORDER_MAP[res_class]}40;">
      <div class="pred-class" style="color:{BORDER_MAP[res_class]}">{res_class}</div>
      <div class="pred-gpa">Predicted CGPA: {res_gpa:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

    if res_class == 'At Risk':
        st.warning("⚠️ Needs immediate counseling.")
    elif res_class == 'Average':
        st.info("⚡ Monitor and provide support.")

    st.markdown(f"""
    <hr style='border-color:#1e2035;margin:16px 0 8px 0'/>
    <div style='font-size:10px;color:#3a3f5c;text-align:center'>
      Model accuracy: {clf_acc*100:.1f}% &nbsp;|&nbsp; R²: {reg_r2:.3f}
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
#  MAIN CONTENT
# ═══════════════════════════════════════════════════════
st.markdown("""
<div class="page-header">
  <div>
    <div class="page-title">Student Performance Dashboard</div>
    <div class="page-subtitle">AI-Powered academic analysis using Random Forest · BCA / BSc 5th Semester</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── KPI Cards ─────────────────────────────────────────────────────────────────
counts        = df['Predicted_Class'].value_counts()
avg_att       = df['Attendance_Pct'].mean()
remedial_count = (df['Remedial_Alert'].notna() & (df['Remedial_Alert'] != 'None')).sum()

c1, c2, c3, c4, c5, c6 = st.columns(6)
cards = [
    (c1, "total",    "purple", "Total Students",  str(len(df)),                    "In the dataset"),
    (c2, "excel",    "green",  "Excellent",        str(counts.get('Excellent', 0)), "CGPA ≥ 9.0"),
    (c3, "good",     "blue",   "Good",             str(counts.get('Good', 0)),      "CGPA 8.0 – 9.0"),
    (c4, "risk",     "red",    "At Risk",          str(counts.get('At Risk', 0)),   "CGPA < 6.0"),
    (c5, "att",      "orange", "Avg Attendance",   f"{avg_att:.1f}%",               "Class average"),
    (c6, "remedial", "red",    "Need Remedial",    str(remedial_count),             "Score below 40"),
]
for col, cls, color, label, value, sub in cards:
    with col:
        st.markdown(f"""
        <div class="metric-card {cls}">
          <div class="metric-label">{label}</div>
          <div class="metric-value {color}">{value}</div>
          <div class="metric-sub">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊  Analytics",
    "🤖  AI Predictor",
    "🚨  Alerts",
    "📋  Student Table",
    "🌳  Model Insights"
])

# ══════════════════════════════════════════
#  TAB 1 — Analytics
# ══════════════════════════════════════════
with tab1:
    r1c1, r1c2 = st.columns(2)

    with r1c1:
        fig = px.pie(df, names='Predicted_Class',
                     color='Predicted_Class', color_discrete_map=CLASS_COLORS, hole=0.55)
        fig.update_traces(textfont_size=12, marker=dict(line=dict(color='#08090f', width=2)))
        fig.update_layout(title=dict(text="Predicted Class Distribution", font=dict(size=13, color='#8890b5')),
                          **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with r1c2:
        avg_cgpa = df.groupby('Predicted_Class')['CGPA'].mean().reset_index()
        order = ['Excellent', 'Good', 'Average', 'At Risk']
        avg_cgpa['Predicted_Class'] = pd.Categorical(avg_cgpa['Predicted_Class'], categories=order, ordered=True)
        avg_cgpa = avg_cgpa.sort_values('Predicted_Class')
        fig = px.bar(avg_cgpa, x='Predicted_Class', y='CGPA',
                     color='Predicted_Class', color_discrete_map=CLASS_COLORS, text_auto='.2f')
        fig.update_traces(marker_line_width=0, textposition='outside',
                          textfont=dict(size=11, color='#8890b5'))
        fig.update_layout(title=dict(text="Average CGPA by Predicted Class", font=dict(size=13, color='#8890b5')),
                          showlegend=False, **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    r2c1, r2c2 = st.columns(2)

    with r2c1:
        fig = px.scatter(df, x='Attendance_Pct', y='Predicted_GPA',
                         color='Predicted_Class', color_discrete_map=CLASS_COLORS,
                         hover_data=['Student_Name', 'Reg_No'],
                         labels={'Attendance_Pct': 'Attendance (%)', 'Predicted_GPA': 'Predicted CGPA'})
        fig.add_vline(x=75, line_dash='dash', line_color='#ff4d6d',
                      annotation_text='75% line', annotation_font_color='#ff4d6d')
        fig.update_layout(title=dict(text="Attendance vs Predicted CGPA", font=dict(size=13, color='#8890b5')),
                          **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with r2c2:
        fig = px.scatter(df, x='SGPA', y='CGPA',
                         color='Predicted_Class', color_discrete_map=CLASS_COLORS,
                         hover_data=['Student_Name'],
                         labels={'SGPA': '5th Sem SGPA', 'CGPA': 'Cumulative CGPA'})
        fig.update_layout(title=dict(text="SGPA vs CGPA", font=dict(size=13, color='#8890b5')),
                          **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(df, x='Attendance_Pct', color='Predicted_Class',
                       color_discrete_map=CLASS_COLORS, nbins=20, barmode='overlay',
                       opacity=0.75, labels={'Attendance_Pct': 'Attendance (%)'})
    fig.update_layout(title=dict(text="Attendance Distribution by Class", font=dict(size=13, color='#8890b5')),
                      **PLOTLY_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════
#  TAB 2 — AI PREDICTOR (new tab)
# ══════════════════════════════════════════
with tab2:
    st.markdown("""
    <div style='margin-bottom:24px'>
      <div style='font-family:Syne,sans-serif;font-size:20px;font-weight:800;color:#e8eaf6'>
        🤖 AI-Powered Performance Predictor
      </div>
      <div style='font-size:13px;color:#5a5f7d;margin-top:5px'>
        Enter a student's academic data to get predicted performance class,
        estimated CGPA, confidence scores, and personalised feedback.
      </div>
    </div>
    """, unsafe_allow_html=True)

    left_col, right_col = st.columns([1, 1], gap="large")

    # ── INPUT FORM ────────────────────────────────────────────────────────────
    with left_col:
        st.markdown('<div class="ai-pred-card">', unsafe_allow_html=True)
        st.markdown("#### 📝 Student Profile Input")

        p_sgpa = st.number_input("Last Semester SGPA", 0.0, 10.0, 7.5, 0.1,
                                  key="ai_sgpa", help="Grade point average for the previous semester (0–10)")
        p_att  = st.slider("Attendance %", 0, 100, 75, key="ai_att",
                            help="Overall attendance percentage")

        st.markdown("**Internal Assessment (FA) — Max 60**")
        fa_c1, fa_c2, fa_c3 = st.columns(3)
        p_m1fa = fa_c1.number_input("Major FA",  0, 60, 40, key="ai_m1fa")
        p_c1fa = fa_c2.number_input("Core 1 FA", 0, 60, 40, key="ai_c1fa")
        p_c2fa = fa_c3.number_input("Core 2 FA", 0, 60, 40, key="ai_c2fa")

        st.markdown("**End Semester Exam (SA) — Max 40**")
        sa_c1, sa_c2, sa_c3 = st.columns(3)
        p_m1sa = sa_c1.number_input("Major SA",  0, 40, 28, key="ai_m1sa")
        p_c1sa = sa_c2.number_input("Core 1 SA", 0, 40, 28, key="ai_c1sa")
        p_c2sa = sa_c3.number_input("Core 2 SA", 0, 40, 28, key="ai_c2sa")

        predict_btn = st.button("🔮  Predict Performance", use_container_width=True,
                                type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── RESULTS ───────────────────────────────────────────────────────────────
    with right_col:
        # Build input vector
        ai_input = np.array([[p_sgpa, p_m1fa, p_m1sa, p_c1fa, p_c1sa, p_c2fa, p_c2sa, p_att]])

        # Predict
        pred_class = clf.predict(ai_input)[0]
        pred_gpa   = round(float(reg.predict(ai_input)[0]), 2)

        # Class probabilities
        proba      = clf.predict_proba(ai_input)[0]
        class_order = clf.classes_  # e.g. ['At Risk','Average','Excellent','Good']

        # ── Result card ──────────────────────────────────────────────────────
        confidence = round(float(max(proba)) * 100, 1)
        st.markdown(f"""
        <div class="ai-result-box" style="background:{BG_MAP[pred_class]};
             border:2px solid {BORDER_MAP[pred_class]}60;">
          <div class="ai-class-label" style="color:{BORDER_MAP[pred_class]}">
            {pred_class}
          </div>
          <div class="ai-gpa-label">Predicted CGPA: {pred_gpa:.2f}</div>
          <div class="ai-conf-label">Model confidence: {confidence}%</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Confidence bar chart ──────────────────────────────────────────────
        prob_df = pd.DataFrame({'Class': class_order, 'Probability': proba * 100})
        fig_prob = px.bar(
            prob_df, x='Class', y='Probability',
            color='Class', color_discrete_map=CLASS_COLORS,
            text=[f"{p:.1f}%" for p in prob_df['Probability']],
            labels={'Probability': 'Confidence (%)'},
        )
        fig_prob.update_traces(marker_line_width=0, textposition='outside',
                               textfont=dict(size=11, color='#8890b5'))
        fig_prob.update_layout(
            showlegend=False, height=220,
            title=dict(text="Class Confidence Breakdown", font=dict(size=12, color='#8890b5')),
            yaxis=dict(range=[0, 115], **PLOTLY_LAYOUT['yaxis']),
            **{k: v for k, v in PLOTLY_LAYOUT.items() if k != 'yaxis'}
        )
        st.plotly_chart(fig_prob, use_container_width=True)

        # ── Feature contribution radar ────────────────────────────────────────
        imp_vals    = clf.feature_importances_
        norm_input  = ai_input[0] / np.array([10, 60, 40, 60, 40, 60, 40, 100])  # normalise 0-1
        contribution = norm_input * imp_vals
        contribution = contribution / contribution.sum() * 100  # % contribution

        # Convert hex color to rgba for Plotly (hex+'20' is invalid in Plotly)
        def hex_to_rgba(hex_color: str, alpha: float = 0.12) -> str:
            h = hex_color.lstrip('#')
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return f'rgba({r},{g},{b},{alpha})'

        radar_fill_color = hex_to_rgba(BORDER_MAP[pred_class], 0.15)

        radar_labels = [FEATURE_LABELS[f] for f in FEATURES]
        fig_radar = go.Figure(go.Scatterpolar(
            r=list(contribution) + [contribution[0]],
            theta=radar_labels + [radar_labels[0]],
            fill='toself',
            fillcolor=radar_fill_color,
            line_color=BORDER_MAP[pred_class],
            name='Contribution'
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor='rgba(0,0,0,0)',
                radialaxis=dict(visible=True, color='#3a3f5c', gridcolor='#1e2035'),
                angularaxis=dict(color='#5a5f7d', gridcolor='#1e2035')
            ),
            showlegend=False, height=280,
            title=dict(text="Feature Contribution to Prediction", font=dict(size=12, color='#8890b5')),
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(t=50, b=20, l=40, r=40),
            font=dict(family='Manrope', color='#8890b5', size=11)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Personalised Feedback ─────────────────────────────────────────────────
    st.markdown('<div class="section-title">💡 Personalised Feedback & Recommendations</div>',
                unsafe_allow_html=True)

    # Compute per-subject totals & flags
    m1_total   = p_m1fa + p_m1sa
    c1_total   = p_c1fa + p_c1sa
    c2_total   = p_c2fa + p_c2sa
    low_subjs  = []
    if m1_total < 40: low_subjs.append("Major Subject")
    if c1_total < 40: low_subjs.append("Core 1")
    if c2_total < 40: low_subjs.append("Core 2")

    high_subjs = []
    if m1_total >= 85: high_subjs.append("Major Subject")
    if c1_total >= 85: high_subjs.append("Core 1")
    if c2_total >= 85: high_subjs.append("Core 2")
    if p_sgpa   >= 9.0: high_subjs.append("Previous SGPA")

    # Build feedback items based on actual values
    feedback_items = []

    # --- Attendance feedback
    if p_att < 60:
        feedback_items.append(("🔴", "Critical attendance shortage",
            f"Attendance of {p_att}% is critically low. Most universities require ≥75%. "
            "Risk of de-barring from exams. Immediate corrective action needed."))
    elif p_att < 75:
        feedback_items.append(("🟠", "Attendance below threshold",
            f"Attendance is {p_att}% — below the 75% minimum. Prioritise regular class "
            "attendance to avoid academic penalties."))
    elif p_att < 85:
        feedback_items.append(("🟡", "Acceptable attendance",
            f"Attendance is {p_att}%. Aim for 85%+ to build a strong academic record and "
            "improve outcomes."))
    else:
        feedback_items.append(("🟢", "Excellent attendance",
            f"Outstanding attendance at {p_att}%. Keep it up — consistent presence "
            "strongly correlates with academic success."))

    # --- SGPA trend
    if p_sgpa < 5.0:
        feedback_items.append(("🔴", "SGPA requires urgent attention",
            f"SGPA of {p_sgpa} reflects significant academic difficulty. Seek faculty "
            "mentoring immediately and enrol in remedial or tutorial sessions."))
    elif p_sgpa < 6.5:
        feedback_items.append(("🟠", "SGPA needs improvement",
            f"SGPA of {p_sgpa} shows scope for improvement. Identify weak areas and "
            "form study groups. Target ≥7.0 this semester."))
    elif p_sgpa < 8.5:
        feedback_items.append(("🟡", "Good academic standing",
            f"SGPA of {p_sgpa} is solid. Focus on consistent performance across all "
            "subjects and aim for 8.5+ to move into the 'Good'/'Excellent' tier."))
    else:
        feedback_items.append(("🟢", "Outstanding SGPA",
            f"SGPA of {p_sgpa} is excellent. Maintain the momentum and target a "
            "cumulative CGPA above 9.0."))

    # --- Subject-level feedback
    if low_subjs:
        subj_str = ", ".join(low_subjs)
        feedback_items.append(("🚨", "Remedial classes recommended",
            f"Marks below 40 in: **{subj_str}**. Remedial/extra classes are strongly "
            "advised. Focus on understanding fundamentals and past question papers."))

    if m1_total < 60:
        feedback_items.append(("📖", "Major Subject needs focus",
            f"Total Major Subject score of {m1_total}/100 indicates gaps. Allocate more "
            "study time and consult faculty for topic-specific guidance."))

    if c1_total < 60:
        feedback_items.append(("📖", "Core 1 needs focus",
            f"Total Core 1 score of {c1_total}/100. Revisit core concepts and practise "
            "previous years' questions to improve."))

    if c2_total < 60:
        feedback_items.append(("📖", "Core 2 needs focus",
            f"Total Core 2 score of {c2_total}/100. Consider peer study sessions "
            "and targeted revision for this subject."))

    # --- Class-level advice
    if pred_class == 'At Risk':
        feedback_items.append(("🆘", "Immediate academic counseling required",
            "This student is at risk of academic failure. Recommend scheduling a "
            "mandatory meeting with the academic counselor within this week. A personalised "
            "improvement plan (PIP) should be drawn up with clear milestones."))
        feedback_items.append(("📅", "Create a structured study timetable",
            "A day-by-day study plan focusing on weak subjects is critical. "
            "Limit screen time and use the Pomodoro technique (25-min focused study blocks)."))

    elif pred_class == 'Average':
        feedback_items.append(("⚡", "Targeted improvement plan",
            "With focused effort, this student can move to 'Good' class. "
            "Set a target CGPA of 8.0 and work backwards — identify the exact "
            "marks needed per subject to reach it."))
        feedback_items.append(("🤝", "Peer mentoring recommended",
            "Pair with a higher-performing peer for collaborative study sessions. "
            "Group learning improves retention and motivation."))

    elif pred_class == 'Good':
        feedback_items.append(("🎯", "Close to Excellent — push harder",
            "This student is one strong semester away from 'Excellent'. Focus on "
            "internal assessment quality and consistent SA preparation to reach CGPA 9.0+."))
        feedback_items.append(("🏆", "Consider competitive opportunities",
            "Explore internships, paper presentations, or hackathons to build "
            "a stronger academic profile alongside marks."))

    elif pred_class == 'Excellent':
        feedback_items.append(("🌟", "Exceptional performance",
            "This student is performing at the highest level. Encourage mentoring "
            "junior students, research projects, and preparation for merit scholarships."))
        feedback_items.append(("🚀", "Advanced learning pathways",
            "Consider certification courses, research participation, or competitive "
            "exams (GATE, placements) to leverage this academic excellence."))

    # --- Render feedback
    fb_col1, fb_col2 = st.columns(2)
    for i, (icon, title, body) in enumerate(feedback_items):
        target = fb_col1 if i % 2 == 0 else fb_col2
        with target:
            st.markdown(f"""
            <div class="feedback-box" style="margin-bottom:14px;">
              <div class="feedback-title">{icon} {title}</div>
              <div style='font-size:13px;color:#c9cde8;line-height:1.6'>{body}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Strengths & Weaknesses pills ─────────────────────────────────────────
    if high_subjs or low_subjs:
        st.markdown('<div class="section-title">📌 Quick Profile Snapshot</div>',
                    unsafe_allow_html=True)
        snap_c1, snap_c2 = st.columns(2)
        with snap_c1:
            st.markdown("**Strengths**")
            if high_subjs:
                pills = " ".join([f'<span class="strength-pill">✅ {s}</span>' for s in high_subjs])
                st.markdown(pills, unsafe_allow_html=True)
            if p_att >= 85:
                st.markdown('<span class="strength-pill">✅ Attendance</span>', unsafe_allow_html=True)
            if not high_subjs and p_att < 85:
                st.markdown('<span style="color:#5a5f7d;font-size:13px">No standout strengths identified yet</span>',
                            unsafe_allow_html=True)
        with snap_c2:
            st.markdown("**Areas to Improve**")
            if low_subjs:
                pills = " ".join([f'<span class="weakness-pill">⚠️ {s}</span>' for s in low_subjs])
                st.markdown(pills, unsafe_allow_html=True)
            if p_att < 75:
                st.markdown('<span class="weakness-pill">⚠️ Attendance</span>', unsafe_allow_html=True)
            if not low_subjs and p_att >= 75:
                st.markdown('<span style="color:#5a5f7d;font-size:13px">No critical weak areas</span>',
                            unsafe_allow_html=True)

    # ── Early-warning alert ───────────────────────────────────────────────────
    warnings = []
    if p_att < 75:
        warnings.append(f"Attendance {p_att}% — below 75% minimum")
    if low_subjs:
        warnings.append(f"Below 40 marks in: {', '.join(low_subjs)}")
    if pred_class == 'At Risk':
        warnings.append("Predicted class: At Risk (CGPA < 6.0)")
    if pred_gpa < 5.0:
        warnings.append(f"Predicted CGPA of {pred_gpa:.2f} is critically low")

    if warnings:
        st.markdown('<div class="section-title">🚨 Early Warning Alerts</div>', unsafe_allow_html=True)
        alert_html = "".join([
            f'<div class="alert-risk"><div class="alert-name">⚠️ {w}</div></div>'
            for w in warnings
        ])
        st.markdown(alert_html, unsafe_allow_html=True)
        st.error("**Action Required:** This student needs immediate faculty / counselor intervention.")
    else:
        st.success("✅ No immediate warnings — student appears to be on a healthy academic track.")


# ══════════════════════════════════════════
#  TAB 3 — Alerts
# ══════════════════════════════════════════
with tab3:
    al1, al2 = st.columns(2)

    with al1:
        st.markdown('<div class="section-title">🚨 At-Risk Students — Counseling Required</div>',
                    unsafe_allow_html=True)
        risk_df = df[df['Predicted_Class'] == 'At Risk'][
            ['Student_Name', 'Reg_No', 'SGPA', 'CGPA', 'Predicted_GPA', 'Attendance_Pct']
        ].sort_values('CGPA')

        if risk_df.empty:
            st.success("No at-risk students in the dataset ✅")
        else:
            for _, row in risk_df.iterrows():
                att_warn = " ⚠️ Low Attendance" if row['Attendance_Pct'] < 75 else ""
                st.markdown(f"""
                <div class="alert-risk">
                  <div class="alert-name">{row['Student_Name']}</div>
                  <div class="alert-detail">
                    {row['Reg_No']} &nbsp;|&nbsp; SGPA: {row['SGPA']} &nbsp;|&nbsp;
                    CGPA: {row['CGPA']} &nbsp;|&nbsp; Attendance: {row['Attendance_Pct']:.1f}%{att_warn}
                  </div>
                </div>
                """, unsafe_allow_html=True)

    with al2:
        st.markdown('<div class="section-title">📚 Remedial Classes — Marks Below 40</div>',
                    unsafe_allow_html=True)
        rem_df = df[df['Remedial_Alert'].notna() & (df['Remedial_Alert'] != 'None')][
            ['Student_Name', 'Reg_No', 'Remedial_Alert', 'Predicted_Class']
        ]
        if rem_df.empty:
            st.success("No students require remedial classes ✅")
        else:
            for _, row in rem_df.iterrows():
                st.markdown(f"""
                <div class="alert-remedial">
                  <div class="alert-name">{row['Student_Name']}</div>
                  <div class="alert-detail">
                    {row['Reg_No']} &nbsp;|&nbsp; Subjects: {row['Remedial_Alert']}
                    &nbsp;|&nbsp; Class: {row['Predicted_Class']}
                  </div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">📉 Below 75% Attendance</div>', unsafe_allow_html=True)
    low_att = df[df['Attendance_Pct'] < 75][
        ['Student_Name', 'Reg_No', 'Attendance_Pct', 'SGPA', 'Predicted_Class']
    ].sort_values('Attendance_Pct')
    if len(low_att):
        st.dataframe(
            low_att.rename(columns={'Attendance_Pct': 'Attendance (%)', 'Predicted_Class': 'Predicted Class'}),
            use_container_width=True, hide_index=True
        )
    else:
        st.success("All students have attendance above 75% ✅")


# ══════════════════════════════════════════
#  TAB 4 — Student Table
# ══════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">📋 Master Student List</div>', unsafe_allow_html=True)

    fc1, fc2, fc3 = st.columns([2, 2, 1])
    with fc1:
        search = st.text_input("Search by name or reg no", placeholder="Type to search...")
    with fc2:
        class_filter = st.multiselect("Filter by Predicted Class",
                                      options=['Excellent', 'Good', 'Average', 'At Risk'],
                                      default=['Excellent', 'Good', 'Average', 'At Risk'])
    with fc3:
        sort_by = st.selectbox("Sort by", ['CGPA ↓', 'SGPA ↓', 'Attendance ↓', 'Name ↑'])

    filtered = df[df['Predicted_Class'].isin(class_filter)].copy()
    if search:
        mask = (filtered['Student_Name'].str.contains(search, case=False, na=False) |
                filtered['Reg_No'].str.contains(search, case=False, na=False))
        filtered = filtered[mask]

    sort_map = {'CGPA ↓': ('CGPA', False), 'SGPA ↓': ('SGPA', False),
                'Attendance ↓': ('Attendance_Pct', False), 'Name ↑': ('Student_Name', True)}
    scol, sasc = sort_map[sort_by]
    filtered = filtered.sort_values(scol, ascending=sasc)

    display_cols = {
        'Sl_No': '#', 'Reg_No': 'Reg No', 'Student_Name': 'Student Name',
        'SGPA': 'SGPA', 'CGPA': 'CGPA',
        'Major1_Total': 'Major', 'Core1_Total': 'Core 1', 'Core2_Total': 'Core 2',
        'Attendance_Pct': 'Attendance %',
        'Predicted_Class': 'Predicted Class', 'Predicted_GPA': 'Predicted GPA',
        'Remedial_Alert': 'Remedial'
    }
    # Only include columns that exist in filtered df
    existing_cols = {k: v for k, v in display_cols.items() if k in filtered.columns}
    table = filtered[list(existing_cols.keys())].rename(columns=existing_cols)
    st.dataframe(table, use_container_width=True, hide_index=True, height=520)
    st.caption(f"Showing {len(filtered)} of {len(df)} students")


# ══════════════════════════════════════════
#  TAB 5 — Model Insights
# ══════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">🌳 Random Forest — Feature Importance</div>',
                unsafe_allow_html=True)

    imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values()
    imp.index = [FEATURE_LABELS[f] for f in imp.index]

    fig = go.Figure(go.Bar(
        x=imp.values, y=imp.index,
        orientation='h',
        marker=dict(
            color=imp.values,
            colorscale=[[0, '#1e2035'], [0.4, '#7c5cfc'], [1, '#00e5a0']],
            line=dict(width=0)
        ),
        text=[f'{v:.3f}' for v in imp.values],
        textposition='outside',
        textfont=dict(size=11, color='#8890b5')
    ))
    fig.update_layout(
        title=dict(text="Which features matter most to the model?", font=dict(size=13, color='#8890b5')),
        xaxis_title='Importance Score', height=380,
        **PLOTLY_LAYOUT
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Correlation Heatmap ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">🔥 Feature Correlation Heatmap</div>',
                unsafe_allow_html=True)

    CORR_COLS = ['SGPA', 'Major1_FA', 'Major1_SA', 'Core1_FA', 'Core1_SA',
                 'Core2_FA', 'Core2_SA', 'Attendance_Pct', 'CGPA']
    CORR_LABELS = ['Last Sem SGPA', 'Major FA', 'Major SA',
                   'Core1 FA', 'Core1 SA', 'Core2 FA', 'Core2 SA',
                   'Attendance %', 'CGPA']

    corr_df  = df[[c for c in CORR_COLS if c in df.columns]].copy()
    corr_df.columns = CORR_LABELS[:len(corr_df.columns)]
    corr_mat = corr_df.corr().round(2)
    n        = len(corr_mat)

    # Lower-triangle only (upper triangle set to None)
    z_lower = [[corr_mat.iloc[i, j] if i >= j else None
                for j in range(n)] for i in range(n)]

    colorscale = [
        [0.0,  '#d73027'], [0.25, '#f46d43'],
        [0.45, '#fee08b'], [0.5,  '#ffffbf'],
        [0.55, '#d9ef8b'], [0.75, '#66bd63'],
        [1.0,  '#1a9850'],
    ]

    fig_corr = go.Figure(go.Heatmap(
        z=z_lower,
        x=CORR_LABELS[:n],
        y=CORR_LABELS[:n],
        colorscale=colorscale,
        zmid=0, zmin=-1, zmax=1,
        text=[[f'{corr_mat.iloc[i,j]:.2f}' if i >= j else ''
               for j in range(n)] for i in range(n)],
        texttemplate='%{text}',
        textfont=dict(size=10, color='#1a1a2e'),
        hoverongaps=False,
        colorbar=dict(
            title=dict(text='Correlation', font=dict(color='#8890b5', size=11)),
            tickfont=dict(color='#8890b5', size=10),
            thickness=14, len=0.7
        ),
        xgap=2, ygap=2
    ))
    fig_corr.update_layout(
        title=dict(text='How features relate to each other and to CGPA',
                   font=dict(size=13, color='#8890b5')),
        height=480,
        xaxis=dict(tickangle=-35, tickfont=dict(size=10), gridcolor='rgba(0,0,0,0)'),
        yaxis=dict(tickfont=dict(size=10), gridcolor='rgba(0,0,0,0)', autorange='reversed'),
        **{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ('xaxis', 'yaxis')}
    )
    st.plotly_chart(fig_corr, use_container_width=True)
    st.caption(
        "Lower triangle shown. Values close to **+1** (green) = strong positive correlation; "
        "close to **-1** (red) = inverse correlation. "
        "The **CGPA** row reveals which features most strongly predict overall performance."
    )

    # ── Class-wise avg marks comparison
    st.markdown('<div class="section-title">📊 Average Marks by Predicted Class</div>',
                unsafe_allow_html=True)

    mark_cols   = ['Major1_FA', 'Major1_SA', 'Core1_FA', 'Core1_SA', 'Core2_FA', 'Core2_SA']
    mark_labels = ['Major FA', 'Major SA', 'Core1 FA', 'Core1 SA', 'Core2 FA', 'Core2 SA']

    # Only use columns that exist
    mark_cols = [c for c in mark_cols if c in df.columns]
    mark_labels = mark_labels[:len(mark_cols)]

    avg_marks = df.groupby('Predicted_Class')[mark_cols].mean()

    fig = go.Figure()
    for cls in ['Excellent', 'Good', 'Average', 'At Risk']:
        if cls in avg_marks.index:
            fig.add_trace(go.Bar(
                name=cls, x=mark_labels, y=avg_marks.loc[cls].values,
                marker_color=CLASS_COLORS[cls],
                marker_line_width=0, opacity=0.85
            ))
    fig.update_layout(
        barmode='group', height=360,
        title=dict(text="Average FA/SA Marks per Subject — by Performance Class",
                   font=dict(size=13, color='#8890b5')),
        **PLOTLY_LAYOUT
    )
    st.plotly_chart(fig, use_container_width=True)

    # Model metrics
    st.markdown('<div class="section-title">ℹ️ Model Performance Metrics</div>',
                unsafe_allow_html=True)
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Classifier Accuracy",  f"{clf_acc*100:.1f}%")
    mc2.metric("Regressor R² Score",   f"{reg_r2:.3f}")
    mc3.metric("Trees (estimators)",   "250")
    mc4.metric("Train / Test Split",   "80% / 20%")

    st.info(
        "**Algorithm:** Random Forest (250 trees, random_state=42) trained on 80% of data, "
        "evaluated on a held-out 20% test set. Metrics shown are out-of-sample (unseen data)."
    )
