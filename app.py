import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="CardioScan AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=Outfit:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"], .stApp {
    font-family: 'Outfit', sans-serif;
    background: #0a0a0f !important;
    color: #e2e0f0;
}

/* ── Watermark heart ── */
.heart-watermark {
    position: fixed;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 80vw;
    height: 80vw;
    pointer-events: none;
    z-index: 0;
    opacity: 1;
    animation: heartbeat 4s ease-in-out infinite;
}

@keyframes heartbeat {
    0%, 100% { transform: translate(-50%, -50%) scale(1);    }
    50%       { transform: translate(-50%, -50%) scale(1.03); }
}

/* ── Layout ── */
.block-container {
    position: relative;
    z-index: 1;
    max-width: 1100px !important;
    padding: 2.5rem 2rem 4rem !important;
}

/* ── Hero ── */
.hero-wrap {
    text-align: center;
    margin-bottom: 3rem;
}
.hero-badge {
    display: inline-block;
    font-size: 0.68rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #e85d9a;
    border: 1px solid rgba(232,93,154,0.35);
    border-radius: 40px;
    padding: 0.3rem 1rem;
    margin-bottom: 1.2rem;
    background: rgba(232,93,154,0.06);
}
.hero-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: clamp(2.8rem, 6vw, 4.8rem);
    font-weight: 300;
    line-height: 1.1;
    color: #f5f0ff;
    margin-bottom: 0.6rem;
}
.hero-title em { font-style: italic; color: #e85d9a; }
.hero-sub {
    font-size: 0.93rem;
    color: #7a7890;
    font-weight: 300;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.6;
}

/* ── Section titles ── */
.section-head {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 2.2rem 0 1.2rem;
}
.section-head .dot {
    width: 6px; height: 6px;
    background: #e85d9a;
    border-radius: 50%;
    flex-shrink: 0;
}
.section-head span {
    font-size: 0.68rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #e85d9a;
    font-weight: 500;
}
.section-head::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(232,93,154,0.3), transparent);
}

/* ── Inputs ── */
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #e2e0f0 !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1rem !important;
    transition: border-color 0.2s, background 0.2s !important;
}
.stTextInput > div > div > input:focus {
    border-color: rgba(232,93,154,0.6) !important;
    background: rgba(232,93,154,0.05) !important;
    box-shadow: 0 0 0 3px rgba(232,93,154,0.1) !important;
    outline: none !important;
}
.stTextInput > div > div > input::placeholder { color: #4a4860 !important; }

.stTextInput label, .stSelectbox label, .stNumberInput label {
    color: #9896b0 !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

.stSelectbox > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #e2e0f0 !important;
}
.stSelectbox > div > div:focus-within {
    border-color: rgba(232,93,154,0.6) !important;
    box-shadow: 0 0 0 3px rgba(232,93,154,0.1) !important;
}

/* ── Button ── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #e85d9a 0%, #c0336e 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.9rem 2rem !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 8px 32px rgba(232,93,154,0.3) !important;
    margin-top: 1.5rem !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 14px 40px rgba(232,93,154,0.45) !important;
}

/* ── Result ── */
.result-card {
    border-radius: 20px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin: 2rem 0;
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: "♥";
    position: absolute;
    right: -10px; bottom: -50px;
    font-size: 180px;
    opacity: 0.07;
    line-height: 1;
}
.result-high {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(185,28,28,0.08));
    border: 1px solid rgba(239,68,68,0.3);
}
.result-low {
    background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(4,120,87,0.08));
    border: 1px solid rgba(16,185,129,0.3);
}
.result-icon { font-size: 2.8rem; margin-bottom: 0.5rem; }
.result-label {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2.2rem;
    font-weight: 400;
    color: #f5f0ff;
    margin-bottom: 0.4rem;
}
.result-pct-high { color: #f87171; font-size: 1.05rem; }
.result-pct-low  { color: #34d399; font-size: 1.05rem; }
.progress-track {
    background: rgba(255,255,255,0.08);
    border-radius: 99px;
    height: 8px;
    width: 80%;
    margin: 1rem auto;
    overflow: hidden;
}
.progress-fill-high {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #f87171, #ef4444);
}
.progress-fill-low {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #34d399, #10b981);
}
.result-note { font-size: 0.83rem; color: #6b6880; margin-top: 0.75rem; }

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
    padding: 0.8rem 1rem !important;
}
[data-testid="metric-container"] label { color: #7a7890 !important; font-size: 0.78rem !important; }
[data-testid="stMetricValue"] { color: #e85d9a !important; font-size: 1.4rem !important; }

/* ── Table ── */
.stDataFrame thead th {
    background: rgba(232,93,154,0.12) !important;
    color: #e85d9a !important;
    font-size: 0.73rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
}
.stDataFrame tbody td { color: #c8c5dd !important; font-size: 0.9rem !important; }

hr { border-color: rgba(255,255,255,0.06) !important; margin: 2rem 0 !important; }

.hint { font-size: 0.73rem; color: #4a4860; margin-top: -0.5rem; margin-bottom: 0.5rem; }
</style>


""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH  = Path("models/best_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")
META_PATH   = Path("models/meta.pkl")

def load_artifacts():
    if not MODEL_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)

# ── Heart Watermark via components.html (bypasses Streamlit sandbox) ──────────
components.html("""
<!DOCTYPE html>
<html>
<head>
<style>
  * { margin: 0; padding: 0; }
  body { background: transparent; overflow: hidden; }
  #heart {
    position: fixed;
    top: 50vh;
    left: 50vw;
    transform: translate(-50%, -50%);
    width: 85vw;
    height: 85vw;
    pointer-events: none;
    z-index: 999999;
    animation: hb 4s ease-in-out infinite;
  }
  @keyframes hb {
    0%,100% { transform: translate(-50%,-50%) scale(1.00); opacity: 1; }
    50%      { transform: translate(-50%,-50%) scale(1.05); opacity: 0.7; }
  }
</style>
</head>
<body>
<svg id="heart" viewBox="0 0 100 90" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="hg" cx="50%" cy="40%" r="65%">
      <stop offset="0%"   stop-color="#e85d9a" stop-opacity="0.18"/>
      <stop offset="60%"  stop-color="#c0336e" stop-opacity="0.07"/>
      <stop offset="100%" stop-color="#800040" stop-opacity="0.01"/>
    </radialGradient>
  </defs>
  <path fill="url(#hg)" stroke="#e85d9a" stroke-width="0.4" stroke-opacity="0.15"
    d="M50 85
       C50 85 5 55 5 28
       C5 14 16 5 28 5
       C36 5 44 9 50 16
       C56 9 64 5 72 5
       C84 5 95 14 95 28
       C95 55 50 85 50 85Z"/>
</svg>

<script>
  // Break out of iframe and inject into parent Streamlit page
  var svg = document.getElementById('heart').outerHTML;
  var style = document.createElement('style');
  style.textContent = `
    #wm-heart {
      position: fixed !important;
      top: 50vh !important;
      left: 50vw !important;
      transform: translate(-50%, -50%) !important;
      width: 85vw !important;
      height: 85vw !important;
      pointer-events: none !important;
      z-index: 0 !important;
      animation: wmhb 4s ease-in-out infinite !important;
    }
    @keyframes wmhb {
      0%,100% { transform: translate(-50%,-50%) scale(1.00); }
      50%      { transform: translate(-50%,-50%) scale(1.05); }
    }
  `;

  function inject() {
    var parent = window.parent.document;
    if (parent.getElementById('wm-heart')) return;

    if (!parent.getElementById('wm-heart-style')) {
      style.id = 'wm-heart-style';
      parent.head.appendChild(style);
    }

    var div = parent.createElement('div');
    div.id = 'wm-heart';
    div.innerHTML = svg.replace('id="heart"', '').replace(
      '<svg', '<svg style="width:100%;height:100%"'
    );
    parent.body.appendChild(div);
  }

  inject();
  // Re-inject if Streamlit re-renders wipe it
  new MutationObserver(inject).observe(
    window.parent.document.body, {childList: true, subtree: false}
  );
</script>
</body>
</html>
""", height=0, scrolling=False)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
    <div class="hero-badge">AI-Powered Cardiovascular Analysis</div>
    <div class="hero-title">CardioScan <em>AI</em></div>
    <p class="hero-sub">Enter your medical parameters below for an instant heart disease risk assessment powered by machine learning.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    with st.spinner("🔄 Training model for the first time... please wait ~30 seconds"):
        try:
            import train
        except Exception as e:
            st.error(f"Training failed: {e}")
            st.stop()
    st.rerun()

model, scaler = load_artifacts()
if model is None:
    st.error("Model failed to load.")
    st.stop()

# Model info strip
meta = joblib.load(META_PATH)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Model", meta.get("model_name", "—"))
m2.metric("Accuracy", f"{meta.get('accuracy',0)*100:.1f}%")
m3.metric("AUC-ROC", f"{meta.get('roc_auc',0):.3f}")
m4.metric("Dataset", "UCI Cleveland")

st.markdown("<hr>", unsafe_allow_html=True)

# ── Helper ────────────────────────────────────────────────────────────────────
def num_input(label, placeholder, min_v, max_v, default, hint=""):
    val = st.text_input(label, value=str(default), placeholder=placeholder)
    if hint:
        st.markdown(f'<p class="hint">{hint}</p>', unsafe_allow_html=True)
    try:
        v = float(val)
        if v < min_v or v > max_v:
            st.warning(f"⚠ Expected between {min_v} and {max_v}")
            return float(default)
        return v
    except ValueError:
        if val.strip() != "":
            st.warning("⚠ Please enter a valid number")
        return float(default)

# ── Section 1: Demographics ───────────────────────────────────────────────────
st.markdown('<div class="section-head"><div class="dot"></div><span>Demographics</span></div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    age = num_input("Age", "e.g. 55", 20, 80, 50, "Range: 20 – 80 years")
with c2:
    sex = st.selectbox("Biological Sex", ["Male", "Female"])
    sex_val = 1 if sex == "Male" else 0

# ── Section 2: Vitals ─────────────────────────────────────────────────────────
st.markdown('<div class="section-head"><div class="dot"></div><span>Vital Signs & Blood Work</span></div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    trestbps = num_input("Resting Blood Pressure", "e.g. 120", 80, 220, 120, "Unit: mmHg")
with c2:
    chol = num_input("Serum Cholesterol", "e.g. 200", 100, 620, 200, "Unit: mg/dl")
with c3:
    thalach = num_input("Max Heart Rate Achieved", "e.g. 150", 60, 220, 150, "Unit: bpm")

c1, c2 = st.columns(2)
with c1:
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
    fbs_val = 1 if fbs == "Yes" else 0
with c2:
    restecg_map = {"Normal": 0, "ST-T Wave Abnormality": 1, "Left Ventricular Hypertrophy": 2}
    restecg = st.selectbox("Resting ECG Result", list(restecg_map.keys()))
    restecg_val = restecg_map[restecg]

# ── Section 3: Symptoms ───────────────────────────────────────────────────────
st.markdown('<div class="section-head"><div class="dot"></div><span>Symptoms & Exercise Test</span></div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    cp_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-Anginal Pain": 2, "Asymptomatic": 3}
    cp = st.selectbox("Chest Pain Type", list(cp_map.keys()))
    cp_val = cp_map[cp]
with c2:
    exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
    exang_val = 1 if exang == "Yes" else 0
with c3:
    oldpeak = num_input("ST Depression (Oldpeak)", "e.g. 1.0", 0.0, 6.2, 1.0, "Range: 0.0 – 6.2")

# ── Section 4: Advanced ───────────────────────────────────────────────────────
st.markdown('<div class="section-head"><div class="dot"></div><span>Advanced Diagnostics</span></div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
    slope = st.selectbox("ST Slope (Peak Exercise)", list(slope_map.keys()))
    slope_val = slope_map[slope]
with c2:
    ca = st.selectbox("Major Vessels (Fluoroscopy)", [0, 1, 2, 3])
with c3:
    thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}
    thal = st.selectbox("Thalassemia Type", list(thal_map.keys()))
    thal_val = thal_map[thal]

# ── Predict ───────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
predict = st.button("🫀  Analyse My Heart Risk", use_container_width=True)

if predict:
    features = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val,
                          restecg_val, thalach, exang_val, oldpeak,
                          slope_val, ca, thal_val]])
    fs    = scaler.transform(features)
    pred  = model.predict(fs)[0]
    proba = model.predict_proba(fs)[0]
    risk  = proba[1] * 100
    safe  = proba[0] * 100

    st.markdown("<hr>", unsafe_allow_html=True)

    _, rc, _ = st.columns([1, 2, 1])
    with rc:
        if pred == 1:
            st.markdown(f"""
            <div class="result-card result-high">
                <div class="result-icon">⚠️</div>
                <div class="result-label">Higher Risk Detected</div>
                <p class="result-pct-high"><b>{risk:.1f}%</b> probability of heart disease</p>
                <div class="progress-track">
                    <div class="progress-fill-high" style="width:{risk}%"></div>
                </div>
                <p class="result-note">Please consult a cardiologist for a full evaluation.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-low">
                <div class="result-icon">✅</div>
                <div class="result-label">Lower Risk Detected</div>
                <p class="result-pct-low"><b>{safe:.1f}%</b> probability of no heart disease</p>
                <div class="progress-track">
                    <div class="progress-fill-low" style="width:{safe}%"></div>
                </div>
                <p class="result-note">Keep up your healthy habits. Regular checkups are still recommended.</p>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-head"><div class="dot"></div><span>Your Input Summary</span></div>', unsafe_allow_html=True)
    summary = pd.DataFrame({
        "Parameter": ["Age","Sex","Chest Pain","Resting BP","Cholesterol",
                      "Fasting BS","ECG","Max HR","Exercise Angina",
                      "ST Depression","ST Slope","Vessels","Thalassemia"],
        "Value":     [f"{int(age)} yrs", sex, cp, f"{int(trestbps)} mmHg",
                      f"{int(chol)} mg/dl", fbs, restecg, f"{int(thalach)} bpm",
                      exang, oldpeak, slope, ca, thal]
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.markdown("""
    <p style="text-align:center;color:#4a4860;font-size:0.78rem;margin-top:2rem;">
    ⚠️ This tool is for educational purposes only and does not constitute medical advice.
    Always consult a licensed healthcare professional.
    </p>""", unsafe_allow_html=True)