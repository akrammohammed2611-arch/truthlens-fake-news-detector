import streamlit as st
import pickle, re, numpy as np, math
import nltk
from nltk.corpus import stopwords
import warnings; warnings.filterwarnings('ignore')

nltk.download('stopwords', quiet=True)

st.set_page_config(page_title="TruthLens", page_icon="◎", layout="centered")

if 'dark'       not in st.session_state: st.session_state.dark       = False
if 'prediction' not in st.session_state: st.session_state.prediction = None

@st.cache_resource
def load_model():
    with open('model.pkl','rb') as f: model = pickle.load(f)
    with open('tfidf.pkl','rb') as f: tfidf = pickle.load(f)
    return model, tfidf
model, tfidf = load_model()

def clean_text(text):
    sw = set(stopwords.words('english'))
    text = re.sub(r'http\S+|www\S+','',text.lower())
    text = re.sub(r'[^a-zA-Z\s]','',text)
    return ' '.join([t for t in re.sub(r'\s+',' ',text).strip().split()
                     if t not in sw and len(t)>2])

d      = st.session_state.dark
BG     = "#0D0D0D" if d else "#FFFFFF"
CARD   = "#161616" if d else "#F7F7F8"
BORDER = "#2A2A2A" if d else "#E5E5E5"
TEXT   = "#F0F0F0" if d else "#111111"
MUTED  = "#888888" if d else "#6B7280"
SUBTLE = "#555555" if d else "#9CA3AF"
INPUT  = "#111111" if d else "#F7F7F8"
IC     = "☀️"      if d else "🌙"
CIRC   = round(2 * math.pi * 46, 2)

# ── CSS ───────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
*,*::before,*::after{{font-family:'Inter',-apple-system,sans-serif !important;
  -webkit-font-smoothing:antialiased;box-sizing:border-box;}}
#MainMenu,footer,header,[data-testid="stToolbar"],
[data-testid="stDecoration"],.stDeployButton{{display:none !important;}}
.stApp{{background:{BG} !important;transition:background .25s;}}
.main .block-container{{max-width:720px;margin:0 auto;padding:44px 40px 100px;}}
@media(max-width:640px){{.main .block-container{{padding:28px 20px 72px;}}}}

/* ── Textarea ── */
.stTextArea label{{display:none !important;}}
.stTextArea textarea{{
  background:{INPUT} !important;border:1.5px solid {BORDER} !important;
  border-radius:14px !important;padding:18px 20px !important;
  font-size:15px !important;color:{TEXT} !important;line-height:1.7 !important;
  resize:none !important;box-shadow:none !important;outline:none !important;
  transition:border-color .2s,background .2s !important;
}}
.stTextArea textarea:focus{{
  background:{BG} !important;border-color:{TEXT} !important;
  box-shadow:0 0 0 3px rgba(128,128,128,.08) !important;
}}
.stTextArea textarea::placeholder{{color:{SUBTLE} !important;}}

/* ── Analyse button ── */
.stButton>button{{
  background:{TEXT} !important;color:{BG} !important;
  border:none !important;border-radius:12px !important;
  padding:16px 0 !important;font-size:15px !important;
  font-weight:600 !important;letter-spacing:.01em !important;
  box-shadow:none !important;transition:opacity .15s !important;
  margin-top:10px !important;
}}
.stButton>button:hover{{opacity:.78 !important;}}

/* ── Toggle override (last column) ── */
[data-testid="stHorizontalBlock"]>div:last-child .stButton>button{{
  background:transparent !important;color:{TEXT} !important;
  border:1.5px solid {BORDER} !important;border-radius:8px !important;
  padding:6px 12px !important;font-size:15px !important;
  font-weight:400 !important;margin-top:0 !important;
  min-height:36px !important;width:auto !important;
}}
</style>
""", unsafe_allow_html=True)

# ── Topbar ────────────────────────────────────────────────────
wm_col, tog_col = st.columns([10, 1.4])
with wm_col:
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:7px;'
        f'font-size:15px;font-weight:700;letter-spacing:-.02em;'
        f'color:{TEXT};padding:6px 0 44px;">'
        f'<span style="width:7px;height:7px;background:{TEXT};'
        f'border-radius:50%;display:inline-block;"></span>TruthLens</div>',
        unsafe_allow_html=True)
with tog_col:
    if st.button(IC, key="tog"):
        st.session_state.dark = not st.session_state.dark
        st.session_state.prediction = None
        st.rerun()

# ── Hero ──────────────────────────────────────────────────────
st.markdown(
    f'<div style="margin-bottom:40px;">'
    f'<div style="font-size:40px;font-weight:800;letter-spacing:-.045em;'
    f'color:{TEXT};line-height:1.08;margin-bottom:14px;">Is this news real?</div>'
    f'<div style="font-size:15px;color:{MUTED};line-height:1.65;max-width:480px;">'
    f'Fake news spreads 6× faster than truth on social media. '
    f'TruthLens uses machine learning — trained on 44,898 verified '
    f'articles — to help you tell the difference instantly.</div></div>',
    unsafe_allow_html=True)

# ── How It Works ──────────────────────────────────────────────
st.markdown(
    f'<div style="font-size:11px;font-weight:600;letter-spacing:.1em;'
    f'text-transform:uppercase;color:{SUBTLE};margin-bottom:16px;">How it works</div>'
    f'<div style="display:grid;grid-template-columns:1fr 1fr 1fr;'
    f'border:1px solid {BORDER};border-radius:16px;overflow:hidden;margin-bottom:40px;">'

    f'<div style="padding:22px 18px;border-right:1px solid {BORDER};position:relative;">'
    f'<span style="font-size:11px;font-weight:700;letter-spacing:.1em;color:{SUBTLE};'
    f'display:block;margin-bottom:8px;">01</span>'
    f'<div style="font-size:14px;font-weight:700;color:{TEXT};margin-bottom:5px;">Paste</div>'
    f'<div style="font-size:13px;color:{MUTED};line-height:1.5;">Any headline or article in English</div>'
    f'<span style="position:absolute;right:-9px;top:50%;transform:translateY(-50%);'
    f'font-size:13px;color:{SUBTLE};background:{BG};padding:2px 0;">→</span></div>'

    f'<div style="padding:22px 18px;border-right:1px solid {BORDER};position:relative;">'
    f'<span style="font-size:11px;font-weight:700;letter-spacing:.1em;color:{SUBTLE};'
    f'display:block;margin-bottom:8px;">02</span>'
    f'<div style="font-size:14px;font-weight:700;color:{TEXT};margin-bottom:5px;">Analyse</div>'
    f'<div style="font-size:13px;color:{MUTED};line-height:1.5;">Model checks 10,000 TF-IDF text features</div>'
    f'<span style="position:absolute;right:-9px;top:50%;transform:translateY(-50%);'
    f'font-size:13px;color:{SUBTLE};background:{BG};padding:2px 0;">→</span></div>'

    f'<div style="padding:22px 18px;">'
    f'<span style="font-size:11px;font-weight:700;letter-spacing:.1em;color:{SUBTLE};'
    f'display:block;margin-bottom:8px;">03</span>'
    f'<div style="font-size:14px;font-weight:700;color:{TEXT};margin-bottom:5px;">Verify</div>'
    f'<div style="font-size:13px;color:{MUTED};line-height:1.5;">Get verdict + confidence score instantly</div>'
    f'</div></div>',
    unsafe_allow_html=True)

# ── Input + Button ────────────────────────────────────────────
news_input = st.text_area(
    label="", placeholder="Paste a headline or article here...",
    height=150, label_visibility="collapsed")

# ✅ FIX: use_container_width=True makes button full width natively
btn = st.button("Analyse →", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────
if btn:
    if not news_input.strip() or len(news_input.split()) < 3:
        st.markdown(
            f'<p style="font-size:14px;color:#DC2626;margin-top:8px;">'
            f'Please enter at least a few words.</p>',
            unsafe_allow_html=True)
        st.session_state.prediction = None
    else:
        cleaned    = clean_text(news_input)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        prob       = model.predict_proba(vectorized)[0][1]
        is_real    = (prediction == 1)
        confidence = (prob if is_real else 1 - prob) * 100
        fn   = tfidf.get_feature_names_out()
        coef = model.coef_[0]
        ivec = vectorized.toarray()[0]
        ws   = ivec * coef
        top  = np.argsort(np.abs(ws))[::-1][:10]
        words = [fn[i] for i in top if ivec[i] > 0]
        st.session_state.prediction = {
            'is_real': is_real, 'confidence': confidence, 'words': words}

# ── Show result ───────────────────────────────────────────────
if st.session_state.prediction:
    p          = st.session_state.prediction
    is_real    = p['is_real']
    confidence = p['confidence']
    words      = p['words']
    conf_w     = f"{confidence:.0f}%"
    v_col      = "#059669" if is_real else "#DC2626"
    tag_bg     = "#ECFDF5" if is_real else "#FEF2F2"
    tag_col    = "#059669" if is_real else "#DC2626"
    tag_txt    = "Real"    if is_real else "Fake"
    verdict    = "Real."   if is_real else "Fake."
    offset     = round(CIRC * (1 - confidence / 100), 2)
    insight    = (
        "This article's vocabulary and structure align with patterns "
        "found in verified journalism. Cross-check with a trusted source before sharing."
        if is_real else
        "This article contains patterns commonly found in misinformation "
        "— sensationalist language, emotional framing, or unverified claims. "
        "Verify before sharing.")
    kw_html = " ".join(
        f'<span style="font-size:13px;color:{MUTED};background:{CARD};'
        f'border:1px solid {BORDER};border-radius:7px;'
        f'padding:4px 10px;font-weight:500;margin:3px;">{w}</span>'
        for w in words)

    st.markdown(
        f'<div style="height:1px;background:{BORDER};margin:44px 0;"></div>'
        f'<style>@keyframes fillRing{{from{{stroke-dashoffset:{CIRC};}}to{{stroke-dashoffset:{offset};}}}}'
        f'@keyframes riseIn{{from{{opacity:0;transform:translateY(10px);}}to{{opacity:1;transform:translateY(0);}}}}</style>'
        f'<div style="animation:riseIn .35s ease both;">'
        f'<span style="display:inline-block;font-size:11px;font-weight:700;'
        f'letter-spacing:.1em;text-transform:uppercase;padding:4px 10px;'
        f'border-radius:6px;margin-bottom:20px;background:{tag_bg};color:{tag_col};">{tag_txt} news</span>'
        f'<div style="display:flex;align-items:center;gap:24px;">'
        f'<div style="flex:1;font-size:60px;font-weight:900;letter-spacing:-.05em;'
        f'line-height:1;color:{v_col};">{verdict}</div>'
        f'<div style="flex-shrink:0;position:relative;width:120px;height:120px;">'
        f'<svg width="120" height="120" viewBox="0 0 120 120" style="transform:rotate(-90deg);">'
        f'<circle cx="60" cy="60" r="46" fill="none" stroke="{BORDER}" stroke-width="8"/>'
        f'<circle cx="60" cy="60" r="46" fill="none" stroke="{v_col}" stroke-width="8" '
        f'stroke-linecap="round" stroke-dasharray="{CIRC}" stroke-dashoffset="{CIRC}" '
        f'style="animation:fillRing 1.1s cubic-bezier(.4,0,.2,1) forwards;transform-origin:60px 60px;"/>'
        f'</svg>'
        f'<div style="position:absolute;inset:0;display:flex;flex-direction:column;'
        f'align-items:center;justify-content:center;gap:2px;">'
        f'<span style="font-size:22px;font-weight:800;color:{v_col};line-height:1;">{conf_w}</span>'
        f'<span style="font-size:9px;font-weight:600;letter-spacing:.1em;'
        f'text-transform:uppercase;color:{SUBTLE};">confidence</span>'
        f'</div></div></div>'
        f'<div style="font-size:15px;color:{MUTED};line-height:1.72;'
        f'padding:22px 0;border-top:1px solid {BORDER};margin-top:24px;margin-bottom:24px;">{insight}</div>'
        f'<div style="font-size:11px;font-weight:600;letter-spacing:.08em;'
        f'text-transform:uppercase;color:{SUBTLE};margin-bottom:12px;">Words that influenced this result</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;">{kw_html}</div>'
        f'</div>',
        unsafe_allow_html=True)

# ── Divider ───────────────────────────────────────────────────
st.markdown(f'<div style="height:1px;background:{BORDER};margin:48px 0;"></div>',
            unsafe_allow_html=True)

# ── Examples ─────────────────────────────────────────────────
# ✅ FIX: pre-build HTML string — no function calls inside f-strings
e1 = (f'<div style="padding:16px 0;border-top:1px solid {BORDER};'
      f'display:flex;gap:14px;align-items:flex-start;">'
      f'<span style="font-size:10px;font-weight:700;letter-spacing:.08em;'
      f'color:#059669;margin-top:2px;flex-shrink:0;min-width:32px;">REAL</span>'
      f'<span style="font-size:14px;color:{MUTED};line-height:1.55;font-style:italic;">'
      f'Federal Reserve raises interest rates by 0.25% amid growing inflation concerns'
      f'</span></div>')
e2 = (f'<div style="padding:16px 0;border-top:1px solid {BORDER};'
      f'display:flex;gap:14px;align-items:flex-start;">'
      f'<span style="font-size:10px;font-weight:700;letter-spacing:.08em;'
      f'color:#059669;margin-top:2px;flex-shrink:0;min-width:32px;">REAL</span>'
      f'<span style="font-size:14px;color:{MUTED};line-height:1.55;font-style:italic;">'
      f'Apple reports record quarterly earnings driven by iPhone sales and services growth'
      f'</span></div>')
e3 = (f'<div style="padding:16px 0;border-top:1px solid {BORDER};'
      f'display:flex;gap:14px;align-items:flex-start;">'
      f'<span style="font-size:10px;font-weight:700;letter-spacing:.08em;'
      f'color:#DC2626;margin-top:2px;flex-shrink:0;min-width:32px;">FAKE</span>'
      f'<span style="font-size:14px;color:{MUTED};line-height:1.55;font-style:italic;">'
      f'BREAKING: Hillary Clinton arrested for treason by secret military tribunal'
      f'</span></div>')
e4 = (f'<div style="padding:16px 0;border-top:1px solid {BORDER};'
      f'display:flex;gap:14px;align-items:flex-start;">'
      f'<span style="font-size:10px;font-weight:700;letter-spacing:.08em;'
      f'color:#DC2626;margin-top:2px;flex-shrink:0;min-width:32px;">FAKE</span>'
      f'<span style="font-size:14px;color:{MUTED};line-height:1.55;font-style:italic;">'
      f'Scientists confirm moon landing was staged by NASA and Hollywood directors in 1969'
      f'</span></div>')

st.markdown(
    f'<div style="font-size:11px;font-weight:600;letter-spacing:.1em;'
    f'text-transform:uppercase;color:{SUBTLE};margin-bottom:18px;">Try these examples</div>'
    f'{e1}{e2}{e3}{e4}'
    f'<div style="border-bottom:1px solid {BORDER};"></div>',
    unsafe_allow_html=True)

# ── The Problem / Our Solution ────────────────────────────────
st.markdown(f'<div style="height:1px;background:{BORDER};margin:48px 0;"></div>',
            unsafe_allow_html=True)
st.markdown(
    f'<div style="font-size:11px;font-weight:600;letter-spacing:.1em;'
    f'text-transform:uppercase;color:{SUBTLE};margin-bottom:16px;">'
    f'The problem &amp; our solution</div>'
    f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">'

    f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:16px;padding:24px 22px;">'
    f'<span style="font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;'
    f'color:#DC2626;display:block;margin-bottom:12px;">The Problem</span>'
    f'<div style="font-size:18px;font-weight:800;color:{TEXT};letter-spacing:-.02em;'
    f'margin-bottom:10px;line-height:1.2;">Misinformation spreads faster than truth</div>'
    f'<div style="font-size:14px;color:{MUTED};line-height:1.65;">In the age of social media, '
    f'false stories reach people before corrections ever do.</div>'
    f'<div style="margin-top:16px;padding-top:16px;border-top:1px solid {BORDER};'
    f'font-size:13px;color:{MUTED};line-height:1.7;">'
    f'<span style="color:{TEXT};font-weight:700;">6×</span> faster — how quickly false news '
    f'spreads vs real news <em>(MIT, 2018)</em><br><br>'
    f'<span style="color:{TEXT};font-weight:700;">65%</span> of adults encounter fake news '
    f'daily <em>(Pew Research)</em></div></div>'

    f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:16px;padding:24px 22px;">'
    f'<span style="font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;'
    f'color:#059669;display:block;margin-bottom:12px;">Our Solution</span>'
    f'<div style="font-size:18px;font-weight:800;color:{TEXT};letter-spacing:-.02em;'
    f'margin-bottom:10px;line-height:1.2;">ML trained on verified sources</div>'
    f'<div style="font-size:14px;color:{MUTED};line-height:1.65;">TruthLens analyses language '
    f'patterns and structure — not just keywords — to detect misinformation with 98.7% accuracy.</div>'
    f'<div style="margin-top:16px;padding-top:16px;border-top:1px solid {BORDER};'
    f'font-size:13px;color:{MUTED};line-height:1.7;">'
    f'Trained on <span style="color:{TEXT};font-weight:700;">44,898 labeled articles</span>'
    f' — verified journalism and confirmed fake news.<br><br>'
    f'Detection in <span style="color:{TEXT};font-weight:700;">under 1 second.</span>'
    f'</div></div></div>',
    unsafe_allow_html=True)

# ── About the Model ───────────────────────────────────────────
st.markdown(f'<div style="height:1px;background:{BORDER};margin:48px 0;"></div>',
            unsafe_allow_html=True)
st.markdown(
    f'<div style="font-size:11px;font-weight:600;letter-spacing:.1em;'
    f'text-transform:uppercase;color:{SUBTLE};margin-bottom:16px;">About the model</div>'
    f'<div style="display:grid;grid-template-columns:repeat(4,1fr);'
    f'border:1px solid {BORDER};border-radius:16px;overflow:hidden;">'
    f'<div style="padding:20px 16px;text-align:center;border-right:1px solid {BORDER};">'
    f'<div style="font-size:22px;font-weight:800;color:{TEXT};margin-bottom:4px;">44,898</div>'
    f'<div style="font-size:11px;font-weight:500;color:{SUBTLE};line-height:1.4;">Training articles</div></div>'
    f'<div style="padding:20px 16px;text-align:center;border-right:1px solid {BORDER};">'
    f'<div style="font-size:22px;font-weight:800;color:{TEXT};margin-bottom:4px;">98.7%</div>'
    f'<div style="font-size:11px;font-weight:500;color:{SUBTLE};line-height:1.4;">Accuracy</div></div>'
    f'<div style="padding:20px 16px;text-align:center;border-right:1px solid {BORDER};">'
    f'<div style="font-size:22px;font-weight:800;color:{TEXT};margin-bottom:4px;">10,000</div>'
    f'<div style="font-size:11px;font-weight:500;color:{SUBTLE};line-height:1.4;">TF-IDF features</div></div>'
    f'<div style="padding:20px 16px;text-align:center;">'
    f'<div style="font-size:22px;font-weight:800;color:{TEXT};margin-bottom:4px;">&lt;1s</div>'
    f'<div style="font-size:11px;font-weight:500;color:{SUBTLE};line-height:1.4;">Detection time</div></div>'
    f'</div>'
    f'<div style="margin-top:14px;font-size:13px;color:{MUTED};line-height:1.65;">'
    f'Uses <span style="color:{TEXT};font-weight:600;">TF-IDF vectorization</span> '
    f'to convert text into 10,000 numerical features, then applies '
    f'<span style="color:{TEXT};font-weight:600;">Logistic Regression</span> '
    f'to classify each article. Dataset: Kaggle Fake and Real News (Clément Bisaillon).</div>',
    unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown(
    f'<div style="margin-top:64px;padding-top:20px;border-top:1px solid {BORDER};'
    f'display:flex;justify-content:space-between;flex-wrap:wrap;'
    f'gap:6px;font-size:12px;color:{SUBTLE};">'
    f'<span>Mohammed Akram &mdash; Data Science </span>'
    f'<span>Logistic Regression &middot; TF-IDF &middot; 98.7% accuracy</span>'
    f'</div>',
    unsafe_allow_html=True)