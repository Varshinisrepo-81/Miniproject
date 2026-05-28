import streamlit as st
import pickle
import numpy as np
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG  (must be FIRST Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌍 Climate Sentiment AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  GLOBAL DARK-GLASS CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0b0f1a;
    --surface:   #111827;
    --glass:     rgba(255,255,255,0.05);
    --border:    rgba(255,255,255,0.10);
    --accent:    #22d3ee;
    --green:     #4ade80;
    --yellow:    #facc15;
    --red:       #f87171;
    --text:      #e2e8f0;
    --muted:     #94a3b8;
    --radius:    16px;
}

/* ── Global reset ── */
html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Glass cards ── */
.glass-card {
    background: var(--glass);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
    transition: box-shadow .25s;
}
.glass-card:hover { box-shadow: 0 0 22px rgba(34,211,238,.15); }

/* ── Metric tiles ── */
.metric-tile {
    background: linear-gradient(135deg, rgba(34,211,238,.08), rgba(74,222,128,.06));
    border: 1px solid rgba(34,211,238,.25);
    border-radius: var(--radius);
    padding: 1.1rem 1.4rem;
    text-align: center;
}
.metric-number { font-size:2rem; font-weight:900; color: var(--accent); }
.metric-label  { font-size:.78rem; color: var(--muted); text-transform:uppercase; letter-spacing:.08em; margin-top:2px; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(120deg, #0f2027, #203a43, #2c5364);
    border-radius: 20px;
    padding: 2.5rem 2.8rem;
    margin-bottom: 1.6rem;
    box-shadow: 0 8px 32px rgba(0,0,0,.45);
}
.hero h1 { font-size:2.4rem; font-weight:900; margin:0; }
.hero p  { font-size:1.05rem; color: var(--muted); margin:.6rem 0 0; }

/* ── Badge pill ── */
.badge {
    display:inline-block;
    padding:3px 10px;
    border-radius:99px;
    font-size:.72rem;
    font-weight:600;
    letter-spacing:.05em;
}
.badge-pos { background:rgba(74,222,128,.15);  color:#4ade80; border:1px solid #4ade80; }
.badge-neg { background:rgba(248,113,113,.15); color:#f87171; border:1px solid #f87171; }
.badge-neu { background:rgba(250,204,21,.15);  color:#facc15; border:1px solid #facc15; }

/* ── Result box ── */
.result-box {
    border-radius: var(--radius);
    padding: 1.6rem 2rem;
    margin-top: 1rem;
    text-align: center;
    font-size: 1.6rem;
    font-weight: 700;
}
.result-pos { background:rgba(74,222,128,.12);  border:2px solid #4ade80; }
.result-neg { background:rgba(248,113,113,.12); border:2px solid #f87171; }
.result-neu { background:rgba(250,204,21,.12);  border:2px solid #facc15; }

/* ── Streamlit overrides ── */
div[data-testid="stTextArea"] textarea {
    background: #1e293b !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-size: .95rem !important;
}
div.stSelectbox > div > div {
    background: #1e293b !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
}
.stButton > button {
    background: linear-gradient(90deg, #22d3ee, #4ade80) !important;
    color: #0b0f1a !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: .55rem 1.6rem !important;
    font-size: 1rem !important;
    width: 100% !important;
    transition: opacity .2s !important;
}
.stButton > button:hover { opacity: .85 !important; }
.stTabs [data-baseweb="tab-list"] { background: var(--surface) !important; border-radius: 10px;}
.stTabs [data-baseweb="tab"] { color: var(--muted) !important; }
.stTabs [aria-selected="true"] { color: var(--accent) !important; border-bottom-color: var(--accent) !important; }
hr { border-color: var(--border) !important; }
.stMarkdown h2, .stMarkdown h3 { color: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  PATHS & LOADERS
# ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    nb_model  = pickle.load(open(os.path.join(BASE_DIR, "nb_model.pkl"),  "rb"))
    svm_model = pickle.load(open(os.path.join(BASE_DIR, "svm_model.pkl"), "rb"))
    vectorizer = pickle.load(open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb"))
    pca        = pickle.load(open(os.path.join(BASE_DIR, "pca.pkl"),        "rb"))
    return nb_model, svm_model, vectorizer, pca

@st.cache_data
def load_dataset():
    raw_path     = os.path.join(BASE_DIR, "india_climate_sentiment_dataset.csv")
    cleaned_path = os.path.join(BASE_DIR, "cleaned_climate_data.csv")
    raw     = pd.read_csv(raw_path)     if os.path.exists(raw_path)     else pd.DataFrame()
    cleaned = pd.read_csv(cleaned_path) if os.path.exists(cleaned_path) else pd.DataFrame()
    return raw, cleaned

nb_model, svm_model, vectorizer, pca = load_models()
df_raw, df_clean = load_dataset()

# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────
STOP_WORDS = {'the','is','in','and','to','of','a','for','on','with','at',
              'by','an','be','this','that','it','from','as','are','was',
              'were','or','but','not'}

def preprocess(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(words)

def safe_predict(model, vectorizer, pca, text: str):
    vec = vectorizer.transform([text]).toarray()
    exp = pca.n_features_in_
    cur = vec.shape[1]
    if cur > exp:
        vec = vec[:, :exp]
    elif cur < exp:
        vec = np.pad(vec, ((0,0),(0, exp - cur)), mode='constant')
    transformed = pca.transform(vec)
    label = model.predict(transformed)[0]
    try:
        proba = model.predict_proba(transformed)[0]
    except Exception:
        proba = None
    return label, proba

def label_info(label):
    if label == 1:
        return "😊 Positive", "pos", "#4ade80"
    elif label == -1:
        return "😡 Negative", "neg", "#f87171"
    else:
        return "😐 Neutral", "neu", "#facc15"

def dark_bar(fig):
    fig.patch.set_facecolor('#111827')
    for ax in fig.axes:
        ax.set_facecolor('#111827')
        ax.tick_params(colors='#94a3b8')
        ax.xaxis.label.set_color('#94a3b8')
        ax.yaxis.label.set_color('#94a3b8')
        ax.title.set_color('#22d3ee')
        for spine in ax.spines.values():
            spine.set_edgecolor('#334155')
    return fig

# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:.6rem 0 1rem;'>
      <span style='font-size:2.6rem;'>🌍</span>
      <h2 style='margin:4px 0 2px; color:#22d3ee;'>Climate AI</h2>
      <p style='color:#64748b; font-size:.8rem;'>Sentiment Analysis · India</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🔍 Live Predictor", "📊 Data Explorer", "🧠 Model Insights"],
        label_visibility="collapsed"
    )
    st.markdown("---")

    model_choice = st.selectbox("🤖 ML Model", ["Naive Bayes", "SVM"])
    model = nb_model if model_choice == "Naive Bayes" else svm_model

    st.markdown("---")
    # Quick stats
    if not df_clean.empty and 'Sentiment' in df_clean.columns:
        pos = (df_clean['Sentiment']==1).sum()
        neu = (df_clean['Sentiment']==0).sum()
        neg = (df_clean['Sentiment']==-1).sum()
        st.markdown(f"""
        <div class='glass-card' style='padding:.9rem 1rem;'>
          <p style='margin:0 0 .5rem; color:#94a3b8; font-size:.75rem; text-transform:uppercase;'>Dataset Stats</p>
          <p style='margin:2px 0;'><span class='badge badge-pos'>POS</span>&nbsp; {pos:,} tweets</p>
          <p style='margin:2px 0;'><span class='badge badge-neu'>NEU</span>&nbsp; {neu:,} tweets</p>
          <p style='margin:2px 0;'><span class='badge badge-neg'>NEG</span>&nbsp; {neg:,} tweets</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<p style='color:#334155; font-size:.7rem; text-align:center; margin-top:1rem;'>India Climate Sentiment Dataset</p>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
  <h1>🌍 Climate Change Sentiment Analysis</h1>
  <p>Real-time ML-powered sentiment detection on Indian climate tweets · Naive Bayes &amp; SVM models</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  PAGE: LIVE PREDICTOR
# ─────────────────────────────────────────────────────────────
if page == "🔍 Live Predictor":

    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left:
        st.markdown("### ✍️ Input Text")
        user_input = st.text_area(
            "", height=150,
            placeholder="Type or paste a climate-related statement…\ne.g. 'Extreme heatwaves in Rajasthan are getting worse every year.'",
            label_visibility="collapsed"
        )

        examples = [
            "Rainfall patterns in Delhi have been erratic this monsoon season.",
            "Climate change is a hoax that stops our development.",
            "Green energy initiatives in Kerala are inspiring and promising.",
        ]
        st.markdown("<p style='color:#64748b; font-size:.8rem; margin:.3rem 0 .2rem;'>💡 Try an example:</p>", unsafe_allow_html=True)
        ecol1, ecol2, ecol3 = st.columns(3)
        chosen_example = None
        if ecol1.button("🌧 Rain tweet"):   chosen_example = examples[0]
        if ecol2.button("❌ Denial tweet"): chosen_example = examples[1]
        if ecol3.button("🌿 Green tweet"):  chosen_example = examples[2]
        if chosen_example:
            user_input = chosen_example
            st.info(f"**Example loaded:** {chosen_example}")

        predict_clicked = st.button("🔮 Predict Sentiment", use_container_width=True)

    with col_right:
        st.markdown("### 📈 Results")
        if predict_clicked:
            text = user_input.strip() if user_input else ""
            if not text:
                st.warning("⚠️ Please enter some text before predicting.")
            else:
                with st.spinner("Analysing…"):
                    cleaned = preprocess(text)
                    label, proba = safe_predict(model, vectorizer, pca, cleaned)
                    emoji_label, css_class, color = label_info(label)

                st.markdown(f"""
                <div class='result-box result-{css_class}'>
                  {emoji_label}
                </div>
                """, unsafe_allow_html=True)

                # Confidence bars (if model supports predict_proba)
                if proba is not None:
                    classes = model.classes_
                    class_map = {-1:"Negative", 0:"Neutral", 1:"Positive"}
                    colors_map = {-1:"#f87171", 0:"#facc15", 1:"#4ade80"}

                    st.markdown("<p style='margin:.8rem 0 .3rem; color:#94a3b8; font-size:.8rem;'>CONFIDENCE</p>", unsafe_allow_html=True)
                    for i, cls in enumerate(classes):
                        pct = proba[i] * 100
                        bar_color = colors_map.get(cls, "#22d3ee")
                        st.markdown(f"""
                        <div style='margin-bottom:.4rem;'>
                          <div style='display:flex; justify-content:space-between; font-size:.8rem; color:#94a3b8;'>
                            <span>{class_map.get(cls, str(cls))}</span>
                            <span>{pct:.1f}%</span>
                          </div>
                          <div style='background:#1e293b; border-radius:6px; height:8px; overflow:hidden;'>
                            <div style='width:{pct}%; height:100%; background:{bar_color}; border-radius:6px;'></div>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                # Cleaned text preview
                with st.expander("🔬 Preprocessed Text"):
                    st.code(preprocess(text) if text else "", language="text")

        else:
            st.markdown("""
            <div class='glass-card' style='text-align:center; padding:2.5rem;'>
              <p style='font-size:2.5rem; margin:0;'>🤖</p>
              <p style='color:#64748b; margin:.5rem 0 0;'>Prediction will appear here</p>
            </div>
            """, unsafe_allow_html=True)

    # Batch analysis
    st.markdown("---")
    st.markdown("### 📋 Batch Analysis")
    batch_text = st.text_area(
        "Enter multiple sentences (one per line):",
        height=100,
        placeholder="Line 1: Climate floods hit Tamil Nadu...\nLine 2: Global warming is exaggerated...",
        label_visibility="visible"
    )
    if st.button("📊 Analyse All Lines"):
        lines = [l.strip() for l in batch_text.splitlines() if l.strip()]
        if not lines:
            st.warning("Please enter at least one line.")
        else:
            results = []
            for line in lines:
                cl = preprocess(line)
                lbl, _ = safe_predict(model, vectorizer, pca, cl)
                emoji, _, col = label_info(lbl)
                results.append({"Tweet": line[:80]+"…" if len(line)>80 else line,
                                 "Sentiment": emoji, "Label": lbl})
            res_df = pd.DataFrame(results)
            st.dataframe(res_df[["Tweet","Sentiment"]], use_container_width=True)

            # Mini donut
            counts = res_df['Label'].value_counts()
            fig, ax = plt.subplots(figsize=(3,3))
            lbls_map = {1:"Positive", 0:"Neutral", -1:"Negative"}
            clr_map  = {1:"#4ade80", 0:"#facc15", -1:"#f87171"}
            vals  = [counts.get(k,0) for k in [1,0,-1]]
            clrs  = [clr_map[k]      for k in [1,0,-1]]
            ax.pie(vals, labels=[lbls_map[k] for k in [1,0,-1]],
                   colors=clrs, autopct='%1.0f%%',
                   textprops={'color':'#e2e8f0','fontsize':9},
                   wedgeprops={'linewidth':0}, startangle=90)
            ax.set_facecolor('#111827')
            fig.patch.set_facecolor('#111827')
            st.pyplot(fig)
            plt.close(fig)

# ─────────────────────────────────────────────────────────────
#  PAGE: DATA EXPLORER
# ─────────────────────────────────────────────────────────────
elif page == "📊 Data Explorer":

    st.markdown("### 📊 Dataset Overview")

    if df_clean.empty:
        st.error("cleaned_climate_data.csv not found. Run the preprocessing notebook first.")
        st.stop()

    # Top metrics
    total = len(df_clean)
    pos   = (df_clean['Sentiment']==1).sum()  if 'Sentiment' in df_clean.columns else 0
    neu   = (df_clean['Sentiment']==0).sum()  if 'Sentiment' in df_clean.columns else 0
    neg   = (df_clean['Sentiment']==-1).sum() if 'Sentiment' in df_clean.columns else 0

    m1, m2, m3, m4 = st.columns(4)
    for col_obj, val, lbl, color in [
        (m1, f"{total:,}", "Total Tweets",   "#22d3ee"),
        (m2, f"{pos:,}",   "Positive",       "#4ade80"),
        (m3, f"{neu:,}",   "Neutral",        "#facc15"),
        (m4, f"{neg:,}",   "Negative",       "#f87171"),
    ]:
        col_obj.markdown(f"""
        <div class='metric-tile'>
          <div class='metric-number' style='color:{color};'>{val}</div>
          <div class='metric-label'>{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(["Distribution", "Climate Metrics", "Word Cloud", "Raw Table"])

    # ── Tab 1: Sentiment Distribution ──
    with tab1:
        c1, c2 = st.columns(2)

        with c1:
            fig, ax = plt.subplots(figsize=(5,3.5))
            sentiment_counts = df_clean['Sentiment'].value_counts().sort_index()
            labels = {-1:"Negative", 0:"Neutral", 1:"Positive"}
            colors = ["#f87171","#facc15","#4ade80"]
            bars = ax.bar(
                [labels[i] for i in sentiment_counts.index],
                sentiment_counts.values,
                color=[{-1:"#f87171",0:"#facc15",1:"#4ade80"}[i] for i in sentiment_counts.index],
                edgecolor='none', width=0.55
            )
            ax.set_title("Sentiment Distribution", fontsize=12)
            ax.set_ylabel("Count")
            for bar in bars:
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                        str(int(bar.get_height())), ha='center', color='#e2e8f0', fontsize=9)
            st.pyplot(dark_bar(fig))
            plt.close(fig)

        with c2:
            fig2, ax2 = plt.subplots(figsize=(4,3.5))
            sizes  = [pos, neu, neg]
            clrs_p = ["#4ade80","#facc15","#f87171"]
            lbsp   = ["Positive","Neutral","Negative"]
            wedges, texts, autotexts = ax2.pie(
                sizes, labels=lbsp, colors=clrs_p,
                autopct='%1.1f%%', startangle=90,
                wedgeprops=dict(linewidth=0, edgecolor='#0b0f1a'),
                textprops={'color':'#e2e8f0', 'fontsize':9}
            )
            ax2.set_title("Sentiment Share", fontsize=12)
            st.pyplot(dark_bar(fig2))
            plt.close(fig2)

    # ── Tab 2: Climate Metrics ──
    with tab2:
        if 'Temp_Deviation' in df_clean.columns and 'Rainfall_Deviation' in df_clean.columns:
            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots(figsize=(5,3.5))
                for lbl_num, lbl_str, clr in [(-1,"Negative","#f87171"),(0,"Neutral","#facc15"),(1,"Positive","#4ade80")]:
                    subset = df_clean[df_clean['Sentiment']==lbl_num]['Temp_Deviation']
                    ax.hist(subset, bins=20, alpha=0.65, color=clr, label=lbl_str, edgecolor='none')
                ax.set_title("Temperature Deviation by Sentiment")
                ax.set_xlabel("Temp Deviation (°C)")
                ax.legend(fontsize=8, facecolor='#1e293b', labelcolor='#e2e8f0', edgecolor='none')
                st.pyplot(dark_bar(fig)); plt.close(fig)

            with c2:
                fig, ax = plt.subplots(figsize=(5,3.5))
                for lbl_num, lbl_str, clr in [(-1,"Negative","#f87171"),(0,"Neutral","#facc15"),(1,"Positive","#4ade80")]:
                    subset = df_clean[df_clean['Sentiment']==lbl_num]['Rainfall_Deviation']
                    ax.hist(subset, bins=20, alpha=0.65, color=clr, label=lbl_str, edgecolor='none')
                ax.set_title("Rainfall Deviation by Sentiment")
                ax.set_xlabel("Rainfall Deviation (mm)")
                ax.legend(fontsize=8, facecolor='#1e293b', labelcolor='#e2e8f0', edgecolor='none')
                st.pyplot(dark_bar(fig)); plt.close(fig)

            # Scatter
            fig, ax = plt.subplots(figsize=(7,4))
            scatter_clrs = df_clean['Sentiment'].map({-1:"#f87171",0:"#facc15",1:"#4ade80"})
            ax.scatter(df_clean['Temp_Deviation'], df_clean['Rainfall_Deviation'],
                       c=scatter_clrs, alpha=0.55, s=18, edgecolors='none')
            ax.set_title("Temp vs Rainfall Deviation (coloured by sentiment)")
            ax.set_xlabel("Temp Deviation (°C)")
            ax.set_ylabel("Rainfall Deviation (mm)")
            patches = [mpatches.Patch(color=c,label=l) for c,l in
                       [("#4ade80","Positive"),("#facc15","Neutral"),("#f87171","Negative")]]
            ax.legend(handles=patches, fontsize=8, facecolor='#1e293b',
                      labelcolor='#e2e8f0', edgecolor='none')
            st.pyplot(dark_bar(fig)); plt.close(fig)

        if 'Month' in df_clean.columns:
            monthly = df_clean.groupby(['Month','Sentiment']).size().unstack(fill_value=0).reset_index()
            month_names = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
                           7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
            monthly['MonthName'] = monthly['Month'].map(month_names)
            fig, ax = plt.subplots(figsize=(8,3.5))
            for col_name, clr in [(1,"#4ade80"),(0,"#facc15"),(-1,"#f87171")]:
                if col_name in monthly.columns:
                    ax.plot(monthly['MonthName'], monthly[col_name],
                            marker='o', color=clr, linewidth=2, markersize=5,
                            label={1:"Positive",0:"Neutral",-1:"Negative"}[col_name])
            ax.set_title("Monthly Sentiment Trend")
            ax.legend(fontsize=8, facecolor='#1e293b', labelcolor='#e2e8f0', edgecolor='none')
            ax.set_xlabel("Month")
            st.pyplot(dark_bar(fig)); plt.close(fig)

    # ── Tab 3: Word Cloud ──
    with tab3:
        if 'cleaned_text' in df_clean.columns and 'Sentiment' in df_clean.columns:
            wc_choice = st.selectbox("Show word cloud for:", ["All","Positive","Neutral","Negative"])
            mapping = {"All": None, "Positive":1, "Neutral":0, "Negative":-1}
            chosen = mapping[wc_choice]
            if chosen is None:
                text_corpus = " ".join(df_clean['cleaned_text'].dropna().astype(str))
            else:
                text_corpus = " ".join(df_clean[df_clean['Sentiment']==chosen]['cleaned_text'].dropna().astype(str))

            if text_corpus.strip():
                clr_func = {
                    "All":      lambda *a,**k: "#22d3ee",
                    "Positive": lambda *a,**k: "#4ade80",
                    "Neutral":  lambda *a,**k: "#facc15",
                    "Negative": lambda *a,**k: "#f87171",
                }[wc_choice]
                wc = WordCloud(
                    width=800, height=380, background_color='#111827',
                    color_func=clr_func, max_words=120,
                    prefer_horizontal=0.9
                ).generate(text_corpus)
                fig, ax = plt.subplots(figsize=(10,4))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis('off')
                fig.patch.set_facecolor('#111827')
                st.pyplot(fig); plt.close(fig)
            else:
                st.info("No text data for the selected category.")

    # ── Tab 4: Raw Table ──
    with tab4:
        st.dataframe(
            df_clean.head(200),
            height=420,
            use_container_width=True
        )
        st.caption(f"Showing first 200 of {total:,} records")

# ─────────────────────────────────────────────────────────────
#  PAGE: MODEL INSIGHTS
# ─────────────────────────────────────────────────────────────
elif page == "🧠 Model Insights":

    st.markdown("### 🧠 Model Insights & Comparison")
    st.markdown("""
    <div class='glass-card'>
      <p style='color:#94a3b8; font-size:.9rem; margin:0;'>
        Both models are trained on <strong>TF-IDF</strong> vectorised text reduced via <strong>PCA</strong>.
        Naive Bayes uses <em>Multinomial</em> likelihood; SVM uses an <em>RBF kernel</em>.
      </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    for col_obj, mdl_name, mdl_obj, col_accent in [
        (c1, "Naive Bayes",  nb_model,  "#22d3ee"),
        (c2, "SVM",          svm_model, "#a78bfa"),
    ]:
        with col_obj:
            st.markdown(f"<h4 style='color:{col_accent};'>🤖 {mdl_name}</h4>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class='glass-card'>
              <p><b>Type:</b> {type(mdl_obj).__name__}</p>
              <p><b>Classes:</b> {list(mdl_obj.classes_)}</p>
              <p><b>Supports proba:</b> {hasattr(mdl_obj,'predict_proba')}</p>
            </div>
            """, unsafe_allow_html=True)

    # Live comparison: both models on the same text
    st.markdown("---")
    st.markdown("### ⚡ Live Model Comparison")
    compare_text = st.text_input("Enter text to see both model predictions simultaneously:",
                                  placeholder="e.g. Monsoon rains in Assam were unusually severe this year.")
    if compare_text.strip():
        cleaned_cmp = preprocess(compare_text)
        col_nb, col_svm = st.columns(2)
        for col_obj, mdl_name, mdl_obj, col_accent in [
            (col_nb,  "Naive Bayes", nb_model,  "#22d3ee"),
            (col_svm, "SVM",         svm_model, "#a78bfa"),
        ]:
            lbl, proba = safe_predict(mdl_obj, vectorizer, pca, cleaned_cmp)
            emoji, css_class, clr = label_info(lbl)
            with col_obj:
                st.markdown(f"<h5 style='color:{col_accent};'>{mdl_name}</h5>", unsafe_allow_html=True)
                st.markdown(f"""
                <div class='result-box result-{css_class}' style='font-size:1.2rem; padding:1rem;'>
                  {emoji}
                </div>
                """, unsafe_allow_html=True)
                if proba is not None:
                    class_map = {-1:"Negative", 0:"Neutral", 1:"Positive"}
                    clr_map   = {-1:"#f87171",   0:"#facc15",  1:"#4ade80"}
                    for i, cls in enumerate(mdl_obj.classes_):
                        pct = proba[i]*100
                        bclr = clr_map.get(cls,"#22d3ee")
                        st.markdown(f"""
                        <div style='margin-bottom:.35rem;'>
                          <div style='display:flex;justify-content:space-between;font-size:.78rem;color:#94a3b8;'>
                            <span>{class_map.get(cls,str(cls))}</span><span>{pct:.1f}%</span>
                          </div>
                          <div style='background:#1e293b;border-radius:5px;height:7px;overflow:hidden;'>
                            <div style='width:{pct}%;height:100%;background:{bclr};border-radius:5px;'></div>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

    # PCA info
    st.markdown("---")
    st.markdown("### 📐 PCA Dimensionality Reduction")
    st.markdown(f"""
    <div class='glass-card'>
      <p><b>Original features (TF-IDF vocab):</b> {pca.n_features_in_}</p>
      <p><b>Reduced dimensions:</b> {pca.n_components_}</p>
      <p><b>Explained variance (top 10 components):</b></p>
    </div>
    """, unsafe_allow_html=True)
    evr = pca.explained_variance_ratio_[:10]
    fig, ax = plt.subplots(figsize=(8,3))
    ax.bar(range(1, len(evr)+1), evr*100, color='#22d3ee', edgecolor='none', width=0.6)
    ax.plot(range(1, len(evr)+1), np.cumsum(evr)*100, color='#f87171', marker='o',
            markersize=5, linewidth=1.5, label='Cumulative')
    ax.set_title("Explained Variance per Component (top 10)")
    ax.set_xlabel("Component")
    ax.set_ylabel("Variance %")
    ax.legend(fontsize=8, facecolor='#1e293b', labelcolor='#e2e8f0', edgecolor='none')
    st.pyplot(dark_bar(fig)); plt.close(fig)

# ─────────────────────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#334155; font-size:.78rem; padding:.5rem 0;'>
  🌍 Climate Change Sentiment Analysis · India Dataset &nbsp;|&nbsp;
  Naive Bayes &amp; SVM · TF-IDF + PCA &nbsp;|&nbsp;
  Built with Streamlit
</div>
""", unsafe_allow_html=True)