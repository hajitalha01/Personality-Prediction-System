# ================================================================
#   Personality Prediction System — Streamlit Web App
#   Run in Colab:
#     !pip install streamlit pdfplumber python-docx spacy pyngrok -q
#     !python -m spacy download en_core_web_sm -q
#     !streamlit run app.py &
#     from pyngrok import ngrok
#     print(ngrok.connect(8501))
# ================================================================

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pdfplumber
import spacy
import re
import os
from docx import Document

# ----------------------------------------------------------------
# Page Config
# ----------------------------------------------------------------
st.set_page_config(
    page_title="Personality Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        padding: 1rem 0 0.3rem 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .metric-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        margin: 0.3rem 0;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1a1a2e;
        border-bottom: 2px solid #667eea;
        padding-bottom: 0.3rem;
        margin: 1.5rem 0 1rem 0;
    }
    .upload-area {
        border: 2px dashed #667eea;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        background: #f0f4ff;
    }
    div[data-testid="stMetric"] {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 0.8rem;
        border: 1px solid #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------
# Load Saved Model Files
# ----------------------------------------------------------------
@st.cache_resource
def load_models():
    with open('model.pkl',         'rb') as f: model  = pickle.load(f)
    with open('scaler.pkl',        'rb') as f: scaler = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f: le     = pickle.load(f)
    nlp = spacy.load('en_core_web_sm')
    return model, scaler, le, nlp

model, scaler, le_target, nlp = load_models()

# ----------------------------------------------------------------
# Big Five Trait Keywords Dictionary
# ----------------------------------------------------------------
TRAIT_KEYWORDS = {
    'openness': [
        'creative', 'innovative', 'imaginative', 'curious', 'artistic',
        'research', 'design', 'developed', 'explore', 'learning',
        'experimental', 'brainstorm', 'vision', 'ideas', 'intellectual',
        'analytical', 'problem solving', 'machine learning', 'ai',
        'data science', 'deep learning', 'novel', 'diverse', 'abstract',
        'python', 'programming', 'technology', 'engineering', 'science'
    ],
    'conscientiousness': [
        'organized', 'responsible', 'punctual', 'detail-oriented',
        'systematic', 'disciplined', 'reliable', 'diligent', 'planned',
        'deadline', 'goal', 'achieved', 'completed', 'certified',
        'award', 'excellence', 'quality', 'professional', 'dedicated',
        'project management', 'time management', 'delivered', 'managed'
    ],
    'extraversion': [
        'leadership', 'team leader', 'public speaking', 'presentation',
        'networking', 'collaborated', 'social', 'energetic', 'enthusiastic',
        'confident', 'sales', 'marketing', 'client', 'communication',
        'event', 'workshop', 'mentored', 'coached', 'team building',
        'coordinated', 'community', 'volunteered'
    ],
    'agreeableness': [
        'teamwork', 'cooperative', 'helpful', 'supportive', 'empathetic',
        'compassionate', 'patient', 'collaborative', 'friendly', 'volunteer',
        'community service', 'assisted', 'resolved conflict', 'diplomatic',
        'considerate', 'generous', 'mentor', 'counseled', 'kind', 'caring'
    ],
    'neuroticism': [
        'stress', 'anxiety', 'pressure', 'challenges', 'difficult',
        'conflict', 'concern', 'sensitive', 'emotional',
        'calm', 'composed', 'resilient', 'stable', 'balanced',
        'adaptable', 'cool-headed', 'crisis management', 'consistent'
    ]
}

NEUROTICISM_NEGATIVE = [
    'calm', 'composed', 'resilient', 'stable', 'balanced',
    'adaptable', 'cool-headed', 'crisis management', 'consistent'
]

PERSONALITY_INFO = {
    'extraverted': {
        'emoji': '🌟',
        'color': '#FF6B6B',
        'desc':  'Energetic, social, and thrives in group settings. Natural leader who draws energy from interactions.',
        'strengths': ['Strong communicator', 'Natural networker', 'Motivates others', 'Comfortable in public']
    },
    'serious': {
        'emoji': '🎯',
        'color': '#4ECDC4',
        'desc':  'Thoughtful, analytical, and focused. Approaches challenges with careful deliberation and depth.',
        'strengths': ['Deep thinker', 'Reliable analyst', 'Focused worker', 'Precise and careful']
    },
    'dependable': {
        'emoji': '🏆',
        'color': '#45B7D1',
        'desc':  'Reliable, organized, and consistent. Others trust them to deliver quality results on time.',
        'strengths': ['Highly trustworthy', 'Detail-oriented', 'Meets deadlines', 'Consistent performer']
    },
    'lively': {
        'emoji': '⚡',
        'color': '#FFA07A',
        'desc':  'Enthusiastic, expressive, and brings positive energy. Inspires others with optimism and creativity.',
        'strengths': ['Creative thinker', 'Team energizer', 'Adaptable', 'Optimistic outlook']
    },
    'responsible': {
        'emoji': '🛡️',
        'color': '#98D8C8',
        'desc':  'Conscientious, dutiful, and trustworthy. Takes ownership and follows through on every commitment.',
        'strengths': ['High integrity', 'Follows through', 'Self-disciplined', 'Accountable']
    }
}

# ----------------------------------------------------------------
# Resume Processing Functions
# ----------------------------------------------------------------
def extract_text(file, filename):
    """Extract raw text from PDF or DOCX resume file."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == '.pdf':
        with pdfplumber.open(file) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages).strip()
    elif ext in ['.docx', '.doc']:
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return ""


def score_trait(text, keywords, trait_name, base=3, scale=7):
    """Score a personality trait based on keyword frequency in resume text."""
    text_lower = text.lower()
    found      = sum(1 for kw in keywords if kw in text_lower)
    ratio      = found / len(keywords)
    # Reduce neuroticism score when positive stability keywords are present
    if trait_name == 'neuroticism':
        neg   = sum(1 for kw in NEUROTICISM_NEGATIVE if kw in text_lower)
        ratio = max(0, ratio - (neg / len(NEUROTICISM_NEGATIVE)) * 0.5)
    return max(1, min(10, round(base + ratio * scale))), found


def extract_personal_info(text):
    """Auto-detect candidate name, age, and gender from resume text."""
    doc_nlp = nlp(text)

    # Extract name using Named Entity Recognition
    name = "Candidate"
    for ent in doc_nlp.ents:
        if ent.label_ == 'PERSON':
            name = ent.text
            break

    # Extract age using regex patterns
    age = 22
    for pattern in [r'age[:\s]+(\d{2})', r'(\d{2})\s*years?\s*old']:
        m = re.search(pattern, text.lower())
        if m:
            val = int(m.group(1))
            if 15 <= val <= 70:
                age = val
                break

    # Detect gender from pronouns and titles
    text_lower   = text.lower()
    female_count = sum(1 for w in ['she','her','ms.','mrs.','female','woman'] if w in text_lower)
    male_count   = sum(1 for w in ['he','his','mr.','male','man'] if w in text_lower)
    gender       = 'Female' if female_count > male_count else 'Male'

    return name, age, gender


def analyze_resume(file, filename):
    """
    Full pipeline: extract text → detect info → score traits → predict personality.
    Returns a dict with all results or None if extraction fails.
    """
    text = extract_text(file, filename)
    if not text or len(text) < 50:
        return None

    name, age, gender = extract_personal_info(text)

    # Score each Big Five trait
    trait_scores = {}
    trait_found  = {}
    for trait, keywords in TRAIT_KEYWORDS.items():
        score, found        = score_trait(text, keywords, trait)
        trait_scores[trait] = score
        trait_found[trait]  = found

    # Prepare input for ML model
    gender_enc = 1 if gender.lower() == 'male' else 0
    inp = np.array([[gender_enc, age,
                     trait_scores['openness'],
                     trait_scores['neuroticism'],
                     trait_scores['conscientiousness'],
                     trait_scores['agreeableness'],
                     trait_scores['extraversion']]])

    inp_s      = scaler.transform(inp)
    pred_enc   = model.predict(inp_s)[0]
    pred_label = le_target.inverse_transform([pred_enc])[0]
    pred_proba = model.predict_proba(inp_s)[0]
    confidence = pred_proba.max() * 100
    proba_dict = dict(zip(le_target.classes_, (pred_proba * 100).round(2)))

    return {
        'name':          name,
        'age':           age,
        'gender':        gender,
        'text':          text,
        'text_length':   len(text),
        'trait_scores':  trait_scores,
        'trait_found':   trait_found,
        'prediction':    pred_label,
        'confidence':    confidence,
        'probabilities': proba_dict
    }

# ----------------------------------------------------------------
# Chart Functions
# ----------------------------------------------------------------
def plot_radar(trait_scores):
    """OCEAN radar / spider chart."""
    traits  = list(trait_scores.keys())
    scores  = list(trait_scores.values())
    N       = len(traits)
    angles  = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    vals    = scores + scores[:1]

    fig, ax = plt.subplots(figsize=(4.5, 4.5), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([t.title() for t in traits], size=9, fontweight='bold')
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_yticklabels(['2','4','6','8','10'], size=7, color='grey')
    ax.plot(angles, vals, 'o-', linewidth=2.5, color='#667eea')
    ax.fill(angles, vals, alpha=0.25, color='#667eea')
    ax.set_title('OCEAN Radar Profile', fontsize=11,
                 fontweight='bold', pad=18, color='#1a1a2e')
    fig.patch.set_facecolor('white')
    return fig


def plot_scores_bar(trait_scores):
    """Horizontal bar chart for trait scores."""
    traits = [t.title() for t in trait_scores.keys()]
    scores = list(trait_scores.values())
    colors = ['#FF6B6B','#4ECDC4','#45B7D1','#FFA07A','#98D8C8']

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars    = ax.barh(traits, scores, color=colors, edgecolor='white',
                      height=0.55)
    for bar, val in zip(bars, scores):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                f'{val}/10', va='center', fontsize=10, fontweight='bold',
                color='#333')
    ax.set_xlim(0, 13)
    ax.set_xlabel('Score (1–10)', fontsize=9)
    ax.set_title('Trait Scores', fontsize=11, fontweight='bold', color='#1a1a2e')
    ax.axvline(x=5, color='#aaa', linestyle='--', alpha=0.6, linewidth=1)
    ax.grid(axis='x', alpha=0.3)
    ax.spines[['top','right']].set_visible(False)
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    return fig


def plot_probabilities(proba_dict, prediction):
    """Horizontal bar chart for prediction confidence per class."""
    sorted_p = sorted(proba_dict.items(), key=lambda x: x[1], reverse=True)
    labels   = [p[0].title() for p in sorted_p]
    values   = [p[1] for p in sorted_p]
    colors   = ['#667eea' if p[0] == prediction else '#dde3ff' for p in sorted_p]

    fig, ax  = plt.subplots(figsize=(5.5, 3.8))
    hbars    = ax.barh(labels, values, color=colors, edgecolor='white', height=0.55)
    for bar, val in zip(hbars, values):
        ax.text(bar.get_width() + 0.5,
                bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=10, fontweight='bold',
                color='#333')
    ax.set_xlim(0, 120)
    ax.set_xlabel('Probability (%)', fontsize=9)
    ax.set_title('Prediction Probabilities', fontsize=11,
                 fontweight='bold', color='#1a1a2e')
    ax.grid(axis='x', alpha=0.3)
    ax.spines[['top','right']].set_visible(False)
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    return fig


def plot_keywords(trait_found):
    """Grouped bar chart showing keywords found vs total per trait."""
    traits  = list(trait_found.keys())
    found   = list(trait_found.values())
    totals  = [len(TRAIT_KEYWORDS[t]) for t in traits]
    x       = np.arange(len(traits))

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.bar(x - 0.2, totals, 0.38, label='Total Keywords',
           color='#e0e0e0', edgecolor='white')
    ax.bar(x + 0.2, found,  0.38, label='Found in Resume',
           color='#4CAF50', edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([t.title() for t in traits], rotation=20, fontsize=9)
    ax.set_title('Keywords Found in Resume', fontsize=11,
                 fontweight='bold', color='#1a1a2e')
    ax.set_ylabel('Count', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top','right']].set_visible(False)
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    return fig

# ----------------------------------------------------------------
# Streamlit UI — Sidebar
# ----------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 About")
    st.markdown("""
    This system analyzes a resume and predicts the candidate's **Big Five (OCEAN)** personality traits using Machine Learning.

    **Pipeline:**
    1. Upload PDF or DOCX resume
    2. NLP extracts text automatically
    3. OCEAN traits are scored via keywords
    4. ML model predicts personality type

    ---
    **Big Five Traits:**
    | Code | Trait |
    |------|-------|
    | O | Openness |
    | C | Conscientiousness |
    | E | Extraversion |
    | A | Agreeableness |
    | N | Neuroticism |
    ---
    """)
    st.caption("Model: Best of LR · RF · GB")

# ----------------------------------------------------------------
# Streamlit UI — Main Page
# ----------------------------------------------------------------
st.markdown('<p class="main-header">🧠 Personality Prediction System</p>',
            unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload a resume to automatically predict Big Five personality traits using Machine Learning</p>',
            unsafe_allow_html=True)

st.divider()

# Upload widget
uploaded_file = st.file_uploader(
    "📤  Upload Resume (PDF or DOCX)",
    type=['pdf', 'docx', 'doc'],
    help="Upload a text-based PDF or Word document"
)

# ----------------------------------------------------------------
# Results Section
# ----------------------------------------------------------------
if uploaded_file is not None:

    with st.spinner("🔍 Analyzing resume..."):
        result = analyze_resume(uploaded_file, uploaded_file.name)

    if result is None:
        st.error("❌ Could not extract text from this file. Please upload a text-based PDF or DOCX.")

    else:
        info = PERSONALITY_INFO.get(result['prediction'], {
            'emoji': '🧠', 'color': '#667eea',
            'desc': '', 'strengths': []
        })

        # ── Result Banner ──────────────────────────────────────
        st.markdown(f"""
        <div class="result-card">
            <div style="font-size:3rem">{info['emoji']}</div>
            <div style="font-size:1.8rem; font-weight:700; margin:0.3rem 0">
                {result['prediction'].upper()}
            </div>
            <div style="font-size:1rem; opacity:0.9">{info['desc']}</div>
            <div style="font-size:1.1rem; margin-top:0.8rem">
                Confidence: <b>{result['confidence']:.1f}%</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Candidate Info ──────────────────────────────────────
        st.markdown('<p class="section-title">👤 Candidate Information</p>',
                    unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Name",        result['name'])
        c2.metric("Age",         result['age'])
        c3.metric("Gender",      result['gender'])
        c4.metric("Resume Size", f"{result['text_length']} chars")

        # ── Key Strengths ───────────────────────────────────────
        if info['strengths']:
            st.markdown('<p class="section-title">💪 Key Strengths</p>',
                        unsafe_allow_html=True)
            cols = st.columns(4)
            for i, strength in enumerate(info['strengths']):
                cols[i % 4].success(f"✓ {strength}")

        # ── OCEAN Scores ─────────────────────────────────────────
        st.markdown('<p class="section-title">📊 Big Five (OCEAN) Trait Scores</p>',
                    unsafe_allow_html=True)
        score_cols = st.columns(5)
        trait_colors = ['#FF6B6B','#4ECDC4','#45B7D1','#FFA07A','#98D8C8']
        for i, (trait, score) in enumerate(result['trait_scores'].items()):
            score_cols[i].metric(
                label=trait.title(),
                value=f"{score}/10",
                delta="Above avg" if score >= 6 else ("Below avg" if score <= 4 else "Average")
            )

        # ── Charts Row 1 ─────────────────────────────────────────
        st.markdown('<p class="section-title">📈 Visual Analysis</p>',
                    unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**OCEAN Radar Profile**")
            fig = plot_radar(result['trait_scores'])
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col2:
            st.markdown("**Trait Scores**")
            fig = plot_scores_bar(result['trait_scores'])
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # ── Charts Row 2 ─────────────────────────────────────────
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("**Prediction Probabilities**")
            fig = plot_probabilities(result['probabilities'], result['prediction'])
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col4:
            st.markdown("**Keywords Found in Resume**")
            fig = plot_keywords(result['trait_found'])
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # ── Probability Table ────────────────────────────────────
        st.markdown('<p class="section-title">📋 Detailed Probability Breakdown</p>',
                    unsafe_allow_html=True)
        prob_df = pd.DataFrame(
            list(result['probabilities'].items()),
            columns=['Personality Type', 'Probability (%)']
        ).sort_values('Probability (%)', ascending=False).reset_index(drop=True)
        prob_df['Personality Type'] = prob_df['Personality Type'].str.title()
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

        # ── Download Button ──────────────────────────────────────
        st.markdown('<p class="section-title">💾 Download Result</p>',
                    unsafe_allow_html=True)
        result_df = pd.DataFrame([{
            'Name':              result['name'],
            'Age':               result['age'],
            'Gender':            result['gender'],
            'Predicted':         result['prediction'],
            'Confidence (%)':    round(result['confidence'], 2),
            'Openness':          result['trait_scores']['openness'],
            'Conscientiousness': result['trait_scores']['conscientiousness'],
            'Extraversion':      result['trait_scores']['extraversion'],
            'Agreeableness':     result['trait_scores']['agreeableness'],
            'Neuroticism':       result['trait_scores']['neuroticism'],
        }])
        st.download_button(
            label="⬇️  Download Result as CSV",
            data=result_df.to_csv(index=False),
            file_name=f"prediction_{result['name'].replace(' ','_')}.csv",
            mime='text/csv',
            use_container_width=True
        )

        # ── Resume Text Preview ──────────────────────────────────
        with st.expander("📄 View Extracted Resume Text"):
            st.text(result['text'][:2000] + ("..." if len(result['text']) > 2000 else ""))

# ── Landing Page (no file uploaded) ─────────────────────────────
else:
    st.markdown("""
    <div class="upload-area">
        <div style="font-size:3rem">📄</div>
        <div style="font-size:1.2rem; font-weight:600; color:#333; margin:0.5rem 0">
            Upload your Resume to Get Started
        </div>
        <div style="color:#666; font-size:0.95rem">
            Supports PDF and DOCX formats
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### How It Works")
    c1, c2, c3, c4 = st.columns(4)
    c1.info("**1️⃣ Upload**\nSelect your PDF or DOCX resume")
    c2.info("**2️⃣ Extract**\nNLP reads and parses your resume text")
    c3.info("**3️⃣ Score**\nBig Five traits scored via keyword analysis")
    c4.info("**4️⃣ Predict**\nML model predicts your personality type")
