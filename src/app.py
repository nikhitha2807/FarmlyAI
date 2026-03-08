import sys
import os
import time
import numpy as np
from PIL import Image
import streamlit as st

# Add project root to sys.path for absolute imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import SmartPotatoPredictor

# --- Page Configuration ---
st.set_page_config(
    page_title="FarmlyAI | Intelligent Precision Agriculture",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Professional Design System & CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

:root {
    --primary: #2D6A4F;
    --primary-light: #40916C;
    --primary-dark: #1B4332;
    --accent: #52B788;
    --bg-white: #FFFFFF;
    --bg-light: #F8F9FA;
    --bg-cream: #FEFAE0;
    --text-dark: #0f172a;
    --text-gray: #334155;
    --text-light: #64748b;
    --border: #DEE2E6;
    --shadow: rgba(0, 0, 0, 0.08);
}

.stApp {
    background: var(--bg-white);
    font-family: 'Poppins', sans-serif;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Navigation */
.navbar {
    background: var(--bg-white);
    padding: 1.2rem 5%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 1000;
    box-shadow: 0 2px 8px var(--shadow);
}

.logo-text {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--primary);
    letter-spacing: -0.5px;
}

.nav-links {
    display: flex;
    gap: 2rem;
    font-size: 0.95rem;
    font-weight: 500;
}

.nav-links a {
    color: #0f172a;
    text-decoration: none;
    transition: color 0.3s;
}

.nav-links a:hover {
    color: var(--primary);
}

/* Hero Section */
.hero {
    background: linear-gradient(135deg, #D8F3DC 0%, #B7E4C7 100%);
    padding: 6rem 5%;
    text-align: center;
}

.hero-title {
    font-size: 4rem;
    font-weight: 800;
    color: var(--primary-dark);
    margin-bottom: 1rem;
    letter-spacing: -2px;
}

.hero-subtitle {
    font-size: 1.3rem;
    color: #1e293b;
    font-weight: 400;
    margin-bottom: 2.5rem;
    max-width: 700px;
    margin-left: auto;
    margin-right: auto;
    line-height: 1.7;
}

.cta-button {
    background: var(--primary);
    color: white;
    padding: 1rem 2.5rem;
    border-radius: 50px;
    font-size: 1.1rem;
    font-weight: 600;
    border: none;
    cursor: pointer;
    transition: all 0.3s;
    box-shadow: 0 4px 15px rgba(45, 106, 79, 0.3);
}

.cta-button:hover {
    background: var(--primary-dark);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(45, 106, 79, 0.4);
}

/* Section Styling */
.section {
    padding: 5rem 5%;
}

.section-alt {
    background: var(--bg-light);
}

.section-title {
    font-size: 2.8rem;
    font-weight: 700;
    color: #14532d !important;
    text-align: center;
    margin-bottom: 1rem;
}

.section-desc {
    text-align: center;
    color: #334155;
    font-size: 1.1rem;
    margin-bottom: 3rem;
    max-width: 700px;
    margin-left: auto;
    margin-right: auto;
}

/* Cards */
.card {
    background: white;
    border-radius: 16px;
    padding: 2rem;
    border: 1px solid var(--border);
    transition: all 0.3s;
    height: 100%;
}

.card:hover {
    box-shadow: 0 8px 30px var(--shadow);
    transform: translateY(-5px);
    border-color: var(--accent);
}

.card-title {
    font-size: 1.5rem;
    font-weight: 600;
    color: #14532d !important;
    margin-bottom: 0.8rem;
}

.card-text {
    color: #1e293b;
    line-height: 1.7;
    font-size: 0.95rem;
}

/* Disease Cards */
.disease-card {
    background: white;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--border);
    transition: all 0.3s;
    cursor: pointer;
}

.disease-card:hover {
    box-shadow: 0 10px 40px rgba(0,0,0,0.12);
    transform: translateY(-8px);
    border-color: var(--primary);
}

.disease-img {
    width: 100%;
    height: 200px;
    object-fit: cover;
}

.disease-content {
    padding: 1.2rem;
}

.disease-name {
    font-size: 1.2rem;
    font-weight: 600;
    color: #14532d !important;
    margin-bottom: 0.5rem;
}

.disease-desc {
    color: #1e293b;
    font-size: 0.9rem;
    line-height: 1.6;
    margin-bottom: 0.8rem;
}

.badge {
    display: inline-block;
    padding: 0.3rem 0.8rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
}

.badge-fungal { background: #FFE5E5; color: #991b1b; font-weight: 700; }
.badge-bacterial { background: #FFF4E5; color: #92400e; font-weight: 700; }
.badge-viral { background: #F3E8FF; color: #6b21a8; font-weight: 700; }
.badge-environmental { background: #E0F2FE; color: #075985; font-weight: 700; }

/* Step Cards */
.step-card {
    text-align: center;
    padding: 2.5rem 1.5rem;
}

.step-number {
    font-size: 4rem;
    font-weight: 800;
    color: var(--accent);
    opacity: 0.3;
    margin-bottom: 1rem;
}

.step-title {
    font-size: 1.4rem;
    font-weight: 600;
    color: #14532d !important;
    margin-bottom: 1rem;
}

.step-desc {
    color: #1e293b;
    line-height: 1.7;
}

/* Dashboard */
.dash-card {
    background: white;
    border-radius: 16px;
    padding: 2rem;
    border: 1px solid var(--border);
    box-shadow: 0 2px 8px var(--shadow);
}

.dash-title {
    font-size: 1.3rem;
    font-weight: 600;
    color: #14532d !important;
    margin-bottom: 1.5rem;
}

/* Animations */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.fade-in {
    animation: fadeIn 0.6s ease-out;
}

/* Streamlit Overrides */
.stButton>button {
    background: var(--primary) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.7rem 2rem !important;
    font-weight: 600 !important;
    transition: all 0.3s !important;
}

.stButton>button:hover {
    background: var(--primary-dark) !important;
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(45, 106, 79, 0.3) !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 1rem;
}

.stTabs [data-baseweb="tab"] {
    background: var(--bg-light);
    border-radius: 8px;
    padding: 0.8rem 1.5rem;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: var(--primary);
    color: white;
}

/* ── High-specificity overrides to beat Streamlit injected styles ── */
div[data-testid="stMarkdownContainer"] .section-title,
div[data-testid="stMarkdownContainer"] h2.section-title,
div[data-testid="stVerticalBlock"] .section-title {
    color: #14532d !important;
}

div[data-testid="stMarkdownContainer"] .card-title,
div[data-testid="stMarkdownContainer"] h3.card-title,
div[data-testid="stVerticalBlock"] .card-title {
    color: #14532d !important;
}

div[data-testid="stMarkdownContainer"] .dash-title,
div[data-testid="stMarkdownContainer"] h3.dash-title,
div[data-testid="stVerticalBlock"] .dash-title {
    color: #14532d !important;
}

div[data-testid="stMarkdownContainer"] .disease-name,
div[data-testid="stMarkdownContainer"] h4.disease-name,
div[data-testid="stVerticalBlock"] .disease-name {
    color: #14532d !important;
}

div[data-testid="stMarkdownContainer"] .step-title,
div[data-testid="stMarkdownContainer"] h3.step-title,
div[data-testid="stVerticalBlock"] .step-title {
    color: #14532d !important;
}

/* FAQ expander headers */
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary span {
    color: #14532d !important;
    font-weight: 600 !important;
}

/* ── FIX 1: Slider Labels & Values ── */
div[data-testid="stSlider"] label,
div[data-testid="stSlider"] label p,
.stSlider label,
label {
    color: #14532d !important;
    font-weight: 600 !important;
}

div[data-testid="stSlider"] span,
div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
div[data-testid="stSlider"] div[data-testid="stTickBarMax"],
div[data-testid="stSlider"] [data-testid="stThumbValue"],
div[data-testid="stSlider"] p {
    color: #14532d !important;
    opacity: 1 !important;
}

/* ── FIX 2: Slider Track ── */
div[data-testid="stSlider"] > div > div > div > div:nth-child(2) {
    background-color: #22c55e !important;
}

/* ── FIX 3: Plant Type Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
}

.stTabs [data-baseweb="tab"] {
    color: #14532d !important;
    background-color: rgba(34, 197, 94, 0.15) !important;
    border-radius: 8px;
    padding: 0.8rem 1.5rem;
    font-weight: 600 !important;
    opacity: 1 !important;
}

.stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(34, 197, 94, 0.25) !important;
    color: #14532d !important;
}

.stTabs [aria-selected="true"] {
    background-color: #14532d !important;
    color: #ffffff !important;
}

.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] span {
    color: inherit !important;
    opacity: 1 !important;
}

/* ── FIX 4: Remove hover-only visibility ── */
.stTabs [data-baseweb="tab"] * {
    opacity: 1 !important;
}

div[data-testid="stSlider"] * {
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)

# --- Initialize Predictor ---
@st.cache_resource
def get_predictor():
    return SmartPotatoPredictor()

predictor = get_predictor()

# --- NAVIGATION BAR ---
st.markdown("""
<div class="navbar">
    <div class="logo-text">🌾 FarmlyAI</div>
    <div class="nav-links">
        <a href="#home">Home</a>
        <a href="#about">About</a>
        <a href="#diagnose">Diagnose</a>
        <a href="#encyclopedia">Encyclopedia</a>
    </div>
</div>
""", unsafe_allow_html=True)

# --- HERO SECTION ---
st.markdown("""
<div class="hero" id="home">
    <h1 class="hero-title">FarmlyAI</h1>
    <p class="hero-subtitle">
        Intelligent Precision Agriculture Platform combining Deep Learning, 
        Explainable AI, and Environmental Intelligence to protect your crops 
        and maximize yields.
    </p>
    <a href="#diagnose">
        <button class="cta-button">Start Diagnosis →</button>
    </a>
</div>
""", unsafe_allow_html=True)

# --- WHO WE ARE SECTION ---
st.markdown('<div class="section" id="about">', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">Who We Are</h2>', unsafe_allow_html=True)
st.markdown('<p class="section-desc" style="color:#334155;">Revolutionizing agriculture through artificial intelligence</p>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1], gap="large")
with col1:
    st.markdown("""
    <div class="card">
        <h3 class="card-title">Our Mission</h3>
        <p class="card-text" style="color:#1e293b;">
            FarmlyAI is an intelligent precision agriculture platform that combines cutting-edge 
            Deep Learning models with real-world environmental data to provide farmers with 
            actionable insights. We specialize in early disease detection, outbreak prediction, 
            and sustainable crop management.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.image("https://images.unsplash.com/photo-1625246333195-78d9c38ad449?auto=format&fit=crop&w=800&q=80", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# --- HOW IT WORKS ---
st.markdown('<div class="section section-alt">', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">How It Works</h2>', unsafe_allow_html=True)
st.markdown('<p class="section-desc" style="color:#334155;">Three simple steps to protect your crops</p>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
steps = [
    ("01", "Upload Image", "Capture and upload high-resolution images of affected plant leaves"),
    ("02", "AI Analysis", "Our model analyzes the image and identifies diseases with confidence scores"),
    ("03", "Get Insights", "Receive diagnosis, risk forecasts, and treatment recommendations"),
]

for col, (num, title, desc) in zip([c1, c2, c3], steps):
    with col:
        st.markdown(f"""
        <div class="card step-card">
            <div class="step-number">{num}</div>
            <h3 class="step-title">{title}</h3>
            <p class="step-desc">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# --- DIAGNOSTIC DASHBOARD ---
st.markdown('<div class="section" id="diagnose">', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">AI Diagnostic Center</h2>', unsafe_allow_html=True)
st.markdown('<p class="section-desc" style="color:#334155;">Upload a leaf sample to begin analysis</p>', unsafe_allow_html=True)

d1, d2, d3 = st.columns([1, 2, 1], gap="large")

with d1:
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.markdown('<h3 class="dash-title">Environmental Data</h3>', unsafe_allow_html=True)
    temp = st.slider("Temperature (°C)", 0, 50, 24)
    humidity = st.slider("Humidity (%)", 0, 100, 65)
    rainfall = st.slider("Rainfall (mm)", 0, 100, 8)
    st.markdown('</div>', unsafe_allow_html=True)

with d2:
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.markdown('<h3 class="dash-title">Upload & Analyze</h3>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Drop your leaf image here", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
    
    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, use_container_width=True)
        
        if st.button("Run AI Diagnosis", use_container_width=True):
            with st.spinner("Analyzing..."):
                temp_path = "temp_upload.jpg"
                img.save(temp_path)
                result = predictor.predict(temp_path, temperature=temp, humidity=humidity, rainfall=rainfall)
                os.remove(temp_path)
                st.session_state['diagnosis'] = result
    
    if 'diagnosis' in st.session_state and uploaded_file:
        res = st.session_state['diagnosis']
        st.markdown(f"""
        <div style="margin-top:2rem; padding:1.5rem; background:#F0FDF4; border:2px solid #22C55E; border-radius:12px;">
            <h3 style="color:#14532d; margin:0 0 0.5rem 0; font-size:1.5rem;">{res['disease']}</h3>
            <p style="color:#1e293b; margin:0;">Confidence: <b style="color:#14532d;">{res['confidence']}%</b></p>
            <div style="height:8px; background:#E5E7EB; border-radius:4px; margin-top:1rem;">
                <div style="width:{res['confidence']}%; height:100%; background:#22C55E; border-radius:4px;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if res.get('heatmap_path'):
            st.markdown('<p style="margin-top:1.5rem; font-weight:600; color:#0f172a;">Pathology Localization (Grad-CAM)</p>', unsafe_allow_html=True)
            st.image(res['heatmap_path'], use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

with d3:
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.markdown('<h3 class="dash-title">Outbreak Risk</h3>', unsafe_allow_html=True)
    
    if 'diagnosis' in st.session_state and uploaded_file:
        res = st.session_state['diagnosis']
        risk_color = "#22C55E" if "Low" in res['risk_label'] else "#F59E0B" if "Moderate" in res['risk_label'] else "#EF4444"
        st.markdown(f"""
        <div style="text-align:center;">
            <div style="font-size:3.5rem; font-weight:800; color:{risk_color};">{int(res['risk_probability'])}%</div>
            <div style="color:{risk_color}; font-weight:600; font-size:1.1rem; margin-top:0.5rem;">{res['risk_label']} Risk</div>
            <p style="color:#1e293b; font-size:0.85rem; margin-top:1rem; line-height:1.6;">
                Based on {temp}°C, {humidity}% humidity. 7-day forecast: {res['risk_label'].lower()} outbreak probability.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Upload an image to see risk analysis")
    
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# --- DISEASE ENCYCLOPEDIA ---
st.markdown('<div class="section section-alt" id="encyclopedia">', unsafe_allow_html=True)
st.markdown('<h2 class="section-title">Plant Disease Encyclopedia</h2>', unsafe_allow_html=True)
st.markdown('<p class="section-desc" style="color:#334155;">Comprehensive database of 97+ plant diseases with identification guides</p>', unsafe_allow_html=True)

st.markdown("""
<p style="color:#1e293b; line-height:1.8; max-width:900px; margin:0 auto 3rem; text-align:center;">
    The most common plant diseases include: <b>Rust, Septoria, Mosaic, Bacteriosis, Rot, Fungi,
    Powdery Mildew, Mold, and Leaf Curl</b>. These affect crops like potatoes, corn, rice,
    soybeans, tomatoes, and many others.
</p>
""", unsafe_allow_html=True)

# ── Helper: render a disease card using a local image ──────────────────────
import base64

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets", "encyclopedia_images")

def _img_tag(filename: str, alt: str) -> str:
    """Return base64-embedded <img> or a styled placeholder if file not yet uploaded."""
    path = os.path.join(ASSETS_DIR, filename)
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        ext = filename.rsplit(".", 1)[-1].lower()
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        return f'<img src="data:{mime};base64,{data}" class="disease-img" alt="{alt}">'
    return f'''<div class="disease-img disease-placeholder">
                   <span>{alt}</span>
                   <small>Upload {filename}</small>
               </div>'''

def render_disease_card(col, name: str, filename: str, desc: str, type_: str):
    img_html = _img_tag(filename, name)
    with col:
        st.markdown(f"""
        <div class="disease-card">
            {img_html}
            <div class="disease-content">
                <h4 class="disease-name">{name}</h4>
                <p class="disease-desc">{desc}</p>
                <span class="badge badge-{type_.lower()}">{type_}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Placeholder & hover CSS ────────────────────────────────────────────────
st.markdown("""
<style>
.disease-img {
    width: 100%;
    aspect-ratio: 4 / 3;
    object-fit: cover;
    display: block;
    transition: transform 0.35s ease, box-shadow 0.35s ease;
}
.disease-card:hover .disease-img {
    transform: scale(1.04);
    box-shadow: 0 12px 32px rgba(20,83,45,0.18);
}
.disease-placeholder {
    background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    min-height: 180px;
}
.disease-placeholder span {
    font-size: 1rem;
    font-weight: 700;
    color: #14532d;
    text-align: center;
    padding: 0 1rem;
}
.disease-placeholder small {
    font-size: 0.75rem;
    color: #166534;
    opacity: 0.8;
}
</style>
""", unsafe_allow_html=True)

tabs = st.tabs(["Potatoes", "Corn", "Rice", "Tomato", "Trees", "Flowers", "Houseplants"])

# POTATO DISEASES
with tabs[0]:
    cols = st.columns(3)
    potato_diseases = [
        ("Early Blight",   "early_blight.jpg",   "Concentric dark rings (target spots) on older leaves with surrounding yellowing. Caused by Alternaria solani.", "Fungal"),
        ("Late Blight",    "late_blight.jpg",    "Water-soaked, pale-green lesions that rapidly turn brown. Causes rapid collapse of foliage and tuber rot.", "Fungal"),
        ("Bacterial Wilt", "bacterial_wilt.jpg", "Sudden wilting of shoots, vascular browning, and milky bacterial ooze when stem is cut and placed in water.", "Bacterial"),
    ]
    for idx, (name, fname, desc, type_) in enumerate(potato_diseases):
        render_disease_card(cols[idx % 3], name, fname, desc, type_)

# CORN DISEASES
with tabs[1]:
    cols = st.columns(3)
    corn_diseases = [
        ("Common Rust",     "common_rust.jpg",     "Cinnamon-brown to dark-brown pustules scattered on both leaf surfaces. Reduces photosynthesis significantly.", "Fungal"),
        ("Gray Leaf Spot",  "gray_leaf_spot.jpg",  "Rectangular, tan-to-gray lesions running parallel to leaf veins. Thrives in warm, humid conditions.", "Fungal"),
        ("Northern Blight", "northern_blight.jpg", "Long (5-15 cm) elliptical, grayish-green to tan lesions on leaves. Can cause 50%+ yield loss if untreated.", "Fungal"),
    ]
    for idx, (name, fname, desc, type_) in enumerate(corn_diseases):
        render_disease_card(cols[idx % 3], name, fname, desc, type_)

# RICE DISEASES
with tabs[2]:
    cols = st.columns(3)
    rice_diseases = [
        ("Leaf Blast",       "leaf_blast.jpg",      "Spindle-shaped spots with gray centers and brown margins. One of the most destructive rice diseases worldwide.", "Fungal"),
        ("Bacterial Blight", "bacterial_wilt.jpg",  "Water-soaked to yellowish stripes along leaf margins that turn white or straw-colored as they expand.", "Bacterial"),
        ("Sheath Blight",    "gray_leaf_spot.jpg",  "Oval or irregular greenish-gray lesions on leaf sheaths near the waterline. Spreads rapidly in dense canopies.", "Fungal"),
    ]
    for idx, (name, fname, desc, type_) in enumerate(rice_diseases):
        render_disease_card(cols[idx % 3], name, fname, desc, type_)

# TOMATO DISEASES
with tabs[3]:
    cols = st.columns(3)
    tomato_diseases = [
        ("Mosaic Virus",   "mold.jpg",           "Mottled light and dark green mosaic pattern on leaves with leaf distortion and stunted growth.", "Viral"),
        ("Septoria Spot",  "septoria_spot.jpg",  "Small, circular spots with dark brown borders and lighter centers. Starts on lower leaves and moves upward.", "Fungal"),
        ("Fusarium Wilt",  "fusarium_wilt.jpg",  "Yellowing of lower leaves progressing upward, followed by wilting. Brown vascular discoloration inside stem.", "Fungal"),
        ("Powdery Mildew", "powdery_mildew.jpg", "White powdery fungal growth on leaf surfaces. Causes leaf curling, yellowing, and premature defoliation.", "Fungal"),
        ("Leaf Curl",      "leaf_curl.jpg",      "Upward or downward curling of leaves, often accompanied by yellowing and stunted growth. Virus-transmitted.", "Viral"),
    ]
    for idx, (name, fname, desc, type_) in enumerate(tomato_diseases):
        render_disease_card(cols[idx % 3], name, fname, desc, type_)

# TREE DISEASES
with tabs[4]:
    cols = st.columns(3)
    tree_diseases = [
        ("Powdery Mildew", "powdery_mildew.jpg", "White powdery coating on young shoots and leaves. Inhibits photosynthesis and weakens the tree over time.", "Fungal"),
        ("Sooty Mold",     "mold.jpg",           "Black sooty coating on leaves caused by fungal growth on honeydew secreted by sap-sucking insects.", "Fungal"),
        ("Fire Blight",    "bacterial_wilt.jpg", "Shoots and blossoms appear scorched and brown. Bacterial infection spreads rapidly in warm, wet weather.", "Bacterial"),
    ]
    for idx, (name, fname, desc, type_) in enumerate(tree_diseases):
        render_disease_card(cols[idx % 3], name, fname, desc, type_)

# FLOWER DISEASES
with tabs[5]:
    cols = st.columns(3)
    flower_diseases = [
        ("Powdery Mildew", "powdery_mildew.jpg", "White powdery patches on petals and leaves. Common in roses and dahlias in humid, shaded conditions.", "Fungal"),
        ("Gray Mold",      "mold.jpg",           "Fuzzy gray mold (Botrytis) on petals and stems. Thrives in cool, damp environments with poor air circulation.", "Fungal"),
        ("Leaf Curl",      "leaf_curl.jpg",      "Distorted, curled leaves caused by aphid feeding or viral infection. Reduces flowering and plant vigour.", "Viral"),
    ]
    for idx, (name, fname, desc, type_) in enumerate(flower_diseases):
        render_disease_card(cols[idx % 3], name, fname, desc, type_)

# HOUSEPLANT DISEASES
with tabs[6]:
    cols = st.columns(3)
    house_diseases = [
        ("Root Rot",     "fusarium_wilt.jpg", "Overwatering causes roots to decay. Leaves yellow and wilt despite moist soil. Remove affected roots immediately.", "Fungal"),
        ("Sooty Mold",   "mold.jpg",          "Black mold growing on honeydew left by scale insects or mealybugs. Wipe leaves and treat the pest source.", "Fungal"),
        ("Mosaic Virus", "mold.jpg",          "Mottled yellow-green discoloration on leaves. Spread by infected tools or insects. No cure — remove plant.", "Viral"),
    ]
    for idx, (name, fname, desc, type_) in enumerate(house_diseases):
        render_disease_card(cols[idx % 3], name, fname, desc, type_)

st.markdown('</div>', unsafe_allow_html=True)

# --- FAQ SECTION ---
st.markdown('<div class="section">', unsafe_allow_html=True)
st.markdown('<h2 class="section-title" style="color:#14532d;">Frequently Asked Questions</h2>', unsafe_allow_html=True)

faq_col = st.columns([1, 2, 1])[1]
with faq_col:
    with st.expander("Is there an app to identify plant diseases?"):
        st.write("""
        **FarmlyAI** is a comprehensive platform that stores detailed information on 97+ plant diseases, 
        provides AI-based image analysis, and combines environmental data for outbreak prediction.
        """)
    
    with st.expander("How accurate is the AI diagnosis?"):
        st.write("""
        Our deep learning model achieves over 95% accuracy on validated datasets using state-of-the-art 
        convolutional neural networks combined with explainable AI (Grad-CAM).
        """)
    
    with st.expander("What crops does FarmlyAI support?"):
        st.write("""
        We support potatoes, corn, rice, tomatoes, soybeans, and many other major crops. Our database 
        covers 97+ diseases across various plant types including trees, flowers, and houseplants.
        """)

st.markdown('</div>', unsafe_allow_html=True)

# --- FOOTER ---
st.markdown("""
<div style="background:#F8F9FA; padding:3rem 5%; text-align:center; border-top:1px solid #DEE2E6; margin-top:4rem;">
    <h3 style="color:#2D6A4F; font-size:1.8rem; font-weight:700; margin-bottom:0.5rem;">🌾 FarmlyAI</h3>
    <p style="color:#334155; margin-bottom:1.5rem;">Intelligent Precision Agriculture Platform</p>
    <p style="color:#475569; font-size:0.9rem;">&copy; 2026 FarmlyAI. All rights reserved. Built for sustainable farming.</p>
</div>
""", unsafe_allow_html=True)
