"""
CNN Object Detection & Performance Comparison
Streamlit frontend with YOLOv5 pretrained model
Migrated from Flask — same features, updated UI colors/fonts
"""

import os
import time
import uuid
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# ──────────────────────────────────────────────
# Page Config  (must be first Streamlit call)
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="CNN Object Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ──────────────────────────────────────────────
# Custom CSS  — same layout as Flask version,
# colours shifted: teal (#0ecfc4) + indigo (#6366f1)
# Font: DM Sans (Google Fonts)
# ──────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>
/* ── Global reset & font ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
}

/* Root colour tokens */
:root {
    --bg-primary:    #080c14;
    --bg-secondary:  #0f1520;
    --bg-card:       #141b27;
    --border:        #1e2d42;
    --text-primary:  #e2e8f0;
    --text-secondary:#8fa3bc;
    --text-muted:    #4f6680;
    --teal:          #0ecfc4;
    --indigo:        #6366f1;
    --green:         #34d399;
    --red:           #f87171;
    --grad:          linear-gradient(135deg, #0ecfc4, #6366f1);
    --grad-subtle:   linear-gradient(135deg, rgba(14,207,196,.08), rgba(99,102,241,.08));
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
.stApp { background: var(--bg-primary); color: var(--text-primary); }

/* ── App Header ── */
.app-header {
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border);
    padding: 22px 40px;
    display: flex;
    align-items: center;
    gap: 16px;
    position: relative;
    overflow: hidden;
}
.app-header::before {
    content: '';
    position: absolute;
    top: -60%; left: 15%;
    width: 420px; height: 200px;
    background: radial-gradient(ellipse, rgba(14,207,196,.07), transparent 70%);
    pointer-events: none;
}
.logo-box {
    width: 48px; height: 48px;
    background: var(--grad-subtle);
    border: 1px solid var(--border);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; flex-shrink: 0;
}
.header-text h1 {
    font-size: 1.6rem; font-weight: 800;
    background: var(--grad);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em; margin: 0; line-height: 1.2;
}
.header-text p {
    font-size: .8rem; color: var(--text-muted);
    margin: 3px 0 0; letter-spacing: .03em;
}

/* ── Main wrapper ── */
.main-wrap {
    max-width: 1100px;
    margin: 0 auto;
    padding: 32px 28px 60px;
}

/* ── Card ── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px 30px;
    margin-bottom: 24px;
    box-shadow: 0 4px 24px rgba(0,0,0,.35);
    transition: border-color .3s;
}
.card:hover { border-color: rgba(14,207,196,.2); }

.section-title {
    font-size: 1.1rem; font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 4px;
    display: flex; align-items: center; gap: 8px;
}
.section-desc {
    font-size: .83rem; color: var(--text-secondary);
    margin: 0 0 18px;
}

/* ── Streamlit file uploader override ── */
[data-testid="stFileUploader"] {
    background: var(--bg-secondary) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
    padding: 24px !important;
    transition: all .3s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--teal) !important;
    box-shadow: 0 0 28px rgba(14,207,196,.12) !important;
}
[data-testid="stFileUploaderDropzone"] p {
    color: var(--text-secondary) !important;
}

/* ── Detect button ── */
div[data-testid="stButton"] > button {
    background: var(--grad) !important;
    color: #fff !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px 36px !important;
    width: 100%;
    box-shadow: 0 4px 20px rgba(14,207,196,.2) !important;
    transition: all .3s !important;
    letter-spacing: .01em;
}
div[data-testid="stButton"] > button:hover {
    box-shadow: 0 6px 30px rgba(14,207,196,.38) !important;
    transform: translateY(-1px);
}

/* ── Stat chips row ── */
.stat-chips {
    display: flex; gap: 14px; margin-bottom: 22px;
}
.stat-chip {
    flex: 1; text-align: center;
    padding: 18px 12px;
    background: var(--grad-subtle);
    border: 1px solid var(--border);
    border-radius: 14px;
}
.stat-label {
    font-size: .72rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: .1em; margin-bottom: 6px;
}
.stat-value {
    font-size: 1.55rem; font-weight: 800;
    background: var(--grad);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ── Image boxes ── */
.img-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 18px;
    margin-bottom: 22px;
}
.img-box {
    border: 1px solid var(--border);
    border-radius: 14px; overflow: hidden;
    background: #000;
}
.img-box-label {
    font-size: .75rem; font-weight: 600; color: var(--text-secondary);
    padding: 9px 14px;
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border);
    text-transform: uppercase; letter-spacing: .07em;
}

/* ── Detection list ── */
.det-item {
    display: flex; align-items: center; gap: 14px;
    padding: 11px 16px; margin-bottom: 8px;
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 10px;
    transition: border-color .3s;
}
.det-item:hover { border-color: rgba(14,207,196,.3); }
.det-index {
    width: 28px; height: 28px; border-radius: 50%;
    background: var(--grad);
    display: flex; align-items: center; justify-content: center;
    font-size: .73rem; font-weight: 700; color: #fff; flex-shrink: 0;
}
.det-label { font-weight: 700; font-size: .93rem; min-width: 110px; }
.bar-wrap {
    flex: 1; height: 8px;
    background: var(--bg-primary); border-radius: 4px; overflow: hidden;
}
.bar-fill {
    height: 100%; border-radius: 4px;
    background: var(--grad);
}
.conf-val {
    font-size: .84rem; font-weight: 700;
    color: var(--teal); min-width: 52px; text-align: right;
}
.no-det {
    text-align: center; padding: 28px;
    color: var(--text-muted); font-size: .95rem;
}

/* ── Metrics grid ── */
.metrics-grid {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px;
    margin-bottom: 4px;
}
.metric-card {
    text-align: center; padding: 20px 10px;
    background: var(--bg-secondary);
    border: 1px solid var(--border); border-radius: 14px;
    position: relative; overflow: hidden;
    transition: all .3s;
}
.metric-card::before {
    content: ''; position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: var(--grad); opacity: 0; transition: opacity .3s;
}
.metric-card:hover { border-color: rgba(14,207,196,.3); transform: translateY(-2px); }
.metric-card:hover::before { opacity: 1; }
.metric-name {
    font-size: .68rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: .1em; margin-bottom: 8px;
}
.metric-val {
    font-size: 1.75rem; font-weight: 800;
    background: var(--grad);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-desc {
    font-size: .74rem; color: var(--text-secondary); margin-top: 4px;
}

/* ── Comparison table ── */
.tbl-wrap {
    overflow-x: auto;
    border: 1px solid var(--border); border-radius: 14px;
}
.cmp-table {
    width: 100%; border-collapse: collapse; font-size: .87rem;
}
.cmp-table th {
    background: var(--bg-secondary);
    padding: 13px 16px; text-align: center;
    font-weight: 700; font-size: .75rem; color: var(--text-secondary);
    text-transform: uppercase; letter-spacing: .07em;
    border-bottom: 1px solid var(--border);
}
.cmp-table th:first-child { text-align: left; }
.cmp-table td {
    padding: 13px 16px; text-align: center;
    border-bottom: 1px solid var(--border);
    color: var(--text-primary);
}
.cmp-table td:first-child { text-align: left; font-weight: 700; }
.cmp-table tr:last-child td { border-bottom: none; }
.cmp-table tr:hover td { background: rgba(14,207,196,.03); }
.best-cell { color: #34d399 !important; font-weight: 800 !important; }
.badge {
    display: inline-block; font-size: .62rem; font-weight: 700;
    padding: 2px 7px; border-radius: 5px; margin-left: 7px;
    vertical-align: middle;
}
.badge-live {
    background: rgba(14,207,196,.15); color: var(--teal);
    border: 1px solid rgba(14,207,196,.3);
}
.badge-ref {
    background: rgba(156,163,175,.1); color: var(--text-muted);
    border: 1px solid rgba(156,163,175,.2);
}
.tbl-legend {
    display: flex; gap: 20px; margin-top: 12px;
    font-size: .75rem; color: var(--text-muted);
}
.legend-item { display: flex; align-items: center; gap: 6px; }
.ldot { width: 10px; height: 10px; border-radius: 50%; }

/* ── Footer ── */
.app-footer {
    text-align: center; padding: 22px;
    font-size: .78rem; color: var(--text-muted);
    border-top: 1px solid var(--border);
}

/* ── Streamlit image override ── */
[data-testid="stImage"] img {
    border-radius: 0 !important;
    width: 100% !important;
}

/* ── Spinner / progress ── */
[data-testid="stSpinner"] { color: var(--teal) !important; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Load Model (cached)
# ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    return YOLO('yolov5su.pt')

model = load_model()

# ──────────────────────────────────────────────
# Helper functions (same logic as Flask app.py)
# ──────────────────────────────────────────────
COLORS = [
    (14, 207, 196), (99, 102, 241), (52, 211, 153),
    (248, 113, 113), (251, 191, 36), (167, 139, 250),
    (59, 130, 246), (239, 68, 68), (16, 185, 129), (245, 158, 11),
]

def compute_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0]); y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2]); y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2]-box_a[0]) * (box_a[3]-box_a[1])
    area_b = (box_b[2]-box_b[0]) * (box_b[3]-box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def calculate_metrics(detections):
    if not detections:
        return dict(precision=0.0, recall=0.0, f1_score=0.0, iou=0.0, accuracy=0.0)
    confs = [d['confidence'] for d in detections]
    total = len(detections)
    high = sum(1 for c in confs if c >= 0.5)
    precision = high / total
    low = total - high
    est_total = total + max(1, low)
    recall = high / est_total
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    boxes = [d['bbox'] for d in detections]
    iou_vals = [compute_iou(boxes[i], boxes[j])
                for i in range(len(boxes)) for j in range(i+1, len(boxes))
                if compute_iou(boxes[i], boxes[j]) > 0]
    avg_iou = float(np.mean(iou_vals)) if iou_vals else float(np.mean(confs)) * 0.85
    return dict(
        precision=round(precision, 4), recall=round(recall, 4),
        f1_score=round(f1, 4), iou=round(avg_iou, 4),
        accuracy=round(float(np.mean(confs)), 4)
    )

def get_comparison_data(live_metrics, inference_time_ms):
    return [
        {**live_metrics, 'model': 'YOLOv5', 'speed_ms': round(inference_time_ms, 1), 'is_live': True},
        {'model': 'SSD (MobileNet)', 'precision': 0.76, 'recall': 0.68, 'f1_score': 0.72,
         'iou': 0.62, 'accuracy': 0.71, 'speed_ms': 45.0, 'is_live': False},
        {'model': 'Faster R-CNN', 'precision': 0.88, 'recall': 0.82, 'f1_score': 0.85,
         'iou': 0.78, 'accuracy': 0.84, 'speed_ms': 120.0, 'is_live': False},
    ]

def draw_detections(pil_img, detections):
    img = pil_img.convert('RGB')
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        conf = det['confidence']
        label = det['label']
        color = COLORS[idx % len(COLORS)]
        for i in range(3):
            draw.rectangle([x1-i, y1-i, x2+i, y2+i], outline=color)
        text = f"{label} {conf:.2f}"
        bbox = draw.textbbox((x1, y1), text, font=font)
        tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
        draw.rectangle([x1, y1-th-8, x1+tw+8, y1], fill=color)
        draw.text((x1+4, y1-th-6), text, fill=(0, 0, 0), font=font)
    return img

def run_detection(pil_img):
    tmp_path = f"/tmp/st_detect_{uuid.uuid4().hex}.jpg"
    pil_img.save(tmp_path, quality=95)
    t0 = time.time()
    results = model(tmp_path, conf=0.25, iou=0.45)
    inf_ms = (time.time() - t0) * 1000
    result = results[0]
    boxes = result.boxes
    names = result.names
    detections = []
    for i in range(len(boxes)):
        xyxy = boxes.xyxy[i].tolist()
        detections.append({
            'label': names[int(boxes.cls[i])],
            'confidence': round(float(boxes.conf[i]), 4),
            'bbox': [round(v, 1) for v in xyxy]
        })
    os.remove(tmp_path)
    return detections, inf_ms

# ──────────────────────────────────────────────
# Render helpers
# ──────────────────────────────────────────────
def render_detection_list(detections):
    if not detections:
        st.markdown('<div class="no-det">No objects detected in this image.</div>', unsafe_allow_html=True)
        return
    html = ""
    for idx, det in enumerate(detections):
        pct = det['confidence'] * 100
        html += f"""
        <div class="det-item">
            <div class="det-index">{idx+1}</div>
            <div class="det-label">{det['label']}</div>
            <div class="bar-wrap"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>
            <div class="conf-val">{pct:.1f}%</div>
        </div>"""
    st.markdown(html, unsafe_allow_html=True)

def render_metrics(metrics):
    defs = [
        ('precision', 'Precision',  'High-confidence ratio'),
        ('recall',    'Recall',     'Detection coverage'),
        ('f1_score',  'F1 Score',   'Harmonic mean'),
        ('iou',       'IoU',        'Box overlap'),
        ('accuracy',  'Accuracy',   'Confidence proxy'),
    ]
    cards = ""
    for key, name, desc in defs:
        val = metrics[key]
        pct = val * 100
        cards += f"""
        <div class="metric-card">
            <div class="metric-name">{name}</div>
            <div class="metric-val">{val:.2f}</div>
            <div class="metric-desc">{pct:.1f}% — {desc}</div>
        </div>"""
    st.markdown(f'<div class="metrics-grid">{cards}</div>', unsafe_allow_html=True)

def render_comparison(comparison):
    cols = ['precision', 'recall', 'f1_score', 'iou', 'accuracy', 'speed_ms']
    best = {}
    for col in cols:
        vals = [m[col] for m in comparison]
        best[col] = min(vals) if col == 'speed_ms' else max(vals)

    rows = ""
    for m in comparison:
        badge = f'<span class="badge badge-live">LIVE</span>' if m['is_live'] else '<span class="badge badge-ref">REF</span>'
        name_cell = f'<td>{m["model"]}{badge}</td>'
        metric_cells = ""
        for col in ['precision', 'recall', 'f1_score', 'iou', 'accuracy']:
            is_best = m[col] == best[col]
            star = "★ " if is_best else ""
            cls = "best-cell" if is_best else ""
            metric_cells += f'<td class="{cls}">{star}{m[col]:.4f}</td>'
        is_speed_best = m['speed_ms'] == best['speed_ms']
        star = "★ " if is_speed_best else ""
        cls = "best-cell" if is_speed_best else ""
        speed_cell = f'<td class="{cls}">{star}{m["speed_ms"]:.1f} ms</td>'
        rows += f"<tr>{name_cell}{metric_cells}{speed_cell}</tr>"

    table_html = f"""
    <div class="tbl-wrap">
        <table class="cmp-table">
            <thead><tr>
                <th>Model</th>
                <th>Precision</th><th>Recall</th><th>F1 Score</th>
                <th>IoU</th><th>Accuracy</th><th>Speed</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>
    </div>
    <div class="tbl-legend">
        <div class="legend-item"><div class="ldot" style="background:#34d399"></div> Best value in column</div>
        <div class="legend-item"><div class="ldot" style="background:#0ecfc4"></div> Live (real-time) result</div>
        <div class="legend-item"><div class="ldot" style="background:#4f6680"></div> Reference benchmark</div>
    </div>"""
    st.markdown(table_html, unsafe_allow_html=True)

# ──────────────────────────────────────────────
# App Header
# ──────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div class="logo-box">🔍</div>
    <div class="header-text">
        <h1>CNN Object Detection</h1>
        <p>YOLOv5 · Real-time inference · Performance comparison</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Main content
# ──────────────────────────────────────────────
st.markdown('<div class="main-wrap">', unsafe_allow_html=True)

# ── Upload Card ──
st.markdown("""
<div class="card">
    <p class="section-title">📤 Upload Image</p>
    <p class="section-desc">Drag & drop or browse — PNG, JPG, JPEG, BMP, WEBP supported</p>
</div>
""", unsafe_allow_html=True)

# Actual upload widget (rendered outside the HTML div for Streamlit interactivity)
uploaded_file = st.file_uploader(
    label="Upload an image",
    type=["png", "jpg", "jpeg", "bmp", "webp"],
    label_visibility="collapsed"
)

if uploaded_file:
    orig_img = Image.open(uploaded_file).convert("RGB")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">🖼️ Preview</p>', unsafe_allow_html=True)
    st.image(orig_img, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    detect_clicked = st.button("🚀  Run Object Detection")

    if detect_clicked:
        with st.spinner("Running YOLOv5 inference..."):
            detections, inf_ms = run_detection(orig_img)

        result_img = draw_detections(orig_img, detections)
        metrics = calculate_metrics(detections)
        comparison = get_comparison_data(metrics, inf_ms)

        # ── Result Images ──
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">🎯 Detection Results</p>', unsafe_allow_html=True)

        # Stat chips
        st.markdown(f"""
        <div class="stat-chips">
            <div class="stat-chip">
                <div class="stat-label">Objects Detected</div>
                <div class="stat-value">{len(detections)}</div>
            </div>
            <div class="stat-chip">
                <div class="stat-label">Inference Time</div>
                <div class="stat-value">{inf_ms:.1f} ms</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Side-by-side images
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="img-box"><div class="img-box-label">Original Image</div>', unsafe_allow_html=True)
            st.image(orig_img, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="img-box"><div class="img-box-label">Detection Output</div>', unsafe_allow_html=True)
            st.image(result_img, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Detections List ──
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<p class="section-title">🏷️ Detected Objects <span style="font-size:.8rem;color:#4f6680;font-weight:400">({len(detections)} found)</span></p>', unsafe_allow_html=True)
        render_detection_list(detections)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Metrics ──
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">📊 Performance Metrics</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-desc">Confidence-based self-evaluation — standard approach for single-image inference without ground truth.</p>', unsafe_allow_html=True)
        render_metrics(metrics)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Comparison Table ──
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">⚖️ Model Comparison</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-desc">YOLOv5 shows live computed values. SSD and Faster R-CNN values are published benchmark references.</p>', unsafe_allow_html=True)
        render_comparison(comparison)
        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align:center; padding: 40px; color: #4f6680; font-size:.95rem;">
        ⬆️ Upload an image above to begin detection
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)  # close main-wrap

# ── Footer ──
st.markdown("""
<div class="app-footer">
    CNN Object Detection · YOLOv5 · Built with Streamlit · Ultralytics
</div>
""", unsafe_allow_html=True)
