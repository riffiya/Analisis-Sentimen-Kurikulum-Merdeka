from collections import Counter
import re
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE = Path(__file__).parent
ART = BASE / "artifacts"

# Favicon: letakkan favicon_KAR.png di folder yang sama dengan app.py
FAVICON = BASE / "favicon_KAR.png"
page_icon = None
if FAVICON.exists():
    from PIL import Image
    page_icon = Image.open(FAVICON)

st.set_page_config(
    page_title="Analisis Sentimen Kurikulum Merdeka",
    page_icon=page_icon,
    layout="centered",
    initial_sidebar_state="collapsed"
)

ALL_MODELS = ["Naive Bayes", "Logistic Regression", "SVM", "IndoBERT"]

# =====================================================
# 2. CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

:root {
    --maroon: #783D48;
    --maroon-dark: #5A2A35;
    --brown: #3B2A26;
    --muted: #7D6A5F;
}

html, body, .stApp, button, input, textarea {
    font-family: 'Poppins', sans-serif !important;
}

/* ---------- Latar gradien: cream > rose > mauve ---------- */
.stApp, [data-testid="stAppViewContainer"] {
    background: linear-gradient(170deg,
        #F8EEE1 0%, #F1D9CF 38%, #E3B7BD 72%, #C99BA8 100%) !important;
    background-attachment: fixed !important;
    color: var(--brown);
}
[data-testid="stHeader"] { background: transparent !important; }
footer { visibility: hidden; }

.block-container { max-width: 860px; padding-top: 3rem; padding-bottom: 2rem; }

.stApp p, .stApp label, .stApp li,
.stApp [data-testid="stCaptionContainer"] { color: var(--brown); }

/* ---------- Judul (tanpa kotak) ---------- */
.title-wrap { text-align: center; margin-bottom: 26px; }
.title-wrap .eyebrow {
    font-size: 14px; font-weight: 600; letter-spacing: .14em;
    color: var(--maroon); text-transform: uppercase; margin-bottom: 10px;
}
.title-wrap h1 {
    font-family: 'Poppins', sans-serif !important;
    color: var(--brown) !important;
    font-size: 34px; font-weight: 600; line-height: 1.3;
    margin: 0; padding: 0;
}
.title-wrap .rule {
    width: 64px; height: 4px; border-radius: 4px;
    background: var(--maroon); margin: 18px auto 14px auto;
}
.title-wrap p { color: var(--muted) !important; font-size: 17px; margin: 0; }

/* ---------- Tab kapsul ---------- */
[data-baseweb="tab-list"] {
    gap: 4px; background: rgba(255,255,255,0.5);
    padding: 5px; border-radius: 999px;
    width: fit-content; margin: 0 auto 18px auto;
}
button[data-baseweb="tab"] {
    border-radius: 999px !important; padding: 6px 24px !important;
    background: transparent !important;
}
button[data-baseweb="tab"] p { font-size: 16px; font-weight: 600; color: var(--brown); }
button[data-baseweb="tab"][aria-selected="true"] { background: var(--maroon) !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #FFFFFF !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }

/* ---------- Kartu ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 252, 248, 0.82) !important;
    border: 1px solid rgba(255,255,255,0.9) !important;
    border-radius: 20px !important;
    box-shadow: 0 12px 32px rgba(90, 42, 53, 0.12);
    padding: 10px 12px;
}
.label-small {
    font-size: 13px; font-weight: 700; letter-spacing: .08em;
    color: var(--muted); text-transform: uppercase; margin: 2px 0 6px 0;
}

/* ---------- Pilihan model (chip) ---------- */
[data-testid="stRadio"] [role="radiogroup"] { gap: 8px; flex-wrap: wrap; }
[data-testid="stRadio"] label {
    background: #FFFFFF;
    border: 1px solid #DCC7B6;
    border-radius: 999px;
    padding: 7px 18px;
    margin: 0 !important;
    cursor: pointer;
    transition: all .15s ease;
}
[data-testid="stRadio"] label > div:first-child { display: none !important; }
[data-testid="stRadio"] label p { font-size: 13px; font-weight: 400; color: var(--brown); }
[data-testid="stRadio"] label:hover { border-color: var(--maroon); }
[data-testid="stRadio"] label:has(input:checked) {
    background: var(--maroon);
    border-color: var(--maroon);
}
[data-testid="stRadio"] label:has(input:checked) p { color: #FFFFFF !important; }

/* ---------- Input ---------- */
[data-baseweb="textarea"], [data-baseweb="base-input"] { background: #FFFFFF !important; }
.stTextArea textarea::placeholder { color: #8C7A6E !important; opacity: 1 !important; font-size: 13px !important; }
.stTextArea textarea {
    background: #FFFFFF !important; color: var(--brown) !important;
    border: 1px solid #DCC7B6 !important; border-radius: 12px !important;
    font-size: 16px;
}
.stTextArea textarea:focus {
    border-color: var(--maroon) !important;
    box-shadow: 0 0 0 3px rgba(120,61,72,0.15) !important;
}
.stButton > button {
    background: var(--maroon) !important; border: none !important;
    border-radius: 12px !important; min-height: 48px;
}
.stButton > button p { color: #FFFFFF !important; font-size: 17px; font-weight: 600; }
.stButton > button:hover { background: var(--maroon-dark) !important; }

/* ---------- Hasil: daftar baris ---------- */
.verdict {
    border-radius: 16px; padding: 20px 22px; margin-bottom: 14px;
    display: flex; justify-content: space-between; align-items: center;
}
.verdict .v-small { font-size: 14px; color: var(--muted); }
.verdict .v-big { font-family: 'Poppins', sans-serif; font-size: 32px; font-weight: 700; }
.verdict .v-note { font-size: 14px; text-align: right; color: var(--muted); max-width: 280px; }

.row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 13px 4px; border-bottom: 1px solid rgba(120,61,72,0.12);
    font-size: 17px;
}
.row:last-child { border-bottom: none; }
.tag {
    padding: 4px 16px; border-radius: 999px;
    font-weight: 700; font-size: 15px;
}

.explain {
    margin-top: 14px; padding: 12px 16px;
    background: rgba(120,61,72,0.07); border-left: 4px solid var(--maroon);
    border-radius: 8px; font-size: 14.5px; line-height: 1.6;
}
.empty { text-align: center; padding: 26px 10px; color: var(--muted); font-size: 17px; }

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.75); border: 1px solid rgba(120,61,72,0.12);
    border-radius: 14px; padding: 12px 16px;
}
[data-testid="stMetricValue"] { color: var(--maroon) !important; font-weight: 700; }
[data-testid="stAlert"] {
    background: rgba(234,216,200,0.9) !important;
    border: 1px solid #CBAE99 !important; border-radius: 12px !important;
}
[data-testid="stAlert"] p { color: var(--brown) !important; }

.footer { text-align: center; color: #5E4A45 !important; font-size: 14px; padding: 26px 0 4px 0; }

.explain p { margin: 0 0 12px 0; }
.legend { border-top: 1px solid rgba(120,61,72,0.15); padding-top: 10px; }
.legend-item { display: flex; align-items: flex-start; gap: 12px; padding: 5px 0; opacity: .7; }
.legend-item.active { opacity: 1; font-weight: 600; }
.legend-item .tag { min-width: 76px; text-align: center; font-size: 13px; padding: 2px 12px; }
.legend-text { font-size: 14px; }
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. JUDUL
# =====================================================

st.markdown("""
<div class="title-wrap">
    <div class="eyebrow"></div>
    <h1>Analisis Sentimen<br>Kurikulum Merdeka</h1>
    <div class="rule"></div>
    <p>Klasifikasi komentar YouTube: positif, negatif, atau netral</p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 4. MODEL, PREPROCESSING, PREDIKSI
# =====================================================

@st.cache_resource
def load_classical():

    with open(ART / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)

    with open(ART / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    model_files = {
        "Naive Bayes": "model_naive_bayes.pkl",
        "Logistic Regression": "model_logistic_regression.pkl",
        "SVM": "model_svm.pkl"
    }

    models = {}

    for name, filename in model_files.items():
        with open(ART / filename, "rb") as f:
            models[name] = pickle.load(f)

    return tfidf, label_encoder, models


# =====================================================
# 5. PREPROCESSING
# =====================================================

@st.cache_resource
def load_preprocessor():

    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
        StopWordRemoverFactory
    )

    stemmer = StemmerFactory().create_stemmer()

    stopwords = set(
        StopWordRemoverFactory().get_stop_words()
    )

    stopwords -= {"tidak", "bukan", "belum", "jangan"}

    stopwords |= {
        "yg", "dgn", "utk", "krn", "sdh",
        "bgt", "aja", "deh", "sih", "dong", "nya"
    }

    return stemmer, stopwords


def basic_clean(text):

    stemmer, stopwords = load_preprocessor()

    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)

    tokens = [
        word for word in text.split()
        if word not in stopwords and len(word) > 1
    ]

    return stemmer.stem(" ".join(tokens))


# =====================================================
# 6. MEMUAT INDOBERT
# =====================================================

BERT_REPO = "rifdahhanun/indobert-sentimen-kurmer"   # model di Hugging Face


@st.cache_resource
def load_bert():

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification
    )

    # Pakai folder lokal kalau ada (saat dijalankan di laptop),
    # kalau tidak ada (saat online) unduh dari Hugging Face.
    local_dir = ART / "indobert"
    source = str(local_dir) if local_dir.exists() else BERT_REPO

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()

    return tokenizer, model


# =====================================================
# 7. FUNGSI PREDIKSI
# =====================================================

def predict_classical(text, model_name):

    tfidf, label_encoder, models = load_classical()

    cleaned = basic_clean(text)
    vector = tfidf.transform([cleaned])

    prediction = models[model_name].predict(vector)[0]

    return label_encoder.inverse_transform([prediction])[0]


def predict_bert(text):

    import torch

    tokenizer, model = load_bert()
    _, label_encoder, _ = load_classical()

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        output = model(**encoded)

    prediction = int(
        torch.argmax(output.logits, dim=1).item()
    )

    return label_encoder.inverse_transform([prediction])[0]


def predict_model(text, model_name):

    if model_name == "IndoBERT":
        return predict_bert(text)

    return predict_classical(text, model_name)


# =====================================================
# 5. TAMPILAN HASIL
# =====================================================

TAG = {
    "positif": ("#DDEFE1", "#2F6B45"),
    "negatif": ("#F5DADA", "#9B3F45"),
    "netral":  ("#DDE6F0", "#46607D"),
}


def tag_style(label):
    bg, fg = TAG.get(str(label).lower(), ("#EDE2D6", "#59443A"))
    return f"background:{bg};color:{fg};"


LABEL_INFO = {
    "positif": "Komentar cenderung mendukung atau menilai baik Kurikulum Merdeka.",
    "negatif": "Komentar cenderung mengkritik atau menolak Kurikulum Merdeka.",
    "netral":  "Komentar bersifat informatif atau tidak condong ke dukungan maupun kritik.",
}


def get_best_model():
    """Model terbaik = F1 tertinggi di hasil_evaluasi.csv (cadangan: IndoBERT)."""
    try:
        res = pd.read_csv(ART / "hasil_evaluasi.csv", index_col=0)
        best = str(res["f1"].idxmax())
        if best in ALL_MODELS:
            return best
    except Exception:
        pass
    return "IndoBERT"


def majority_label(predictions, best_label=None):
    """Label suara terbanyak; kalau seri, ikut label model terbaik."""
    labels = [str(p["Hasil Prediksi"]).lower() for p in predictions]
    counts = Counter(labels)
    top = max(counts, key=lambda l: (counts[l], l == best_label))
    return top, counts[top], len(labels)


LABEL_DESC = {
    "positif": "Komentar mendukung, memuji, atau menilai baik Kurikulum Merdeka.",
    "negatif": "Komentar mengkritik, mengeluhkan, atau menolak Kurikulum Merdeka.",
    "netral":  "Komentar bersifat informatif, bertanya, atau tidak condong mendukung maupun menolak.",
}


def legend_html(active=None):
    items = ""
    for key in ["positif", "negatif", "netral"]:
        bg, fg = TAG[key]
        cls = "legend-item active" if key == active else "legend-item"
        items += (
            f'<div class="{cls}">'
            f'<span class="tag" style="background:{bg};color:{fg};">{key.capitalize()}</span>'
            f'<span class="legend-text">{LABEL_DESC[key]}</span></div>'
        )
    return f'<div class="legend">{items}</div>'


def show_explanation(predictions):
    best = get_best_model()
    by_model = {p["Model"]: str(p["Hasil Prediksi"]).lower() for p in predictions}
    best_label = by_model.get(best)

    # ---- satu model saja ----
    if len(predictions) == 1:
        model = predictions[0]["Model"]
        label = by_model[model]
        text = f"<b>{model}</b> memprediksi komentar ini sebagai <b>{label}</b>. "
        if model == best:
            text += (f"{model} adalah model dengan performa terbaik pada tab "
                     f"Evaluasi Model, sehingga hasilnya paling dapat diandalkan.")
        else:
            text += (f"Model dengan performa terbaik pada tab Evaluasi Model adalah "
                     f"<b>{best}</b>. Pilih Semua Model untuk melihat hasilnya.")
        html = f'<div class="explain"><p>{text}</p>{legend_html(label)}</div>'
        st.markdown(html, unsafe_allow_html=True)
        return

    # ---- semua model ----
    counts = Counter(by_model.values())
    votes = ", ".join(f"{k} {v}" for k, v in counts.most_common())

    text = (f"Hasil utama mengikuti <b>{best}</b>, yaitu "
            f"<b>{best_label}</b>. {best} dijadikan acuan karena memiliki "
            f"performa terbaik pada tab Evaluasi Model.")
    if len(counts) == 1:
        text += " Semua model memberi hasil yang sama, sehingga hasilnya konsisten."
    else:
        text += (f" Model lain memberi hasil berbeda (rincian: {votes}) karena tiap model "
                 f"membaca pola kata dengan cara berbeda. Komentar singkat, ambigu, atau "
                 f"bernada sindiran memang sulit diklasifikasikan.")

    html = f'<div class="explain"><p>{text}</p>{legend_html(best_label)}</div>'
    st.markdown(html, unsafe_allow_html=True)


def show_rows(predictions):
    rows = "".join(
        f'<div class="row"><span>{p["Model"]}</span>'
        f'<span class="tag" style="{tag_style(p["Hasil Prediksi"])}">'
        f'{str(p["Hasil Prediksi"]).capitalize()}</span></div>'
        for p in predictions
    )
    st.markdown(rows, unsafe_allow_html=True)


def show_verdict(predictions):
    best = get_best_model()
    by_model = {p["Model"]: str(p["Hasil Prediksi"]).lower() for p in predictions}
    label = by_model.get(best)
    if label is None:
        return
    bg, fg = TAG.get(label, ("#EDE2D6", "#59443A"))
    html = (
        f'<div class="verdict" style="background:{bg};">'
        f'<div><div class="v-small">Hasil model terbaik ({best})</div>'
        f'<div class="v-big" style="color:{fg};">{label.capitalize()}</div></div>'
        f'<div class="v-note">{best} memiliki performa tertinggi pada tab '
        f'Evaluasi Model, sehingga hasilnya dijadikan acuan utama.</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# =====================================================
# 6. TAB
# =====================================================

tab1, tab2 = st.tabs(["Prediksi", "Evaluasi Model"])

# ---------------- TAB 1 ----------------
with tab1:
    with st.container(border=True):
        st.markdown('<div class="label-small">Model</div>', unsafe_allow_html=True)
        choice = st.radio(
            "Model",
            ["Semua Model"] + ALL_MODELS,
            horizontal=True,
            label_visibility="collapsed"
        )

        st.markdown('<div class="label-small" style="margin-top:14px;">Komentar</div>',
                    unsafe_allow_html=True)
        user_text = st.text_area(
            "Komentar",
            height=130,
            label_visibility="collapsed",
            placeholder=(
                "Contoh: Kurikulum Merdeka membantu siswa belajar "
                "sesuai minat dan kemampuannya."
            )
        )

        analyze = st.button("Analisis Sentimen", use_container_width=True, type="primary")

    st.write("")

    with st.container(border=True):
        if not analyze:
            st.markdown(
                '<div class="empty">Hasil akan muncul di sini setelah komentar dianalisis.</div>',
                unsafe_allow_html=True
            )

        elif not user_text.strip():
            st.warning("Masukkan komentar terlebih dahulu.")

        else:
            targets = ALL_MODELS if choice == "Semua Model" else [choice]
            predictions, errors = [], []
            progress = st.progress(0)

            for i, name in enumerate(targets):
                try:
                    predictions.append({
                        "Model": name,
                        "Hasil Prediksi": predict_model(user_text, name)
                    })
                except Exception as e:
                    errors.append({"Model": name, "Keterangan": str(e)})
                progress.progress((i + 1) / len(targets))

            progress.empty()

            if predictions:
                if len(predictions) > 1:
                    show_verdict(predictions)
                show_rows(predictions)
                show_explanation(predictions)
                st.caption("Hasil prediksi merupakan keluaran model, bukan penilaian mutlak.")

            if errors:
                st.warning("Beberapa model belum berhasil melakukan prediksi.")
                st.dataframe(pd.DataFrame(errors), use_container_width=True, hide_index=True)

# ---------------- TAB 2 ----------------
with tab2:
    result_path = ART / "hasil_evaluasi.csv"

    with st.container(border=True):
        if result_path.exists():
            result = pd.read_csv(result_path, index_col=0)

            metric_columns = [
                c for c in ["accuracy", "precision", "recall", "f1"]
                if c in result.columns
            ]

            if "f1" in result.columns:
                best = result["f1"].idxmax()
                m1, m2 = st.columns(2)
                m1.metric("Model terbaik (F1)", str(best))
                m2.metric("Skor F1", f"{result.loc[best, 'f1']:.4f}")

            if metric_columns:
                st.bar_chart(result[metric_columns], use_container_width=True)

            st.dataframe(result.round(4), use_container_width=True)
        else:
            st.warning(
                "File hasil_evaluasi.csv belum ditemukan. "
                "Jalankan notebook hingga tahap penyimpanan artefak."
            )

st.markdown("""
<div class="footer">Analisis Sentimen Kebijakan Kurikulum Merdeka</div>
""", unsafe_allow_html=True)
