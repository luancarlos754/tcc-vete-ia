import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path


st.set_page_config(
    page_title="Vet-IA | Classificação de Leucócitos",
    page_icon="🔬",
    layout="wide",
)


st.markdown(
    """
    <style>
        :root {
            --vet-bg: #050a13;
            --vet-bg-soft: #0a1421;
            --vet-panel: rgba(10, 23, 38, 0.88);
            --vet-panel-strong: #0d1b2a;
            --vet-cyan: #61e7ff;
            --vet-cyan-strong: #19cce9;
            --vet-purple: #aa77ff;
            --vet-pink: #f15bc5;
            --vet-mint: #65f2c0;
            --vet-ink: #eaf7ff;
            --vet-muted: #91a7ba;
            --vet-line: rgba(106, 221, 255, 0.18);
        }

        html, body, [class*="css"] {
            font-family: Inter, "Segoe UI", sans-serif;
        }

        .stApp {
            background:
                radial-gradient(ellipse at 82% 5%, rgba(42, 151, 186, 0.19), transparent 34rem),
                radial-gradient(ellipse at 15% 13%, rgba(139, 79, 214, 0.17), transparent 32rem),
                linear-gradient(180deg, #07111d 0%, var(--vet-bg) 62%, #070c15 100%);
            color: var(--vet-ink);
        }

        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            background:
                repeating-linear-gradient(90deg, rgba(139, 216, 247, 0.035) 0 1px, transparent 1px 68px),
                repeating-linear-gradient(0deg, rgba(139, 216, 247, 0.03) 0 1px, transparent 1px 68px);
            mask-image: linear-gradient(180deg, #000 0, rgba(0,0,0,.62) 55%, transparent 100%);
            z-index: 0;
        }

        .main .block-container {
            position: relative;
            z-index: 1;
            max-width: 1320px;
            padding: 2rem 2rem 4rem;
        }

        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { right: 1.5rem; }

        [data-testid="stSidebar"] {
            background: #08111d;
            border-right: 1px solid var(--vet-line);
        }

        [data-testid="stSidebar"] > div:first-child {
            background:
                radial-gradient(ellipse at 20% 0%, rgba(68, 197, 230, 0.1), transparent 25rem),
                linear-gradient(180deg, #091522 0%, #070d17 100%);
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {
            color: var(--vet-ink);
        }

        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
        [data-testid="stSidebar"] small {
            color: var(--vet-muted);
        }

        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            margin-bottom: 1.2rem;
        }

        .brand-mark {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 3.1rem;
            height: 3.1rem;
            flex: 0 0 auto;
            border: 1px solid rgba(97, 231, 255, 0.48);
            border-radius: 15px;
            background:
                linear-gradient(145deg, rgba(97, 231, 255, 0.18), rgba(170, 119, 255, 0.17)),
                #0b1b2b;
            color: var(--vet-cyan);
            box-shadow: 0 0 26px rgba(31, 203, 232, 0.16), inset 0 0 18px rgba(97, 231, 255, 0.06);
            font-weight: 900;
            letter-spacing: 0.04em;
        }

        .brand-text strong {
            display: block;
            color: #f2fbff;
            font-size: 1.18rem;
            line-height: 1.1;
            letter-spacing: 0.02em;
        }

        .brand-text span {
            display: block;
            color: var(--vet-muted);
            font-size: 0.78rem;
            margin-top: 0.32rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .hero {
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(97, 231, 255, 0.24);
            border-radius: 25px;
            background:
                radial-gradient(ellipse at 83% 40%, rgba(59, 203, 230, 0.13), transparent 30rem),
                linear-gradient(135deg, rgba(18, 39, 57, 0.96), rgba(8, 15, 28, 0.98) 56%, rgba(24, 15, 41, 0.96));
            padding: clamp(1.5rem, 4vw, 3.2rem);
            box-shadow: 0 28px 75px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255,255,255,.04);
            backdrop-filter: blur(16px);
        }

        .hero::before {
            content: "";
            position: absolute;
            width: 28rem;
            height: 28rem;
            right: -9rem;
            top: -13rem;
            border: 1px solid rgba(97, 231, 255, 0.14);
            border-radius: 50%;
            box-shadow:
                0 0 0 2rem rgba(97, 231, 255, 0.025),
                0 0 0 4rem rgba(170, 119, 255, 0.025);
            pointer-events: none;
        }

        .hero::after {
            content: "HEMATOLOGY  /  VISION SYSTEM";
            position: absolute;
            right: 2rem;
            bottom: 1.25rem;
            color: rgba(127, 194, 214, 0.34);
            font-size: 0.64rem;
            letter-spacing: 0.2em;
            pointer-events: none;
        }

        .hero-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.2fr) minmax(290px, 0.8fr);
            gap: clamp(1.5rem, 4vw, 3.5rem);
            align-items: stretch;
        }

        .hero .brand-text strong,
        .hero h1 {
            color: #f5fbff;
        }

        .hero .brand-text span,
        .hero p {
            color: rgba(206, 225, 239, 0.76);
        }

        .hero-label {
            width: fit-content;
            border: 1px solid rgba(97, 231, 255, 0.3);
            border-radius: 999px;
            background: rgba(47, 192, 222, 0.08);
            color: var(--vet-cyan);
            padding: 0.42rem 0.82rem;
            margin: 0.1rem 0 1.15rem;
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
        }

        .hero h1 {
            max-width: 780px;
            margin: 0 0 1rem;
            font-size: clamp(2.35rem, 5.1vw, 4.7rem);
            line-height: 1.02;
            letter-spacing: -0.045em;
        }

        .hero h1 em {
            color: var(--vet-cyan);
            font-style: normal;
            text-shadow: 0 0 28px rgba(97, 231, 255, 0.2);
        }

        .hero p {
            max-width: 680px;
            margin: 0;
            font-size: 1rem;
            line-height: 1.75;
        }

        .hero-actions {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-top: 1.55rem;
        }

        .hero-chip {
            display: inline-flex;
            align-items: center;
            min-height: 2.25rem;
            border: 1px solid rgba(138, 183, 205, 0.22);
            border-radius: 999px;
            background: rgba(13, 29, 45, 0.74);
            color: rgba(219, 239, 249, 0.88);
            padding: 0 0.82rem;
            font-size: 0.78rem;
            font-weight: 700;
        }

        .signal-panel {
            position: relative;
            border: 1px solid rgba(160, 125, 226, 0.27);
            border-radius: 20px;
            background: linear-gradient(155deg, rgba(9, 17, 31, 0.9), rgba(15, 19, 38, 0.94));
            padding: 1.15rem;
            min-height: 100%;
            box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
        }

        .signal-panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 1.1rem;
        }

        .signal-panel strong {
            color: #f2f8ff;
            font-size: 0.92rem;
        }

        .signal-status {
            border-radius: 999px;
            background: rgba(101, 242, 192, 0.1);
            color: var(--vet-mint);
            padding: 0.3rem 0.62rem;
            font-size: 0.66rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .signal-list {
            display: grid;
            gap: 0.62rem;
        }

        .signal-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.7rem;
            border: 1px solid rgba(152, 190, 210, 0.12);
            border-radius: 13px;
            background: rgba(255,255,255,0.035);
            padding: 0.78rem 0.82rem;
        }

        .signal-item span {
            color: var(--vet-muted);
            font-size: 0.75rem;
        }

        .signal-item b {
            color: #eaf8ff;
            font-size: 0.78rem;
            text-align: right;
        }

        .signal-meta {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            margin-top: 1rem;
            padding-top: 0.9rem;
            border-top: 1px solid rgba(152, 190, 210, 0.12);
            color: #8096a9;
            font-size: 0.68rem;
            letter-spacing: 0.07em;
            text-transform: uppercase;
        }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 1.05rem 0 2.15rem;
        }

        .metric-card {
            border: 1px solid var(--vet-line);
            border-radius: 17px;
            background: linear-gradient(145deg, rgba(13, 29, 45, 0.88), rgba(8, 18, 30, 0.94));
            padding: 1.05rem 1.15rem;
            box-shadow: 0 16px 38px rgba(0, 0, 0, 0.18), inset 0 1px 0 rgba(255,255,255,.025);
        }

        .metric-card strong {
            display: block;
            color: #e8f8ff;
            font-size: 0.92rem;
            line-height: 1.2;
        }

        .metric-card span {
            display: block;
            margin-top: 0.45rem;
            color: var(--vet-muted);
            font-size: 0.8rem;
            line-height: 1.45;
        }

        .section-title {
            margin: 0.2rem 0 0.5rem;
            color: #f0f9ff;
            font-size: 1.32rem;
            font-weight: 800;
            letter-spacing: -0.025em;
        }

        .section-copy {
            margin: 0 0 1rem;
            color: var(--vet-muted);
            line-height: 1.65;
            font-size: 0.9rem;
        }

        .section-kicker {
            color: var(--vet-cyan);
            font-size: 0.68rem;
            font-weight: 800;
            letter-spacing: 0.16em;
            margin-bottom: 0.4rem;
            text-transform: uppercase;
        }

        .section-heading {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1.25rem;
            margin: 0.5rem 0 1rem;
        }

        .section-heading small {
            color: #8299ac;
            font-size: 0.7rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }

        .result-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            border-radius: 999px;
            border: 1px solid rgba(97, 231, 255, 0.24);
            background: rgba(36, 162, 194, 0.1);
            color: #a8f3ff;
            padding: 0.38rem 0.78rem;
            font-weight: 800;
            font-size: 0.78rem;
            margin: 0.2rem 0.35rem 0.75rem 0;
        }

        .result-pill.basofilo {
            color: #a7f1ff;
            border-color: rgba(97, 231, 255, 0.32);
            background: rgba(97, 231, 255, 0.09);
        }

        .result-pill.eosinofilo {
            color: #ff9de0;
            border-color: rgba(241, 91, 197, 0.3);
            background: rgba(241, 91, 197, 0.09);
        }

        .result-pill.linfocito {
            color: #c5a7ff;
            border-color: rgba(170, 119, 255, 0.32);
            background: rgba(170, 119, 255, 0.1);
        }

        .result-pill.monocito {
            color: #ffd28b;
            border-color: rgba(255, 189, 89, 0.34);
            background: rgba(255, 189, 89, 0.1);
        }

        .result-pill.neutrofilo {
            color: #aaf5cf;
            border-color: rgba(101, 242, 192, 0.3);
            background: rgba(101, 242, 192, 0.08);
        }

        .research-note {
            border: 1px solid rgba(170, 119, 255, 0.24);
            border-left: 3px solid var(--vet-purple);
            border-radius: 13px;
            background: linear-gradient(100deg, rgba(97, 231, 255, 0.045), rgba(170, 119, 255, 0.075));
            color: #a8bbcb;
            padding: 0.88rem 1rem;
            margin: 0 0 1.55rem;
            line-height: 1.55;
            font-size: 0.82rem;
        }

        .research-note strong {
            color: #dfd0ff;
        }

        .creator {
            border-top: 1px solid var(--vet-line);
            margin-top: 1.25rem;
            padding-top: 1.1rem;
            color: var(--vet-muted);
            font-size: 0.8rem;
            line-height: 1.8;
        }

        div[data-testid="stFileUploader"] {
            border: 1px solid var(--vet-line);
            border-radius: 19px;
            background:
                radial-gradient(ellipse at 80% 0%, rgba(82, 194, 223, 0.08), transparent 28rem),
                rgba(9, 20, 33, 0.86);
            padding: 0.75rem;
            box-shadow: 0 18px 46px rgba(0,0,0,.2);
        }

        [data-testid="stFileUploaderDropzone"] {
            border: 1px dashed rgba(97, 231, 255, 0.34);
            border-radius: 14px;
            background: rgba(5, 13, 23, 0.55);
        }

        [data-testid="stFileUploaderDropzone"] > div {
            color: var(--vet-muted);
        }

        [data-testid="stFileUploaderDropzone"] button,
        .stButton button,
        .stDownloadButton button {
            border-radius: 11px;
            border: 1px solid rgba(97, 231, 255, 0.46);
            background: linear-gradient(135deg, rgba(97, 231, 255, 0.12), rgba(170, 119, 255, 0.12));
            color: #dffaff;
            transition: all 160ms ease;
        }

        [data-testid="stFileUploaderDropzone"] button:hover,
        .stButton button:hover,
        .stDownloadButton button:hover {
            border-color: var(--vet-cyan);
            color: #ffffff;
            box-shadow: 0 0 20px rgba(97, 231, 255, 0.17);
        }

        [data-testid="stImage"] img {
            border: 1px solid var(--vet-line);
            border-radius: 16px;
            box-shadow: 0 18px 38px rgba(0, 0, 0, 0.24);
        }

        [data-testid="stImage"] p {
            color: var(--vet-muted);
            font-size: 0.78rem;
        }

        [data-testid="stMetric"] {
            border: 1px solid var(--vet-line);
            border-radius: 15px;
            background: linear-gradient(145deg, rgba(14, 31, 47, 0.92), rgba(8, 18, 31, 0.94));
            padding: 0.9rem 1rem;
            box-shadow: inset 0 1px 0 rgba(255,255,255,.025);
        }

        [data-testid="stMetricLabel"] { color: var(--vet-muted); }
        [data-testid="stMetricValue"] {
            color: var(--vet-cyan);
        }

        [data-testid="stAlert"] {
            border-radius: 14px;
            border: 1px solid var(--vet-line);
            background: rgba(11, 25, 40, 0.92);
            color: var(--vet-ink);
        }

        hr { border-color: rgba(116, 168, 190, 0.18); }
        .stMarkdown, .stMarkdown p { color: var(--vet-ink); }
        .stMarkdown .hero p,
        .stMarkdown p.section-copy {
            color: var(--vet-muted);
        }

        @media (max-width: 900px) {
            .main .block-container {
                padding: 1.25rem 1rem 3rem;
            }

            .hero-grid,
            .metric-grid {
                grid-template-columns: 1fr;
            }

            .signal-panel { min-height: auto; }
            .section-heading { align-items: flex-start; flex-direction: column; }
            .hero::after { display: none; }
        }

        @media (max-width: 560px) {
            .hero { border-radius: 19px; padding: 1.3rem; }
            .hero h1 { font-size: 2.25rem; }
            .hero-actions { gap: 0.45rem; }
            .hero-chip { font-size: 0.7rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">VI</div>
            <div class="brand-text">
                <strong>Vet-IA</strong>
                <span>Triagem leucocitária</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("PLATAFORMA ACADÊMICA · HEMATOLOGIA")
    st.divider()
    st.markdown("### Parâmetros do modelo")
    conf_threshold = st.slider("Confiança mínima", 0.0, 1.0, 0.30, 0.05)
    st.caption(
        "Valores menores aumentam a sensibilidade. Valores maiores priorizam detecções mais confiáveis."
    )
    st.markdown(
        """
        <div class="creator">
            Criado por<br>
            <strong>Luan Carlos Verteiro Pereira</strong><br>
            Universidade São Judas
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <section class="hero">
        <div class="hero-grid">
            <div>
                <div class="brand-lockup">
                    <div class="brand-mark">VI</div>
                    <div class="brand-text">
                        <strong>Vet-IA</strong>
                        <span>Análise microscópica assistida</span>
                    </div>
                </div>
                <div class="hero-label">● Sistema experimental · YOLO26</div>
                <h1>Classificação inteligente de <em>leucócitos</em></h1>
                <p>
                    Detecção assistida por visão computacional para identificar e contar basófilos,
                    eosinófilos, linfócitos, monócitos e neutrófilos em imagens microscópicas.
                </p>
                <div class="hero-actions">
                    <span class="hero-chip">YOLO26m</span>
                    <span class="hero-chip">5 classes celulares</span>
                    <span class="hero-chip">Hematologia veterinária</span>
                </div>
            </div>
            <div class="signal-panel">
                <div class="signal-panel-header">
                    <strong>Pipeline de análise</strong>
                    <span class="signal-status">● pronto</span>
                </div>
                <div class="signal-list">
                    <div class="signal-item">
                        <span>01 · Entrada</span>
                        <b>Imagem microscópica</b>
                    </div>
                    <div class="signal-item">
                        <span>02 · Inferência</span>
                        <b>YOLO26m · detecção</b>
                    </div>
                    <div class="signal-item">
                        <span>03 · Saída</span>
                        <b>5 classes + contagens</b>
                    </div>
                </div>
                <div class="signal-meta">
                    <span>Hematologia vet.</span>
                    <span>Modo experimental</span>
                </div>
            </div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="metric-grid">
        <div class="metric-card">
            <strong>◈ Detecção multiclasse</strong>
            <span>Identifica cinco tipos de leucócitos em microfotografias hematológicas.</span>
        </div>
        <div class="metric-card">
            <strong>⌁ Cinco classes celulares</strong>
            <span>Basófilos, eosinófilos, linfócitos, monócitos e neutrófilos.</span>
        </div>
        <div class="metric-card">
            <strong>↗ Relatório por classe</strong>
            <span>Contagens completas, inclusive classes sem detecções, exportadas em CSV.</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="research-note">
        <strong>Uso experimental:</strong> o Vet-IA é uma ferramenta acadêmica de apoio visual.
        As detecções devem ser revisadas por profissional habilitado e não substituem a avaliação microscópica.
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "best.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Arquivo de pesos não encontrado: {model_path.name}")
    return YOLO(str(model_path))


def render_detections(image, result, class_names):
    """Draw YOLO boxes and labels directly on an RGB copy of the uploaded image."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return annotated

    palette = {
        "basofilo": "#42d9f5",
        "eosinofilo": "#f15bc5",
        "linfocito": "#aa77ff",
        "monocito": "#ffbd59",
        "neutrofilo": "#65f2c0",
    }
    display_names = {
        "basofilo": "Basófilo",
        "eosinofilo": "Eosinófilo",
        "linfocito": "Linfócito",
        "monocito": "Monócito",
        "neutrofilo": "Neutrófilo",
    }
    line_width = max(2, min(6, round(min(annotated.size) / 320)))
    font_size = max(12, min(24, round(min(annotated.size) / 42)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    for detection in boxes:
        class_id = int(detection.cls.item())
        if isinstance(class_names, dict):
            raw_name = str(class_names.get(class_id, class_id))
        else:
            raw_name = str(class_names[class_id]) if class_id < len(class_names) else str(class_id)
        key = raw_name.strip().lower().replace("_", " ")
        color = palette.get(key, "#61e7ff")
        label = f"{display_names.get(key, raw_name.title())} {float(detection.conf.item()):.2f}"
        x1, y1, x2, y2 = [int(round(value)) for value in detection.xyxy[0].tolist()]
        x1 = max(0, min(x1, annotated.width - 1))
        x2 = max(0, min(x2, annotated.width - 1))
        y1 = max(0, min(y1, annotated.height - 1))
        y2 = max(0, min(y2, annotated.height - 1))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

        padding = max(4, line_width + 2)
        text_bounds = draw.textbbox((0, 0), label, font=font)
        label_width = text_bounds[2] - text_bounds[0] + padding * 2
        label_height = text_bounds[3] - text_bounds[1] + padding * 2
        label_x = max(0, min(x1, annotated.width - label_width))
        label_y = y1 - label_height
        if label_y < 0:
            label_y = min(annotated.height - label_height, y1 + line_width)
        draw.rounded_rectangle(
            (label_x, label_y, label_x + label_width, label_y + label_height),
            radius=4,
            fill=color,
        )
        draw.text(
            (label_x + padding, label_y + padding - text_bounds[1]),
            label,
            fill="#06111b",
            font=font,
        )

    return annotated


try:
    model = load_model()
except Exception as error:
    st.error(f"Não foi possível carregar o modelo YOLO26: {error}")
    st.stop()

st.markdown(
    """
    <div class="section-heading">
        <div>
            <div class="section-kicker">01 / Nova análise</div>
            <div class="section-title">Carregue uma amostra</div>
            <p class="section-copy">Escolha uma imagem nítida do campo microscópico para iniciar a triagem.</p>
        </div>
        <small>JPG · JPEG · PNG</small>
    </div>
    """,
    unsafe_allow_html=True,
)
file = st.file_uploader(
    "Selecione a foto do esfregaço sanguíneo",
    type=["jpg", "png", "jpeg"],
    label_visibility="collapsed",
)


if file:
    img = Image.open(file).convert("RGB")

    with st.spinner("Analisando a imagem com o modelo..."):
        results = model.predict(img, conf=conf_threshold)
        res_plotted = render_detections(img, results[0], model.names)

    st.divider()
    st.markdown(
        """
        <div class="section-heading">
            <div>
                <div class="section-kicker">02 / Inferência concluída</div>
                <div class="section-title">Resultado da análise</div>
            </div>
            <small>Revisão profissional recomendada</small>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Imagem original", use_container_width=True)
    with col2:
        st.image(
            res_plotted,
            caption=f"Imagem analisada pelo Vet-IA · {len(results[0].boxes) if results[0].boxes is not None else 0} caixas",
            use_container_width=True,
        )

    boxes = results[0].boxes
    image_area = img.width * img.height
    if boxes is not None and len(boxes) > 0:
        has_oversized_box = any(
            max(0, x2 - x1) * max(0, y2 - y1) >= image_area * 0.7
            for x1, y1, x2, y2 in boxes.xyxy.tolist()
        )
        if has_oversized_box:
            st.warning(
                "Uma detecção cobre quase todo o campo microscópico. "
                "Confira as anotações de treino: cada célula deve ter sua própria caixa."
            )
    st.markdown(
        '<div class="section-kicker">03 / Resumo da amostra</div>'
        '<div class="section-title">Relatório automático</div>',
        unsafe_allow_html=True,
    )

    detections = boxes.cls.tolist() if boxes is not None else []
    names = model.names
    class_names = list(names.values()) if isinstance(names, dict) else list(names)
    display_names = {
        "basofilo": "Basófilo",
        "eosinofilo": "Eosinófilo",
        "linfocito": "Linfócito",
        "monocito": "Monócito",
        "neutrofilo": "Neutrófilo",
    }
    class_styles = {
        "basofilo": "basofilo",
        "eosinofilo": "eosinofilo",
        "linfocito": "linfocito",
        "monocito": "monocito",
        "neutrofilo": "neutrofilo",
    }

    def format_class_name(name):
        key = name.strip().lower().replace("_", " ")
        return display_names.get(key, key.title())

    counts = {name: 0 for name in class_names}
    for class_idx in detections:
        name = names[int(class_idx)]
        counts[name] = counts.get(name, 0) + 1

    for name in class_names:
        class_key = name.strip().lower().replace("_", " ")
        class_style = class_styles.get(class_key, "")
        st.markdown(
            f'<span class="result-pill {class_style}">{format_class_name(name)}: {counts.get(name, 0)}</span>',
            unsafe_allow_html=True,
        )

    total_cells = len(detections)
    classes_present = [name for name in class_names if counts.get(name, 0) > 0]
    if total_cells == 0:
        st.warning("Nenhuma célula detectada. Tente reduzir a confiança mínima na barra lateral.")

    dominant_class = "—"
    if classes_present:
        max_count = max(counts[name] for name in classes_present)
        leaders = [name for name in classes_present if counts[name] == max_count]
        dominant_class = format_class_name(leaders[0]) if len(leaders) == 1 else "Empate"

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Total de células", total_cells)
    metric_col2.metric("Classes detectadas", f"{len(classes_present)} / {len(class_names)}")
    metric_col3.metric("Classe predominante", dominant_class)

    csv_rows = ["classe,quantidade"]
    for name in class_names:
        csv_rows.append(f"{format_class_name(name)},{counts.get(name, 0)}")
    csv_rows.append(f"total_celulas,{total_cells}")
    csv_rows.append(f"classes_com_deteccao,{len(classes_present)}")

    st.download_button(
        "Baixar resumo em CSV",
        data="\n".join(csv_rows),
        file_name="resultado-vet-ia.csv",
        mime="text/csv",
    )

    st.caption(
        "As contagens são experimentais e precisam ser conferidas por avaliação microscópica profissional."
    )

else:
    st.info("Envie uma imagem para iniciar a análise.")
