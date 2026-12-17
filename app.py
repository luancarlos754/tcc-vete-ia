import streamlit as st
import pandas as pd
from ultralytics import YOLO
from PIL import Image

# =========================================================
# 1. CONFIGURAÇÃO DA PÁGINA STREAMLIT
# =========================================================
st.set_page_config(
    page_title="Vet-IA | Triagem Leucocitária",
    page_icon="🔬",
    layout="wide"
)

# =========================================================
# 2. CSS FUTURISTA & DESIGN (ESTILIZAÇÃO)
# =========================================================
CYBERPUNK_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Inter:wght@300;400;600;700&display=swap');

    /* Fundo Principal da Aplicação */
    .stApp {
        background-color: #070A13 !important;
        color: #E2E8F0;
        font-family: 'Inter', sans-serif;
    }

    /* Ocultar elementos nativos */
    #MainMenu, footer, header {
        visibility: hidden;
    }

    /* Barra Lateral */
    [data-testid="stSidebar"] {
        background-color: #0B0F19 !important;
        border-right: 1px solid rgba(0, 240, 255, 0.2);
    }

    /* Cabeçalho Neon (Hero Section) */
    .cyber-hero {
        background: radial-gradient(circle at top left, rgba(0, 240, 255, 0.15), transparent 40%),
                    linear-gradient(135deg, #0B0F19 0%, #111827 100%);
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid rgba(0, 240, 255, 0.3);
        box-shadow: 0 0 25px rgba(0, 240, 255, 0.15);
        margin-bottom: 1.5rem;
    }

    .cyber-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 2.2rem;
        font-weight: 900;
        letter-spacing: 2px;
        background: linear-gradient(90deg, #00F0FF, #FF007A);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }

    .cyber-subtitle {
        font-family: 'Orbitron', sans-serif;
        font-size: 0.85rem;
        letter-spacing: 2px;
        color: #00F0FF;
        text-transform: uppercase;
    }

    /* Badges Informativas */
    .badge {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: 'Orbitron', sans-serif;
        margin-right: 0.5rem;
        margin-top: 0.8rem;
    }

    .badge-yolo { background: rgba(0, 240, 255, 0.15); color: #00F0FF; border: 1px solid #00F0FF; }
    .badge-nms { background: rgba(255, 0, 122, 0.15); color: #FF007A; border: 1px solid #FF007A; }
    .badge-vet { background: rgba(157, 78, 221, 0.15); color: #9D4EDD; border: 1px solid #9D4EDD; }

    /* Ajuste visual das métricas */
    [data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif !important;
        color: #00F0FF !important;
    }
</style>
"""

st.markdown(CYBERPUNK_CSS, unsafe_allow_html=True)

# =========================================================
# 3. BARRA LATERAL (SIDEBAR)
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <h2 style='font-family: Orbitron; color: #00F0FF; font-size: 1.4rem;'>
            🔬 VET-IA
        </h2>
        <div style='color: #94A3B8; font-size: 0.85rem; margin-bottom: 1rem;'>
            Triagem Leucocitária
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.caption("Projeto acadêmico em Medicina Veterinária")
    st.caption("Criado por Luan Carlos Verteiro Pereira")
    st.caption("Universidade São Judas")
    
    st.divider()
    
    st.markdown("### Configurações")
    conf_threshold = st.slider(
        "Confiança mínima",
        min_value=0.0,
        max_value=1.0,
        value=0.30,
        step=0.05
    )
    st.caption(
        "Valores menores aumentam a sensibilidade. "
        "Valores maiores priorizam detecções mais confiáveis."
    )

# =========================================================
# 4. CABEÇALHO PRINCIPAL (HERO SECTION)
# =========================================================
st.markdown(
    """
    <div class="cyber-hero">
        <div class="cyber-title">
            Vet-IA • Análise Microscópica Assistida
        </div>
        <div class="cyber-subtitle">
            PROTÓTIPO DE INTELIGÊNCIA ARTIFICIAL • TRIAGEM MORFOLÓGICA DE NEUTRÓFILOS
        </div>
        <p style="color: #94A3B8; font-size: 0.9rem; margin-top: 0.8rem;">
            Uma interface premium para demonstrar detecção, classificação e contagem de 
            neutrófilos segmentados e bastonetes em microfotografias de esfregaços sanguíneos.
        </p>
        <div>
            <span class="badge badge-yolo">YOLO MODEL</span>
            <span class="badge badge-nms">DESVIO À ESQUERDA</span>
            <span class="badge badge-vet">HEMATOLOGIA VETERINÁRIA</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# =========================================================
# 5. CARREGAMENTO DO MODELO YOLO
# =========================================================
@st.cache_resource
def load_model():
    return YOLO("best.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"Erro ao carregar o modelo YOLO ('best.pt'): {e}")
    model = None

# =========================================================
# 6. UPLOAD E ENTRADA DA IMAGEM
# =========================================================
st.markdown("### 📤 Enviar Microfotografia")
st.caption("Use uma foto nítida do campo microscópico para obter marcações mais consistentes.")

file = st.file_uploader(
    "Selecione a foto do esfregaço sanguíneo",
    type=["jpg", "png", "jpeg"],
    label_visibility="collapsed"
)

# =========================================================
# 7. EXECUÇÃO E EXIBIÇÃO DA ANÁLISE
# =========================================================
if file:
    img = Image.open(file).convert("RGB")
    
    with st.spinner("Analisando a imagem com o modelo..."):
        if model is not None:
            results = model.predict(img, conf=conf_threshold)
            if len(results) > 0:
                first_result = results
                res_plotted = first_result.plot()
            else:
                first_result = None
                res_plotted = img
        else:
            results = []
            first_result = None
            res_plotted = img

    st.divider()
    st.markdown("### ⚡ Resultado da Análise")
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Imagem original", use_container_width=True)
    with col2:
        st.image(res_plotted, caption="Imagem analisada pelo Vet-IA", use_container_width=True)

    st.markdown("### 📊 Relatório Automático")

    if model is not None and first_result is not None and len(first_result.boxes) > 0:
        detections = first_result.boxes.cls.tolist()
        names = model.names
        
        counts = {}
        for class_idx in sorted(set(detections)):
            name = names[int(class_idx)]
            quantity = detections.count(class_idx)
            counts[name] = quantity
            st.markdown(
                f"<div style='color: #00F0FF; font-weight: 600; margin-bottom: 0.3rem;'>"
                f"• {name}: <b>{quantity}</b> encontrada(s)"
                f"</div>",
                unsafe_allow_html=True
            )
        
        total_cells = len(detections)
        band_count = sum(qty for name, qty in counts.items() if "baston" in name.lower())
        segmented_count = sum(qty for name, qty in counts.items() if "segment" in name.lower())
        band_ratio = (band_count / total_cells) * 100 if total_cells else 0

        st.markdown("<br>", unsafe_allow_html=True)
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Total detectado", total_cells)
        metric_col2.metric("Bastonetes", band_count)
        metric_col3.metric("Bastonetes (%)", f"{band_ratio:.1f}%")

        csv_rows = ["classe,quantidade"]
        for name, quantity in counts.items():
            csv_rows.append(f"{name},{quantity}")
        csv_rows.append(f"total,{total_cells}")
        csv_rows.append(f"segmentados,{segmented_count}")
        csv_rows.append(f"proporcao_bastonetes,{band_ratio:.1f}%")

        report_text = "\n".join(csv_rows)

        col_dl, col_cp = st.columns(2)
        with col_dl:
            st.download_button(
                "📥 Baixar resumo em CSV",
                data=report_text,
                file_name="resultado-vet-ia.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_cp:
            st.caption("📋 Copiar resumo em texto:")
            st.code(report_text, language="text")

        st.caption(
            "A proporção de bastonetes é um indicador experimental e deve ser conferida "
            "por avaliação microscópica profissional."
        )
    else:
        st.warning("Nenhuma célula detectada. Tente reduzir a confiança mínima na barra lateral.")
else:
    st.info("Envie uma imagem para iniciar a análise.")

# =========================================================
# 8. RODAPÉ DE ISENÇÃO ACADÊMICO
# =========================================================
st.caption(
    "Uso experimental: o Vet-IA é uma ferramenta acadêmica de apoio visual. "
    "A interpretação final deve ser realizada por profissional habilitado."
)
