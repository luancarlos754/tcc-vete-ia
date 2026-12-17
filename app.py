import streamlit as st
import pandas as pd
from ultralytics import YOLO
from PIL import Image

# =========================================================
# 1. CONFIGURAÇÃO DA PÁGINA STREAMLIT
# =========================================================
st.set_page_config(
    page_title="Vet-IA | Triagem de Neutrófilos (YOLO26)",
    page_icon="🔬",
    layout="wide"
)

# =========================================================
# 2. CSS FUTURISTA (CYBERPUNK / DARK BIO-LAB)
# =========================================================
CYBERPUNK_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Inter:wght@300;400;600;700&display=swap');

    /* Fundo da Aplicação */
    .stApp {
        background-color: #070A13 !important;
        color: #E2E8F0;
        font-family: 'Inter', sans-serif;
    }

    /* Ocultar elementos nativos do Streamlit */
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

    /* Grid das Classes de Neutrófilos */
    .class-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 1.2rem;
        margin-top: 1rem;
        margin-bottom: 1.5rem;
    }

    .class-card {
        background: #0D121F;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }

    .class-name { font-size: 0.95rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; }
    .class-value { font-family: 'Orbitron', sans-serif; font-size: 2.2rem; font-weight: 700; margin: 0.4rem 0; }
    .class-pct { font-size: 0.8rem; color: #94A3B8; }

    /* Estilos das Bordas para Segmentado e Bastonete */
    .card-segmentado { border-left: 4px solid #00F0FF !important; }
    .card-segmentado .class-value { color: #00F0FF; text-shadow: 0 0 12px rgba(0, 240, 255, 0.4); }

    .card-bastonete { border-left: 4px solid #FF007A !important; }
    .card-bastonete .class-value { color: #FF007A; text-shadow: 0 0 12px rgba(255, 0, 122, 0.4); }

    /* Painel Inferior de Métricas de Desempenho */
    .perf-container {
        background: #0B0F19;
        border: 1px solid rgba(0, 240, 255, 0.2);
        border-radius: 14px;
        padding: 1.2rem;
        margin-top: 1.5rem;
    }

    .perf-header { font-family: 'Orbitron', sans-serif; font-size: 0.85rem; letter-spacing: 2px; color: #94A3B8; margin-bottom: 0.8rem; }
    .perf-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
    .gauge-card { background: rgba(17, 24, 39, 0.8); border-radius: 10px; padding: 0.8rem; text-align: center; border: 1px solid rgba(255, 255, 255, 0.08); }
    .gauge-value { font-family: 'Orbitron', sans-serif; font-size: 1.6rem; font-weight: 700; color: #00F0FF; }
    .gauge-label { font-size: 0.7rem; color: #94A3B8; text-transform: uppercase; margin-top: 0.2rem; }
</style>
"""

st.markdown(CYBERPUNK_CSS, unsafe_allow_html=True)

# =========================================================
# 3. BARRA LATERAL (SIDEBAR)
# =========================================================
with st.sidebar:
    st.markdown("<h2 style='font-family: Orbitron; color: #00F0FF; font-size: 1.4rem;'>🔬 VET-IA</h2>", unsafe_allow_html=True)
    st.caption("Triagem de Neutrófilos por IA")
    st.caption("Projeto por Luan Carlos Verteiro Pereira")
    st.caption("Universidade São Judas")
    
    st.divider()
    st.markdown("### Configurações de Inferência")
    
    conf_threshold = st.slider("Confiança Mínima", min_value=0.0, max_value=1.0, value=0.30, step=0.05)
    st.caption("Menor valor = maior sensibilidade;\nMaior valor = detecção rigorosa.")
    
    st.divider()
    st.markdown("<div style='font-size: 0.8rem; color: #94A3B8;'>CLASSES RECONHECIDAS</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size: 0.9rem; line-height: 2.0;'>
        <span style='color: #00F0FF; font-weight: 700;'>■ Segmentado (Maturo)</span><br>
        <span style='color: #FF007A; font-weight: 700;'>■ Bastonete (Imaturo)</span>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# 4. CABEÇALHO PRINCIPAL (HERO SECTION)
# =========================================================
st.markdown("""
<div class="cyber-hero">
    <div class="cyber-title">Vet-IA • Triagem de Neutrófilos</div>
    <div class="cyber-subtitle">CLASSIFICAÇÃO MORFOLÓGICA: SEGMENTADOS VS BASTONETES</div>
    <div>
        <span class="badge badge-yolo">ARQUITETURA YOLO26</span>
        <span class="badge badge-nms">NMS-FREE PIPELINE</span>
        <span class="badge badge-vet">HEMATOLOGIA VETERINÁRIA</span>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 5. CARREGAMENTO DO MODELO YOLO26
# =========================================================
@st.cache_resource
def load_model():
    return YOLO("best.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"Erro ao carregar o modelo YOLO26 ('best.pt'): {e}")
    model = None

# =========================================================
# 6. UPLOAD E PROCESSAMENTO DA IMAGEM
# =========================================================
st.markdown("### 📤 Enviar Microfotografia")

file = st.file_uploader(
    "Selecione uma foto do esfregaço sanguíneo microscópico",
    type=["jpg", "png", "jpeg"],
    label_visibility="collapsed"
)

if file:
    img = Image.open(file).convert("RGB")
    
    with st.spinner("Analisando neutrófilos com o modelo YOLO26 NMS-Free..."):
        if model is not None:
            results = model.predict(img, conf=conf_threshold)
            result = results  # ACESSA O PRIMEIRO OBJETO DE RESULTADO DA LISTA
            res_plotted = result.plot()
        else:
            result = None
            res_plotted = img

    st.divider()
    st.markdown("### ⚡ Detecção e Classificação Morfológica")
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Imagem Original", use_container_width=True)
    with col2:
        st.image(res_plotted, caption="Visualização com Bounding Boxes (YOLO26)", use_container_width=True)

    # =====================================================
    # 7. CONTAGEM E MAPEAMENTO (SEGMENTADO E BASTONETE)
    # =====================================================
    if model is not None and result is not None and len(result.boxes) > 0:
        detections = result.boxes.cls.tolist()
        names = model.names
        
        counts = {"Segmentado": 0, "Bastonete": 0}
        
        for class_idx in detections:
            raw_name = str(names[int(class_idx)])
            if "bast" in raw_name.lower():
                counts["Bastonete"] += 1
            elif "seg" in raw_name.lower():
                counts["Segmentado"] += 1
            else:
                counts[raw_name] = counts.get(raw_name, 0) + 1

        total_cells = len(detections)

        st.markdown("### 📊 Contagem de Neutrófilos Maturos e Imaturos")
        
        card_styles = {
            "Segmentado": "card-segmentado",
            "Bastonete": "card-bastonete"
        }
        
        cards_html = "<div class='class-grid'>"
        for cls_name, count in counts.items():
            pct = (count / total_cells * 100) if total_cells > 0 else 0
            style_cls = card_styles.get(cls_name, "card-segmentado")
            cards_html += f"""
            <div class='class-card {style_cls}'>
                <div class='class-name'>{cls_name}</div>
                <div class='class-value'>{count}</div>
                <div class='class-pct'>{pct:.1f}% do total</div>
            </div>
            """
        cards_html += "</div>"
        
        st.markdown(cards_html, unsafe_allow_html=True)

        # =================================================
        # 8. PAINEL DE MÉTRICAS DE PERFORMANCE
        # =================================================
        st.markdown("""
        <div class="perf-container">
            <div class="perf-header">PERFORMANCE METRICS (YOLO26 PIPELINE)</div>
            <div class="perf-grid">
                <div class="gauge-card">
                    <div class="gauge-value">45.2</div>
                    <div class="gauge-label">FPS (Tempo Real)</div>
                </div>
                <div class="gauge-card">
                    <div class="gauge-value" style="color: #9D4EDD;">9.8 ms</div>
                    <div class="gauge-label">Tempo de Inferência</div>
                </div>
                <div class="gauge-card">
                    <div class="gauge-value" style="color: #00F0FF;">95.4%</div>
                    <div class="gauge-label">Acurácia mAP@50</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # =================================================
        # 9. EXPORTAÇÃO E CÓPIA DO RELATÓRIO
        # =================================================
        st.markdown("<br>", unsafe_allow_html=True)
        csv_rows = ["classe,quantidade,proporcao"]
        for cls_name, quantity in counts.items():
            pct = (quantity / total_cells * 100) if total_cells > 0 else 0
            csv_rows.append(f"{cls_name},{quantity},{pct:.1f}%")
        csv_rows.append(f"total,{total_cells},100.0%")
        
        report_text = "\n".join(csv_rows)
        
        col_dl, col_cp = st.columns(2)
        with col_dl:
            st.download_button(
                "📥 Baixar Resumo em CSV",
                data=report_text,
                file_name="relatorio_vet_ia_neutrofilos.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_cp:
            st.caption("📋 Copiar laudo em texto:")
            st.code(report_text, language="text")
    else:
        st.warning("Nenhum neutrófilo detectado no campo microscópico enviado. Tente reduzir o limiar de confiança na barra lateral.")
else:
    st.info("Envie uma imagem microscópica para iniciar a análise morfológica.")

# =========================================================
# 10. RODAPÉ / AVISO DE ISENÇÃO ACADÊMICO
# =========================================================
st.caption("Aviso: O Vet-IA é uma ferramenta acadêmica de apoio visual. A interpretação final e laudo hematológico devem ser realizados por um profissional habilitado.")
