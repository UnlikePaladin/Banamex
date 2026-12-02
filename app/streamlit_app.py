"""Interfaz de Streamlit: navegación por páginas (app/views/) para personal sin formación técnica.

Páginas:
    Inicio · Evaluar un perfil · Evaluar un lote · Reporte ejecutivo · Comparar estrategias ·
    Preguntar al asistente · Monitoreo · Ayuda y glosario · Histórico (avanzado).

Cómo correrla (desde la raíz del repo, con la API ya levantada):
    python scripts/04_app_api/run_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.ui import CSS, get_client, init_state, system_status  # noqa: E402


def footer() -> None:
    """Pie de cada página: qué datos y modelos se usan y si el asistente está disponible."""
    status = system_status(get_client())
    if "error" in status:
        st.error("La API no responde. Levántala con scripts/04_app_api/run_api.py.")
        return
    modelos = status.get("modelos_publicados") or {}
    ollama = status.get("ollama", {})
    datos = "simulados" if status.get("simulado") else "reales"
    asistente = "disponible" if ollama.get("modelo_descargado") else "solo con plantillas (falta el modelo)"
    st.markdown(f"<div class='pie'>Datos {datos} · modelo de línea {modelos.get('s1') or '—'} · modelo de riesgo "
                f"{modelos.get('s3') or '—'} · asistente {asistente}. Apoyo al análisis: no aprueba ni rechaza "
                "créditos. Todo corre en esta computadora.</div>", unsafe_allow_html=True)


st.set_page_config(page_title="Riesgo de tarjetas", page_icon=":material/credit_card:", layout="wide")
st.html(CSS)  # st.html y no st.markdown: el CSS nunca se interpreta como texto
st.logo(str(Path(__file__).parent / "assets" / "marca.svg"), size="large")
init_state()
# Enlaces directos (sin menús desplegables): un clic lleva a cada página.
pages = [
    st.Page("views/inicio.py", title="Inicio", icon=":material/home:", default=True),
    st.Page("views/perfil.py", title="Perfil", icon=":material/calculate:"),
    st.Page("views/lote.py", title="Lote", icon=":material/upload_file:"),
    st.Page("views/reporte.py", title="Reporte", icon=":material/summarize:"),
    st.Page("views/estrategias.py", title="Estrategias", icon=":material/compare_arrows:"),
    st.Page("views/asistente.py", title="Asistente", icon=":material/forum:"),
    st.Page("views/monitoreo.py", title="Monitoreo", icon=":material/monitor_heart:"),
    st.Page("views/ayuda.py", title="Ayuda", icon=":material/menu_book:"),
    st.Page("views/historico.py", title="Histórico", icon=":material/history:"),
]
# Barra de navegación fija arriba: siempre visible, también en pantallas angostas.
navigation = st.navigation(pages, position="top")
navigation.run()
footer()
