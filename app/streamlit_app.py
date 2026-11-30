"""Interfaz de Streamlit: navegación por páginas (app/views/) para personal sin formación técnica.

Páginas:
    Inicio · Evaluar un perfil · Evaluar un lote · Comparar estrategias · Preguntar al asistente ·
    Ayuda y glosario · Histórico (avanzado).

Cómo correrla (desde la raíz del repo, con la API ya levantada):
    python scripts/04_app_api/run_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.ui import CSS, get_client, init_state, system_status  # noqa: E402


def sidebar_status() -> None:
    """Pie de la barra lateral: qué datos y modelos se usan y si el asistente está disponible."""
    status = system_status(get_client())
    if "error" in status:
        st.sidebar.error("La API no responde. Levántala con scripts/04_app_api/run_api.py.")
        return
    modelos = status.get("modelos_publicados") or {}
    ollama = status.get("ollama", {})
    datos = "simulados" if status.get("simulado") else "reales"
    asistente = "disponible" if ollama.get("modelo_descargado") else "solo con plantillas (falta el modelo)"
    st.sidebar.caption(f"Datos {datos} · modelo de línea {modelos.get('s1') or '—'} · modelo de riesgo "
                       f"{modelos.get('s3') or '—'} · asistente {asistente}.")
    st.sidebar.caption("Apoyo al análisis: no aprueba ni rechaza créditos.")


st.set_page_config(page_title="Riesgo de tarjetas", page_icon="💳", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
init_state()
pages = {
    "": [st.Page("views/inicio.py", title="Inicio", icon="🏠", default=True)],
    "Evaluar": [st.Page("views/perfil.py", title="Un perfil", icon="🧮"),
                st.Page("views/lote.py", title="Un lote (CSV)", icon="📄")],
    "Analizar": [st.Page("views/estrategias.py", title="Comparar estrategias", icon="⚖️"),
                 st.Page("views/asistente.py", title="Preguntar al asistente", icon="💬")],
    "Ayuda": [st.Page("views/ayuda.py", title="Glosario y guía", icon="📘"),
              st.Page("views/historico.py", title="Histórico (avanzado)", icon="🗂️")],
}
navigation = st.navigation(pages, position="sidebar")
sidebar_status()
navigation.run()
