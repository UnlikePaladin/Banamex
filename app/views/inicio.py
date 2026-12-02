"""Inicio: qué es la herramienta, qué preguntas responde y a dónde ir."""

import streamlit as st

from app import charts
from app.ui import card, system_status, get_client, thresholds

status = system_status(get_client())
# Portada: la banda de marca con la pregunta que responde la herramienta.
st.markdown(
    "<div class='banda banda-inicio'><div class='banda-titulo'>Cuánto crédito y cuánto riesgo implica un perfil de "
    "tarjeta</div><p class='banda-texto'>Para un perfil de adquisición (estrategia, segmento, producto, canal, edad y "
    "score), la herramienta estima la línea de crédito, el riesgo de atraso a 6 meses y qué estrategia rinde mejor, y "
    "explica por qué. Es apoyo al análisis: no aprueba ni rechaza créditos.</p></div>", unsafe_allow_html=True)
if status.get("simulado"):
    st.warning("Datos simulados: las cifras son de ejemplo.", icon=":material/science:")

st.markdown("#### ¿Qué quieres hacer?")
cols = st.columns(2, gap="medium")
opciones = [
    ("views/perfil.py", "Evaluar un perfil", "Elige las características de un perfil y obtén su riesgo, su línea "
     "esperada y los factores que más pesan.", ":material/calculate:"),
    ("views/lote.py", "Evaluar un lote", "Sube un CSV con muchos perfiles, revisa el resumen y exporta los "
     "resultados.", ":material/upload_file:"),
    ("views/estrategias.py", "Comparar estrategias", "¿Con r.Reca champ o con DARIA 1.6 se atrasan menos las cuentas "
     "de un perfil?", ":material/compare_arrows:"),
    ("views/asistente.py", "Preguntar al asistente", "Haz preguntas en español; responde con cifras verificadas y "
     "gráficas.", ":material/forum:"),
]
for i, (page, title, text, icon) in enumerate(opciones):
    with card(f"inicio_{i}", cols[i % 2]):
        st.markdown(f"**{title}**")
        st.write(text)
        st.page_link(page, label=f"Ir a {title.lower()}", icon=icon)

st.markdown("#### Cómo se leen las cifras")
left, right = st.columns([1, 1], gap="large")
with left:
    st.markdown(
        "**Atrasos esperados.** «9.7 de cada 100» quiere decir que, de cada 100 cuentas con ese perfil, se espera "
        "que unas 10 se atrasen más de 30 días en sus primeros 6 meses.\n\n"
        "**Nivel de riesgo.** Compara ese número con la historia: Bajo, Medio, Alto o Crítico. Crítico solo pide "
        "revisión.\n\n"
        "**Confianza.** Cuánta historia respalda la estimación: Alta, Media o Baja.")
with right:
    thr = thresholds()
    if thr:
        st.plotly_chart(charts.risk_thermometer(thr["p80"] - 0.005, "Medio", thr, marker="Ejemplo",
                                                title="Las cuatro zonas de riesgo"), use_container_width=True,
                        config={"displayModeBar": False})
        st.caption("Ejemplo: un perfil con riesgo Medio. Los límites de cada zona salen del modelo publicado.")

modelos = status.get("modelos_publicados") or {}
if modelos:
    st.caption(f"Modelos en uso: línea {modelos.get('s1')} · riesgo {modelos.get('s3')}. Todo corre en esta "
               "computadora; ningún dato sale de ella.")
