"""Ayuda y glosario: términos, cómo leer cada gráfica y qué no hace la herramienta."""

import streamlit as st

from app.glossary import GLOSARIO
from app.ui import page_header

page_header("Ayuda y glosario", "Qué significa cada término, cómo leer las gráficas y qué no hace la herramienta.")
st.markdown("#### Términos")
for term, text in GLOSARIO.items():
    st.markdown(f"**{term}.** {text}")
st.markdown("#### Cómo leer las gráficas")
st.markdown(
    "- **Termómetro de riesgo.** La barra tiene cuatro zonas (Bajo, Medio, Alto, Crítico) con sus límites en "
    "atrasos de cada 100 cuentas. La línea negra es el perfil.\n"
    "- **Factores.** Barras a la derecha: características que el modelo asocia con más atrasos. A la izquierda: con "
    "menos. El largo indica cuánto pesan, no son puntos porcentuales.\n"
    "- **Diferencia entre estrategias.** El círculo es la diferencia y la barra, el rango probable. Si la barra no "
    "cruza la línea del centro (0), la diferencia es clara.")
st.markdown("#### Lo que no hace")
st.markdown("- No aprueba ni rechaza créditos; un riesgo Crítico solo pide revisión.\n"
            "- No predice clientes individuales: trabaja con perfiles.\n"
            "- No afirma causas: describe cómo usa el modelo cada característica.\n"
            "- No envía datos fuera de esta computadora.")
