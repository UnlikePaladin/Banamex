"""Histórico (avanzado): tasa observada de un CSV histórico contra la predicha por el modelo."""

import pandas as pd
import streamlit as st

from app.client import ApiError
from app.ui import get_client, page_header, show_findings

page_header("Histórico: observado contra estimado",
            "Para analistas. Sube un CSV con el esquema del diccionario de datos y compara la tasa de atraso que "
            "realmente ocurrió en las cohortes maduras con la que estima el modelo.",
            ["Sube un extracto del histórico (hasta 50 MB)", "Pulsa «Validar y comparar»"])
client = get_client()
uploaded = st.file_uploader("CSV histórico", type=["csv"], key="hist")
if uploaded is not None and st.button("Validar y comparar", type="primary"):
    try:
        result = client.historico(uploaded.getvalue())
    except ApiError as exc:
        st.error(str(exc))
        st.stop()
    st.write(result["validacion"]["resumen"])
    show_findings(result["validacion"]["hallazgos"])
    if result.get("aviso"):
        st.warning(result["aviso"])
    if result["filas"]:
        ratio = result["razon_observado_predicho"]
        st.metric("Observado entre estimado", f"{ratio:.3f}" if ratio else "—",
                  help="1.000 significa que el modelo acierta en promedio; arriba de 1 subestima, abajo sobreestima.")
        st.dataframe(pd.DataFrame(result["filas"]), hide_index=True, use_container_width=True)
