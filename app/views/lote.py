"""Evaluar un lote: subir un CSV, revisar el resumen y exportar."""

import pandas as pd
import streamlit as st

from app import charts
from app.client import ApiError
from app.glossary import CONFIANZA_COLOR, GLOSARIO, RIESGO_COLOR
from app.ui import get_client, page_header, plotly_figures, profile_result, show_findings, thresholds
from src.data import profiles
from src.evidence.batches import RESULT_COLUMNS

page_header("Evaluar un lote de perfiles",
            "Sube un archivo CSV con muchos perfiles a la vez. Se valida, se calcula cada perfil y puedes exportar "
            "los resultados.",
            ["Descarga la plantilla y llénala", "Súbela (CSV UTF-8, hasta 50 MB)", "Revisa y exporta"])
client = get_client()

with st.container(border=True):
    up, actions = st.columns([3, 2], gap="large")
    uploaded = up.file_uploader("Archivo de perfiles (CSV)", type=["csv"],
                                help="Una fila por perfil. Obligatorias: estrategia, segmento_estrategia, producto, "
                                     "canal, rango_edad y rango_score. Opcionales: id_perfil, vintage y cuentas_planeadas.")
    try:
        template = client.plantilla()
    except ApiError as exc:
        template = None
        actions.error(str(exc))
    if template:
        actions.download_button("Descargar plantilla", template, file_name="plantilla_perfiles.csv", mime="text/csv",
                                use_container_width=True)
    run = actions.button("Validar y calcular", type="primary", disabled=uploaded is None, use_container_width=True)
    # Lote de ejemplo sintético (40 perfiles inventados); si no está, se usa la plantilla de un perfil.
    example = client.lote_ejemplo() or template
    sample = actions.button("Probar con un ejemplo", use_container_width=True,
                            help="Calcula un lote de ejemplo con 40 perfiles inventados, sin subir nada.")
    if example is not template:
        actions.download_button("Descargar el ejemplo", example, file_name="lote_ejemplo_sintetico.csv",
                                mime="text/csv", use_container_width=True,
                                help="Perfiles inventados para probar; no son clientes ni resultados reales.")

data = uploaded.getvalue() if (run and uploaded is not None) else example if sample else None
if data is not None:
    with st.spinner("Validando y calculando…"):
        try:
            ok, body = client.predecir_csv(data)
        except ApiError as exc:
            ok, body = None, None
            st.error(str(exc))
    if ok is False:
        st.error(body["resumen"], icon=":material/error:")
        st.markdown("Corrige estos problemas en el archivo y vuelve a subirlo. Un archivo con errores nunca se calcula.")
        show_findings(body["hallazgos"])
    elif ok:
        st.session_state.update(resultados=body["resultados"], lote_id=body["lote_id"])

rows = st.session_state.get("resultados")
if not rows:
    st.info("Todavía no hay un lote calculado. Sube un archivo o prueba con el ejemplo.", icon=":material/upload_file:")
    st.stop()

df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
evaluated = df[df["estado"] == "ok"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Perfiles", len(df))
m2.metric("Con riesgo Alto o Crítico", int(evaluated["nivel_riesgo"].isin(["Alto", "Crítico"]).sum()),
          help=GLOSARIO["Nivel de riesgo"])
m3.metric("Sin evaluación de riesgo", len(df) - len(evaluated), help=GLOSARIO["No evaluable"])
totals = df["monto_total"].dropna()
m4.metric("Crédito total esperado", f"${totals.sum():,.0f}" if len(totals) else "—", help=GLOSARIO["Monto total"])

lote_id = st.session_state["lote_id"]


@st.cache_data(show_spinner=False)
def batch_views(_client, lote_id: str):
    """Gráficas, planeador y exportaciones de la 4B/4C para un lote (una vez por lote)."""
    try:
        graficas = _client.lote_graficas(lote_id)
        if not graficas.get("disponible"):
            return None
        exports = {t: _client.lote_exportar(lote_id, t) for t in ("resultados", "supervision", "explicaciones")}
        return {"graficas": graficas["figuras"], "planeador": _client.planeador(lote_id), "exports": exports}
    except ApiError:
        return None


views = batch_views(client, lote_id)
tab_resumen, tab_tabla, tab_plan, tab_detalle = st.tabs(
    [":material/insights: Resumen", ":material/table_view: Tabla y exportar",
     ":material/tune: Planeador de colocación", ":material/person_search: Detalle de un perfil"])

with tab_resumen:
    if views:
        st.caption("¿Cómo se reparte el lote? Conteos por nivel de riesgo, confianza, estado y alerta; los perfiles con "
                   "alerta de revisión, y la tasa esperada por producto y canal.")
        plotly_figures(views["graficas"], key="lote")
    elif len(evaluated):
        st.plotly_chart(charts.risk_distribution(evaluated["nivel_riesgo"], thresholds()), use_container_width=True,
                        config={"displayModeBar": False})

with tab_tabla:
    view = df.copy()
    view["nivel_riesgo"] = view["nivel_riesgo"].fillna("No evaluable")
    view["confianza"] = view["confianza"].fillna("—")
    view["tasa_impago"] = view["tasa_impago"] * 100
    cols = ["id_perfil", "producto", "canal", "rango_edad", "tasa_impago", "nivel_riesgo", "confianza",
            "linea_promedio", "monto_total"]
    colors = {**RIESGO_COLOR, **CONFIANZA_COLOR}
    styled = view[cols].style.map(lambda v: f"color: {colors[v]}; font-weight: 600" if v in colors else "",
                                  subset=["nivel_riesgo", "confianza"])
    st.dataframe(styled, hide_index=True, use_container_width=True, height=min(38 * (len(df) + 1) + 4, 420),
                 column_config={
                     "id_perfil": "Perfil", "producto": "Producto", "canal": "Canal", "rango_edad": "Edad",
                     "tasa_impago": st.column_config.NumberColumn("Atrasos (de cada 100)", format="%.1f",
                                                                  help="Cuentas que se atrasan más de 30 días en 6 meses, de cada 100."),
                     "nivel_riesgo": "Riesgo", "confianza": "Confianza",
                     "linea_promedio": st.column_config.NumberColumn("Línea por cuenta", format="$%,.0f"),
                     "monto_total": st.column_config.NumberColumn("Crédito total", format="$%,.0f")})
    st.markdown("**Exportar**")
    e1, e2, e3, e4 = st.columns(4)
    if views:
        e1.download_button("Resultados para personas", views["exports"]["resultados"], use_container_width=True,
                           file_name=f"resultados_{lote_id}.csv", mime="text/csv",
                           help="Una fila por perfil, con nombres en español, la sugerencia de estrategia y la frase de lectura.")
        e2.download_button("Resumen de supervisión", views["exports"]["supervision"], use_container_width=True,
                           file_name=f"supervision_{lote_id}.csv", mime="text/csv",
                           help="Cuántos perfiles hay en cada nivel de riesgo, confianza, estado y alerta.")
        e3.download_button("Explicaciones", views["exports"]["explicaciones"], use_container_width=True,
                           file_name=f"explicaciones_{lote_id}.csv", mime="text/csv",
                           help="Los factores que más pesan en la línea y en la tasa de cada perfil.")
    e4.download_button("Datos completos (técnico)", df[RESULT_COLUMNS].to_csv(index=False).encode("utf-8"),
                       use_container_width=True, file_name=f"datos_{lote_id}.csv", mime="text/csv",
                       help="Todas las columnas de salida, con las versiones de modelo y de datos.")
    if views:
        st.page_link("views/reporte.py", label="Generar el reporte ejecutivo de este lote", icon=":material/summarize:")

with tab_plan:
    st.markdown("¿Qué pasa con el lote si dejo fuera los perfiles con el score más bajo de cada familia? Compara las "
                "dos mezclas en crédito, tasa esperada y cuentas por nivel de riesgo.")
    if views and views["planeador"].get("disponible"):
        for frase in views["planeador"]["frases"]:
            st.markdown(f"- {frase}")
        plotly_figures(views["planeador"]["figuras"], key="plan")
    else:
        st.info("El planeador está disponible con los modelos reales.", icon=":material/info:")

with tab_detalle:
    labels = {r["id_perfil"]: f"{r['id_perfil']}: {r['producto']} · {r['canal']} · {r['rango_edad']}" for r in rows}
    selected = st.selectbox("Perfil", list(labels), format_func=labels.get)
    row = df[df["id_perfil"] == selected].iloc[0].to_dict()
    st.session_state["perfil"] = {k: row[k] for k in profiles.PERFIL_CLAVES}
    with st.container(border=True):
        profile_result(row, key="lote")
