"""Interfaz de Streamlit (tareas 4.4 y 4.5): carga de CSV, tablero, gráficas, comparador de
estrategias, asistente y exportación a CSV.

Para quién: personal del banco sin formación técnica. La vista simple es la predeterminada;
la avanzada (barra lateral) agrega todas las columnas, la explicación SHAP detallada y la
comparación con datos históricos.

Cómo correrla (desde la raíz del repo, con la API ya levantada):
    python scripts/04_app_api/run_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Any, Dict  # noqa: E402

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.client import ApiClient, ApiError  # noqa: E402
from app.glossary import (AVISO_APOYO, AVISO_SIMULADO, CONFIANZA_ICONO, GLOSARIO, RIESGO_COLOR,  # noqa: E402
                          RIESGO_ICONO)
from src.assistant.intent import EJEMPLOS  # noqa: E402
from src.data import profiles  # noqa: E402
from src.evidence.batches import RESULT_COLUMNS  # noqa: E402

NIVELES = ["Bajo", "Medio", "Alto", "Crítico"]


# ===== 1. Estado de la sesión y cliente =====
@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient()


def init_state() -> None:
    defaults = {"resultados": None, "lote_id": None, "validacion": None, "perfil": None,
                "chat": [], "simulado": False, "pregunta_pendiente": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def results_frame() -> pd.DataFrame:
    return pd.DataFrame(st.session_state["resultados"] or [], columns=RESULT_COLUMNS)


# ===== 2. Barra lateral =====
def sidebar(client: ApiClient) -> bool:
    st.sidebar.header("Opciones")
    advanced = st.sidebar.toggle("Vista avanzada", value=False, key="vista_avanzada",
                                 help="Muestra todas las columnas, la explicación detallada y la comparación histórica.")
    st.sidebar.subheader("Estado del sistema")
    try:
        status = client.estado()
        st.sidebar.write(f"API: ✅ en línea · predicción **{status['prediction_mode']}** · evidencia **{status['evidence_mode']}**")
        ollama = status["ollama"]
        icon = "✅" if ollama["modelo_descargado"] else "⚠️"
        st.sidebar.write(f"Asistente ({ollama['modelo']}): {icon} {ollama['servidor']}"
                         + ("" if ollama["modelo_descargado"] else " · sin modelo: responderá con plantillas"))
        st.session_state["simulado"] = status["simulado"]
    except ApiError as exc:
        st.sidebar.error(str(exc))
    with st.sidebar.expander("Glosario"):
        for term, text in GLOSARIO.items():
            st.markdown(f"**{term}:** {text}")
    return advanced


# ===== 3. Carga de CSV =====
def tab_upload(client: ApiClient) -> None:
    st.subheader("1. Carga tus perfiles")
    st.write("Sube un archivo CSV (UTF-8, hasta 50 MB) con una fila por perfil. "
             "Descarga la plantilla para ver las columnas.")
    try:
        st.download_button("Descargar plantilla CSV", client.plantilla(), file_name="plantilla_perfiles.csv",
                           mime="text/csv", help="Columnas obligatorias: estrategia, segmento_estrategia, producto, "
                                                 "canal, rango_edad y rango_score. Opcionales: id_perfil, vintage y cuentas_planeadas.")
    except ApiError as exc:
        st.error(str(exc))
        return
    uploaded = st.file_uploader("Archivo de perfiles (CSV)", type=["csv"])
    col1, col2 = st.columns(2)
    run = col1.button("Validar y calcular", type="primary", disabled=uploaded is None)
    sample = col2.button("Probar con el perfil de ejemplo", help="Usa la plantilla como archivo de prueba.")
    data = uploaded.getvalue() if (run and uploaded is not None) else client.plantilla() if sample else None
    if data is None:
        return
    with st.spinner("Validando y calculando…"):
        try:
            ok, body = client.predecir_csv(data)
        except ApiError as exc:
            st.error(str(exc))
            return
    if not ok:
        st.session_state["validacion"] = body
        st.error(body["resumen"])
        show_findings(body["hallazgos"])
        return
    st.session_state.update(resultados=body["resultados"], lote_id=body["lote_id"], validacion=None,
                            perfil=None, simulado=body["simulado"] or st.session_state["simulado"])
    st.success(f"Listo: {body['resumen']['perfiles_totales']} perfiles calculados. Abre la pestaña «Resultados».")


def show_findings(findings: list) -> None:
    if not findings:
        return
    df = pd.DataFrame(findings).rename(columns={"que_fallo": "Qué falló", "que_hacer": "Qué hacer", "fila": "Fila",
                                                "columna": "Columna", "severidad": "Severidad", "regla": "Regla"})
    st.dataframe(df[["Severidad", "Fila", "Columna", "Qué falló", "Qué hacer"]], hide_index=True, use_container_width=True)


# ===== 4. Resultados =====
def risk_chart(df: pd.DataFrame) -> go.Figure:
    counts = df["nivel_riesgo"].value_counts().reindex(NIVELES, fill_value=0)
    fig = go.Figure(go.Bar(x=[RIESGO_ICONO[n] for n in NIVELES], y=counts.values, text=counts.values,
                           marker_color=[RIESGO_COLOR[n] for n in NIVELES]))
    fig.update_layout(title="Perfiles por nivel de riesgo", yaxis_title="Perfiles", height=320, margin=dict(t=50, b=20))
    return fig


def rate_chart(df: pd.DataFrame) -> go.Figure:
    data = df.dropna(subset=["tasa_impago"])
    fig = go.Figure(go.Bar(x=data["id_perfil"], y=data["tasa_impago"] * 100,
                           marker_color=[RIESGO_COLOR.get(n, "#888") for n in data["nivel_riesgo"]],
                           text=[f"{v * 100:.1f}%" for v in data["tasa_impago"]]))
    fig.update_layout(title="Tasa de impago esperada a 6 meses por perfil (%)", yaxis_title="%", height=320,
                      margin=dict(t=50, b=20))
    return fig


def display_table(df: pd.DataFrame, advanced: bool) -> pd.DataFrame:
    """Tabla para mostrar: niveles con color y texto, tasas en %, nombres en español."""
    view = df.copy()
    view["nivel_riesgo"] = view["nivel_riesgo"].map(RIESGO_ICONO).fillna("⚪ No evaluable")
    view["confianza"] = view["confianza"].map(CONFIANZA_ICONO).fillna("—")
    view["tasa_impago"] = view["tasa_impago"] * 100
    simple = ["id_perfil", "producto", "canal", "rango_edad", "linea_promedio", "monto_total", "tasa_impago",
              "nivel_riesgo", "confianza", "estrategia_sugerida", "frase_lectura"]
    return view if advanced else view[simple]


COLUMN_CONFIG = {
    "id_perfil": st.column_config.TextColumn("Perfil"),
    "linea_promedio": st.column_config.NumberColumn("Línea promedio ($)", format="%,.0f", help=GLOSARIO["Línea promedio"]),
    "monto_total": st.column_config.NumberColumn("Monto total ($)", format="%,.0f", help=GLOSARIO["Monto total"]),
    "tasa_impago": st.column_config.NumberColumn("Tasa de impago (%)", format="%.1f", help=GLOSARIO["Tasa de impago"]),
    "nivel_riesgo": st.column_config.TextColumn("Nivel de riesgo", help=GLOSARIO["Nivel de riesgo"]),
    "confianza": st.column_config.TextColumn("Confianza", help=GLOSARIO["Confianza"]),
    "estrategia_sugerida": st.column_config.TextColumn("Estrategia sugerida", help=GLOSARIO["Estrategia sugerida"]),
    "frase_lectura": st.column_config.TextColumn("Lectura", width="large"),
    "rango_edad": st.column_config.TextColumn("Rango de edad"),
    "cuentas_planeadas": st.column_config.NumberColumn("Cuentas planeadas", help=GLOSARIO["Cuentas planeadas"]),
}


def tab_results(client: ApiClient, advanced: bool) -> None:
    df = results_frame()
    if df.empty:
        st.info("Todavía no hay resultados. Carga un CSV en la pestaña «Cargar perfiles».")
        return
    st.subheader("2. Resultados del lote")
    evaluated = df[df["estado"] == "ok"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Perfiles", len(df))
    c2.metric("Riesgo evaluado", len(evaluated), help=GLOSARIO["No evaluable"])
    c3.metric("Alertas de revisión (Crítico)", int(df["alerta_revision"].sum()), help=GLOSARIO["Nivel de riesgo"])
    totals = df["monto_total"].dropna()
    c4.metric("Monto total esperado ($)", f"{totals.sum():,.0f}" if len(totals) else "—", help=GLOSARIO["Monto total"])

    st.dataframe(display_table(df, advanced), column_config=COLUMN_CONFIG, hide_index=True, use_container_width=True)
    st.download_button("Exportar resultados a CSV", df[RESULT_COLUMNS].to_csv(index=False).encode("utf-8"),
                       file_name=f"resultados_{st.session_state['lote_id']}.csv", mime="text/csv",
                       help="Incluye todas las columnas de salida, con las versiones de modelo y de datos.")
    left, right = st.columns(2)
    left.plotly_chart(risk_chart(df), use_container_width=True)
    right.plotly_chart(rate_chart(df), use_container_width=True)

    st.subheader("Detalle de un perfil")
    selected = st.selectbox("Elige un perfil (también queda seleccionado para el asistente)", df["id_perfil"].tolist())
    row = df[df["id_perfil"] == selected].iloc[0].to_dict()
    perfil = {k: row[k] for k in profiles.PERFIL_CLAVES}
    st.session_state["perfil"] = perfil
    st.info(row["frase_lectura"])
    if row["estado"] != "ok":
        return
    try:
        explanation = client.explicar(perfil)
    except ApiError as exc:
        st.error(str(exc))
        return
    st.markdown("**¿Qué factores usa el modelo para este perfil?** "
                f"<abbr title=\"{GLOSARIO['SHAP']}\">(SHAP)</abbr>", unsafe_allow_html=True)
    for frase in explanation["frases"]:
        st.write("• " + frase)
    st.caption(explanation["nota"])
    if advanced and explanation["contribuciones"]:
        contrib = pd.DataFrame(explanation["contribuciones"])
        fig = go.Figure(go.Bar(x=contrib["contribucion_logit"], y=contrib["variable"] + " = " + contrib["valor"],
                               orientation="h", marker_color=["#c62828" if d == "sube" else "#2e7d32"
                                                              for d in contrib["direccion"]]))
        fig.update_layout(title="Contribuciones al modelo de impago (escala logit; dirección y tamaño relativo)",
                          height=320, margin=dict(t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)


# ===== 5. Comparador de estrategias =====
@st.cache_data(ttl=600, show_spinner=False)
def strategy_profiles(_client: ApiClient) -> Dict[str, Any]:
    """Perfiles del comparador con su disponibilidad (se piden una vez cada 10 minutos)."""
    return _client.perfiles_estrategia()


def profile_label(p: Dict[str, Any]) -> str:
    text = f"{p['producto']} · {p['canal']} · {p['rango_edad']}"
    return (f"✅ {text} — {p['resultado']}" if p["disponible"] else f"🔒 {text} — sin evidencia")


def tab_compare(client: ApiClient) -> None:
    st.subheader("3. Comparar estrategias para un perfil")
    st.write("Compara r.Reca champ y DARIA 1.6 sobre producto, canal y rango de edad, solo con la ventana de "
             "asignación aleatoria (202511–202607). Solo se sugiere una estrategia si la diferencia es concluyente.")
    try:
        data = strategy_profiles(client)
    except ApiError as exc:
        st.error(str(exc))
        return
    options = data["perfiles"]
    only_available = st.toggle("Mostrar solo perfiles con evidencia", value=False,
                               help="Los perfiles 🔒 no tienen cuentas en las dos estrategias de la ventana aleatoria, "
                                    "así que no se pueden comparar.")
    if only_available:
        options = [p for p in options if p["disponible"]]
    st.caption(f"✅ {data['disponibles']} perfiles con evidencia · 🔒 {data['bloqueados']} bloqueados. "
               "Escribe en la lista para buscar.")
    base = st.session_state.get("perfil") or {}
    keys = ("producto", "canal", "rango_edad")
    default = next((i for i, p in enumerate(options) if all(p[k] == base.get(k) for k in keys)),
                   next((i for i, p in enumerate(options) if p["disponible"]), 0))
    choice = st.selectbox("Perfil (producto · canal · edad)", options, index=default, format_func=profile_label)
    if not choice["disponible"]:
        st.info(f"🔒 Perfil bloqueado: {choice['motivo']} Elige un perfil marcado con ✅.")
    if not st.button("Comparar", type="primary", disabled=not choice["disponible"]):
        return
    perfil = {"estrategia": "r.Reca champ", "segmento_estrategia": "Costco", "rango_score": "141-150",
              **{k: choice[k] for k in keys}}
    try:
        result = client.comparar(perfil)
    except ApiError as exc:
        st.error(str(exc))
        return
    if result["estado"] != "ok":
        st.warning(result["motivo"])
        return
    st.success(result["frases"][0])
    for frase in result["frases"][1:]:
        st.write(frase)
    tasas = pd.DataFrame(result["tasas"])
    fig = go.Figure([go.Bar(name=m, x=g["estrategia"], y=g["tasa_over30"] * 100,
                            text=[f"{v * 100:.1f}%" for v in g["tasa_over30"]])
                     for m, g in tasas.groupby("metodo")])
    fig.update_layout(barmode="group", title="Tasa de Over30 a 6 meses por estrategia (%)", height=320)
    st.plotly_chart(fig, use_container_width=True)


# ===== 6. Asistente =====
def tab_chat(client: ApiClient) -> None:
    st.subheader("4. Pregúntale al asistente")
    perfil, lote = st.session_state.get("perfil"), st.session_state.get("lote_id")
    st.caption(f"Perfil seleccionado: {perfil['producto'] + ' · ' + perfil['canal'] if perfil else 'ninguno'} · "
               f"Lote: {lote or 'ninguno'}. El asistente solo redacta sobre cifras ya calculadas.")
    st.write("Preguntas de ejemplo:")
    cols = st.columns(4)
    for i, (cid, question) in enumerate(EJEMPLOS.items()):
        if cols[i % 4].button(question, key=f"ej_{cid}"):
            st.session_state["pregunta_pendiente"] = question
    typed = st.chat_input("Escribe tu pregunta")
    question = typed or st.session_state.pop("pregunta_pendiente", None)
    if question:
        with st.spinner("Buscando evidencia y redactando…"):
            try:
                st.session_state["chat"].append((question, client.chat(question, perfil, lote)))
            except ApiError as exc:
                st.error(str(exc))
    for q, r in reversed(st.session_state["chat"]):
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(r["respuesta"])
            for example in r["consultas_disponibles"]:
                st.write("• " + example)
            if r["simulado"]:
                st.caption("⚠️ Respuesta con datos simulados.")
            with st.expander("Detalles: función, parámetros y versiones"):
                st.json({k: r[k] for k in ("estado", "consulta_id", "funcion", "parametros", "versiones",
                                           "estado_evidencia", "motivo", "barrera")})


# ===== 7. Histórico (vista avanzada) =====
def tab_history(client: ApiClient) -> None:
    st.subheader("Comparar histórico observado contra lo predicho")
    st.write("Sube un CSV con el esquema del diccionario de datos (hasta 50 MB; la base completa es mayor, "
             "usa un extracto o agregados). Se comparan las cohortes maduras en MOB 6.")
    uploaded = st.file_uploader("CSV histórico", type=["csv"], key="hist")
    if uploaded is None or not st.button("Validar y comparar"):
        return
    try:
        result = client.historico(uploaded.getvalue())
    except ApiError as exc:
        st.error(str(exc))
        return
    st.write(result["validacion"]["resumen"])
    show_findings(result["validacion"]["hallazgos"])
    if result.get("aviso"):
        st.warning(result["aviso"])
    if result["filas"]:
        st.metric("Razón observado / predicho", result["razon_observado_predicho"])
        st.dataframe(pd.DataFrame(result["filas"]), hide_index=True, use_container_width=True)


# ===== 8. Programa principal =====
def main() -> None:
    st.set_page_config(page_title="Inteligencia crediticia", page_icon="💳", layout="wide")
    init_state()
    client = get_client()
    st.title("Inteligencia crediticia · Tarjetas de crédito")
    st.caption(AVISO_APOYO)
    advanced = sidebar(client)
    if st.session_state["simulado"]:
        st.warning(AVISO_SIMULADO)
    names = ["Cargar perfiles", "Resultados", "Comparar estrategias", "Asistente"] + (["Histórico"] if advanced else [])
    tabs = st.tabs(names)
    with tabs[0]:
        tab_upload(client)
    with tabs[1]:
        tab_results(client, advanced)
    with tabs[2]:
        tab_compare(client)
    with tabs[3]:
        tab_chat(client)
    if advanced:
        with tabs[4]:
            tab_history(client)


main()
