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

from app import charts  # noqa: E402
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
def sidebar(client: ApiClient):
    """Opciones y estado del sistema. Devuelve (vista avanzada, umbrales de riesgo)."""
    thresholds: Dict[str, float] = {}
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
        thresholds = status.get("umbrales_riesgo") or {}
    except ApiError as exc:
        st.sidebar.error(str(exc))
    with st.sidebar.expander("Glosario"):
        for term, text in GLOSARIO.items():
            st.markdown(f"**{term}:** {text}")
    return advanced, thresholds


# ===== 3. Carga de CSV =====
def tab_upload(client: ApiClient) -> None:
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
    st.success(f"Listo: {body['resumen']['perfiles_totales']} perfiles calculados. Abre «2. Resultados».")


def show_findings(findings: list) -> None:
    if not findings:
        return
    df = pd.DataFrame(findings).rename(columns={"que_fallo": "Qué falló", "que_hacer": "Qué hacer", "fila": "Fila",
                                                "columna": "Columna", "severidad": "Severidad", "regla": "Regla"})
    st.dataframe(df[["Severidad", "Fila", "Columna", "Qué falló", "Qué hacer"]], hide_index=True, use_container_width=True)


# ===== 4. Resultados =====
def display_table(df: pd.DataFrame, advanced: bool) -> pd.DataFrame:
    """Tabla para mostrar: niveles con color y texto, impago como "de cada 100", nombres en español."""
    view = df.copy()
    view["nivel_riesgo"] = view["nivel_riesgo"].map(RIESGO_ICONO).fillna("⚪ No evaluable")
    view["confianza"] = view["confianza"].map(CONFIANZA_ICONO).fillna("—")
    view["tasa_impago"] = view["tasa_impago"] * 100
    simple = ["id_perfil", "producto", "canal", "rango_edad", "rango_score", "tasa_impago", "nivel_riesgo",
              "confianza", "linea_promedio", "monto_total", "estrategia_sugerida"]
    return view if advanced else view[simple]


COLUMN_CONFIG = {
    "id_perfil": st.column_config.TextColumn("Perfil"),
    "producto": st.column_config.TextColumn("Producto"),
    "canal": st.column_config.TextColumn("Canal"),
    "rango_edad": st.column_config.TextColumn("Edad"),
    "rango_score": st.column_config.TextColumn("Score"),
    "tasa_impago": st.column_config.NumberColumn(
        "Atrasos esperados (de cada 100)", format="%.1f",
        help="De cada 100 cuentas de este perfil, cuántas se espera que se atrasen más de 30 días en sus primeros 6 meses."),
    "nivel_riesgo": st.column_config.TextColumn("Riesgo", help=GLOSARIO["Nivel de riesgo"]),
    "confianza": st.column_config.TextColumn("Confianza", help=GLOSARIO["Confianza"]),
    "linea_promedio": st.column_config.NumberColumn("Línea por cuenta ($)", format="%,.0f", help=GLOSARIO["Línea promedio"]),
    "monto_total": st.column_config.NumberColumn("Crédito total ($)", format="%,.0f", help=GLOSARIO["Monto total"]),
    "estrategia_sugerida": st.column_config.TextColumn("Estrategia sugerida", help=GLOSARIO["Estrategia sugerida"]),
    "frase_lectura": st.column_config.TextColumn("Lectura", width="large"),
    "cuentas_planeadas": st.column_config.NumberColumn("Cuentas planeadas", help=GLOSARIO["Cuentas planeadas"]),
}


def batch_summary(df: pd.DataFrame) -> str:
    """Resumen del lote en una frase."""
    evaluated = df[df["estado"] == "ok"]
    high = int(evaluated["nivel_riesgo"].isin(["Alto", "Crítico"]).sum())
    totals = df["monto_total"].dropna()
    parts = [f"**{len(df)}** perfil{'es' if len(df) != 1 else ''} calculado{'s' if len(df) != 1 else ''}"]
    if len(evaluated):
        parts.append(f"**{high}** con riesgo Alto o Crítico")
    if len(df) - len(evaluated):
        parts.append(f"{len(df) - len(evaluated)} sin evaluación de riesgo")
    if len(totals):
        parts.append(f"crédito total esperado **${totals.sum():,.0f}**")
    return " · ".join(parts) + "."


def profile_detail(client: ApiClient, row: Dict[str, Any], thresholds: Dict[str, float], advanced: bool) -> None:
    """Ficha de un perfil: cifras en lenguaje claro, termómetro de riesgo y factores del modelo."""
    st.markdown(f"#### {row['producto']} por {row['canal']}, {row['rango_edad']}, score {row['rango_score']}")
    st.caption(f"Estrategia {row['estrategia']} · segmento {row['segmento_estrategia']}")
    if row["estado"] != "ok":
        st.warning(f"No se puede estimar el riesgo de este perfil. {row['motivo']}")
        if row.get("linea_promedio") is not None and not pd.isna(row["linea_promedio"]):
            st.metric("Línea por cuenta", f"${row['linea_promedio']:,.0f}")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Atrasos esperados", f"{charts.per100(row['tasa_impago'])} de cada 100",
              help="Cuentas que se espera que se atrasen más de 30 días en sus primeros 6 meses.")
    c2.metric("Línea por cuenta", f"${row['linea_promedio']:,.0f}", help=GLOSARIO["Línea promedio"])
    monto = row.get("monto_total")
    c3.metric("Crédito total", f"${monto:,.0f}" if monto is not None and not pd.isna(monto) else "—",
              help=GLOSARIO["Monto total"] + " Indica las cuentas planeadas en el CSV para calcularlo.")
    if thresholds:
        st.plotly_chart(charts.risk_thermometer(row["tasa_impago"], row["nivel_riesgo"], thresholds),
                        use_container_width=True, config={"displayModeBar": False})
    st.markdown(f"Confianza **{row['confianza']}**: {GLOSARIO['Confianza'].split(': ', 1)[-1]}")
    if row.get("alerta_revision"):
        st.error("Riesgo Crítico: se recomienda revisar este perfil. La herramienta no aprueba ni rechaza créditos.")
    try:
        explanation = client.explicar({k: row[k] for k in profiles.PERFIL_CLAVES})
    except ApiError as exc:
        st.error(str(exc))
        return
    if explanation.get("contribuciones"):
        st.plotly_chart(charts.factors_chart(explanation["contribuciones"]), use_container_width=True,
                        config={"displayModeBar": False})
    st.caption(explanation["nota"])
    if advanced:
        with st.expander("Frases de lectura del modelo"):
            for frase in explanation["frases"]:
                st.write("• " + frase)


def tab_results(client: ApiClient, advanced: bool, thresholds: Dict[str, float]) -> None:
    df = results_frame()
    if df.empty:
        st.info("Todavía no hay resultados. En «Cargar perfiles» sube un CSV o prueba con el perfil de ejemplo.")
        return
    st.markdown(batch_summary(df))
    evaluated = df[df["estado"] == "ok"]
    left, right = st.columns([2, 3], gap="large")
    with left:
        if len(evaluated):
            st.plotly_chart(charts.risk_distribution(evaluated["nivel_riesgo"], thresholds), use_container_width=True,
                            config={"displayModeBar": False})
    with right:
        st.markdown("##### Perfiles del lote")
        st.dataframe(display_table(df, advanced), column_config=COLUMN_CONFIG, hide_index=True,
                     use_container_width=True, height=min(38 * (len(df) + 1) + 4, 320))
        st.download_button("Exportar resultados a CSV", df[RESULT_COLUMNS].to_csv(index=False).encode("utf-8"),
                           file_name=f"resultados_{st.session_state['lote_id']}.csv", mime="text/csv",
                           help="Incluye todas las columnas de salida, con las versiones de modelo y de datos.")
    st.divider()
    labels = {r["id_perfil"]: f"{r['id_perfil']}: {r['producto']} · {r['canal']} · {r['rango_edad']}"
              for r in df.to_dict("records")}
    selected = st.selectbox("Ver el detalle de un perfil (queda seleccionado para el asistente)", list(labels),
                            format_func=labels.get)
    row = df[df["id_perfil"] == selected].iloc[0].to_dict()
    st.session_state["perfil"] = {k: row[k] for k in profiles.PERFIL_CLAVES}
    profile_detail(client, row, thresholds, advanced)


# ===== 5. Comparador de estrategias =====
@st.cache_data(ttl=600, show_spinner=False)
def strategy_profiles(_client: ApiClient) -> Dict[str, Any]:
    """Perfiles del comparador con su disponibilidad (se piden una vez cada 10 minutos)."""
    return _client.perfiles_estrategia()


def profile_label(p: Dict[str, Any]) -> str:
    text = f"{p['producto']} · {p['canal']} · {p['rango_edad']}"
    return (f"✅ {text} — {p['resultado']}" if p["disponible"] else f"🔒 {text} — sin evidencia")


def tab_compare(client: ApiClient) -> None:
    st.markdown("¿Con qué estrategia de adquisición se atrasan menos las cuentas de un perfil? "
                "Compara **r.Reca champ** y **DARIA 1.6** con los clientes que se asignaron al azar a cada una.")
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
    show_strategy_result(result)


def show_strategy_result(result: Dict[str, Any]) -> None:
    """Resultado del comparador: conclusión, atrasos por estrategia y la diferencia frente al cero."""
    sugerida = result["estrategia_sugerida"]
    if sugerida in charts.ESTRATEGIA:
        st.success(f"**Estrategia sugerida: {sugerida}.** En este perfil tuvo menos cuentas atrasadas y la diferencia "
                   "es clara. Es una sugerencia para el análisis, no una decisión.")
    else:
        st.info("**Sin diferencia concluyente.** Las dos estrategias dan resultados parecidos para este perfil, "
                "o los dos métodos no coinciden. No se sugiere ninguna.")
    observed = {t["estrategia"]: t["tasa_over30"] for t in result["tasas"] if t["metodo"] == "observado"}
    predicted = {t["estrategia"]: t["tasa_over30"] for t in result["tasas"] if t["metodo"] == "prediccion"}
    st.markdown("##### De cada 100 cuentas de este perfil, ¿cuántas se atrasaron más de 30 días en 6 meses?")
    cols = st.columns(2)
    for col, name in zip(cols, ["r.Reca champ", "DARIA 1.6"]):
        color = charts.ESTRATEGIA[name]
        estimate = (f"El modelo estima {charts.per100(predicted[name])}." if name in predicted else "")
        col.markdown(
            f"<div class='estrategia' style='border-left:6px solid {color}'>"
            f"<div class='estrategia-nombre' style='color:{color}'>{name}</div>"
            f"<div class='estrategia-cifra'>{charts.per100(observed[name])}</div>"
            f"<div class='estrategia-pie'>de cada 100, observado en la ventana aleatoria. {estimate}</div></div>",
            unsafe_allow_html=True)
    if result.get("intervalo_inferior") is not None:
        st.plotly_chart(charts.strategy_difference(result["diferencia_tasa"], result["intervalo_inferior"],
                                                   result["intervalo_superior"]),
                        use_container_width=True, config={"displayModeBar": False})
    with st.expander("¿Cómo se decide?"):
        st.markdown(
            "- Solo se usan las vintages **202511 a 202607**, cuando los clientes se asignaron **al azar** a una u otra "
            "estrategia. Así la diferencia no se debe a que llegaron clientes distintos.\n"
            "- **Observado:** lo que pasó en esas cuentas. **Estimado por el modelo:** la tasa que predice S3 para las "
            "mismas cuentas; sirve de segunda opinión.\n"
            "- Se sugiere una estrategia **solo si** el rango probable de la diferencia (intervalo de 95%) no cruza el "
            "cero **y** los dos métodos apuntan al mismo lado.")
        for frase in result["frases"][1:]:
            st.caption(frase)


# ===== 6. Asistente =====
def tab_chat(client: ApiClient) -> None:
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
CSS = """
<style>
  .block-container {padding-top: 1.6rem; max-width: 1180px;}
  h1 {font-size: 1.9rem; font-weight: 700; letter-spacing: -0.01em; margin-bottom: 0;}
  h4 {margin-top: 0.4rem;}
  [data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 650;}
  [data-testid="stMetricLabel"] p {font-size: 0.9rem; color: #5E6A78;}
  .stTabs [data-baseweb="tab-list"] {gap: 1.4rem; border-bottom: 1px solid #E3E6EA;}
  .stTabs [data-baseweb="tab"] {font-size: 1rem; padding: 0.6rem 0.1rem;}
  .estrategia {background: #FFFFFF; padding: 0.9rem 1.1rem; border-radius: 6px; margin-bottom: 0.6rem;}
  .estrategia-nombre {font-weight: 650; font-size: 1rem;}
  .estrategia-cifra {font-size: 2.6rem; font-weight: 700; line-height: 1.1; color: #1D2633;}
  .estrategia-pie {color: #5E6A78; font-size: 0.88rem;}
</style>
"""


def main() -> None:
    st.set_page_config(page_title="Inteligencia crediticia", page_icon="💳", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    client = get_client()
    st.title("Riesgo y línea para perfiles de tarjeta de crédito")
    st.caption(AVISO_APOYO)
    advanced, thresholds = sidebar(client)
    if st.session_state["simulado"]:
        st.warning(AVISO_SIMULADO)
    names = ["1. Cargar perfiles", "2. Resultados", "3. Comparar estrategias", "4. Preguntar al asistente"] + \
        (["Histórico"] if advanced else [])
    tabs = st.tabs(names)
    with tabs[0]:
        tab_upload(client)
    with tabs[1]:
        tab_results(client, advanced, thresholds)
    with tabs[2]:
        tab_compare(client)
    with tabs[3]:
        tab_chat(client)
    if advanced:
        with tabs[4]:
            tab_history(client)


main()
