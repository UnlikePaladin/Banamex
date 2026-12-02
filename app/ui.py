"""Piezas comunes de la interfaz: cliente, estado de sesión, cabeceras de página y bloques de resultado.

Lo usan las páginas de app/views/. Reglas de la interfaz:
    - Cada página abre con su cabecera: qué hace (una línea) y, si aplica, los pasos para usarla.
    - Las tasas se muestran "de cada 100 cuentas".
    - Riesgo y estrategias tienen colores fijos (app/charts.py) y siempre van con texto.
"""

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from app import charts
from app.client import ApiClient, ApiError
from app.glossary import CONFIANZA_COLOR, GLOSARIO, RIESGO_COLOR
from src.data import profiles

CSS = """
<style>
  /* Marca Banamex: petróleo (fondo de marca y texto fuerte), aqua (acento), hielo (superficies teñidas). */
  :root { --petroleo:#003449; --petroleo-2:#0B4A63; --aqua:#85D4E1; --aqua-fuerte:#1C97AD; --hielo:#DCEFF3;
          --niebla:#EEF4F6; --ink:#0F2733; --muted:#4F6875; --line:#D3E3E8; --accent:#003449;
          --sombra: 0 1px 2px rgba(0,52,73,.06), 0 6px 20px rgba(0,52,73,.07); }
  .stApp { background: var(--niebla); }

  /* Barra de navegación: petróleo, la página activa en aqua. */
  header[data-testid="stHeader"] { background: var(--petroleo); border-bottom: 0; }
  header[data-testid="stHeader"] [data-testid="stTopNavLink"] { border-radius: 6px; }
  header[data-testid="stHeader"] [data-testid="stTopNavLink"] p { color: #CFE7EE; }
  header[data-testid="stHeader"] [data-testid="stTopNavLink"] [data-testid="stIconMaterial"] { color: var(--aqua) !important; }
  header[data-testid="stHeader"] [data-testid="stTopNavLink"]:hover { background: rgba(133,212,225,.14); }
  header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] { background: var(--aqua); }
  header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] p { color: var(--petroleo); font-weight: 650; }
  header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] [data-testid="stIconMaterial"] { color: var(--petroleo) !important; }
  header[data-testid="stHeader"] [data-testid="stToolbarActions"] *, header[data-testid="stHeader"] button { color: #CFE7EE; }

  .block-container { padding-top: 3.75rem; max-width: 1160px; }
  h1, h2, h3, h4 { color: var(--petroleo); letter-spacing: -0.015em; }
  h4 { font-weight: 700; }
  .stButton button p { white-space: normal; line-height: 1.25; }

  /* Banda de cada página: continúa la barra de navegación, a todo lo ancho, con el título en hielo. */
  .banda { background: var(--petroleo); margin: -1rem calc(50% - 50vw) 1.4rem; padding: 1.6rem calc(50vw - 50%) 1.5rem;
           border-bottom: 4px solid var(--aqua); }
  .banda-titulo { color: var(--hielo); font-size: 2.35rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.1; }
  .banda-texto { color: #A9D4DE; font-size: 1.05rem; margin: 0.45rem 0 0 0; max-width: 70ch; }
  .banda .pasos { margin: 1rem 0 0 0; color: #E6F4F7; }
  .banda .pasos span b { background: var(--aqua); color: var(--petroleo); border-radius: 999px; display: inline-block;
                         width: 1.45rem; height: 1.45rem; line-height: 1.45rem; text-align: center; margin-right: 0.45rem; }
  .banda-compacta { padding-top: 0.9rem; padding-bottom: 0.85rem; display: flex; align-items: baseline; gap: 1rem;
                    flex-wrap: wrap; border-bottom-width: 3px; margin-bottom: 1rem; }
  .banda-compacta .banda-titulo { font-size: 1.55rem; }
  .banda-compacta .banda-texto { margin: 0; font-size: 0.98rem; }
  .banda-inicio { padding-top: 3rem; padding-bottom: 2.6rem; }
  .banda-inicio .banda-titulo { font-size: 3.1rem; max-width: 22ch; line-height: 1.05; }
  .banda-inicio .banda-texto { font-size: 1.12rem; margin-top: 0.9rem; }

  .pasos { display:flex; gap:1.6rem; flex-wrap:wrap; margin: 0 0 1.2rem 0; color: var(--ink); font-size: 0.95rem; }
  .pasos span b { color: var(--accent); margin-right: 0.35rem; }
  .proposito { color: var(--muted); font-size: 1.02rem; margin: 0.2rem 0 0.8rem 0; max-width: 72ch; }

  /* Tarjetas (app.ui.card): blancas, con sombra suave en tono petróleo. */
  [class*="st-key-card_"] { background: #FFFFFF; border-color: var(--line) !important; border-radius: 10px !important;
                            box-shadow: var(--sombra); }
  [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--line); }
  [data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 700; color: var(--petroleo); }
  [data-testid="stMetricLabel"] p { font-size: 0.88rem; color: var(--muted); }
  [data-testid="stExpander"] details { background: #FFFFFF; border-color: var(--line); border-radius: 8px; }
  .stTabs [data-baseweb="tab-highlight"] { background: var(--aqua-fuerte); }
  .stButton button[kind="primary"]:hover, [data-testid="stChatInputSubmitButton"]:hover {
      background: var(--petroleo-2) !important; border-color: var(--petroleo-2) !important; color: #FFFFFF !important; }
  .stButton button[kind="primary"]:hover p { color: #FFFFFF !important; }
  .stButton button[kind="secondary"], [data-testid="stPageLink"] a { border-color: var(--line); }
  .stButton button[kind="secondary"]:hover { border-color: var(--aqua-fuerte); color: var(--petroleo); background: #F5FBFC; }
  [data-testid="stPageLink"] a { background: var(--hielo); border-radius: 6px; padding: 0.15rem 0.6rem; }
  [data-testid="stPageLink"] a p { color: var(--petroleo); font-weight: 600; }

  .pie { color: var(--muted); font-size: 0.82rem; border-top: 1px solid var(--line); margin-top: 2.5rem; padding-top: 0.8rem; }
  .estrategia { background:#FFFFFF; padding:0.9rem 1.1rem; border:1px solid var(--line); border-radius:10px; box-shadow: var(--sombra); }
  .estrategia-nombre { font-weight:650; }
  .estrategia-cifra { font-size:2.4rem; font-weight:700; line-height:1.1; color:var(--petroleo); }
  .estrategia-pie { color:var(--muted); font-size:0.86rem; }
  .contexto { background:#FFFFFF; border:1px solid var(--line); border-left:4px solid var(--aqua-fuerte);
              padding:0.55rem 0.9rem; border-radius:6px; font-size:0.93rem; margin-bottom:0.8rem; }
  .nivel-etiqueta { color: var(--muted); font-size: 0.88rem; margin-bottom: 0.25rem; }
  .nivel { display:inline-block; padding: 0.22rem 0.75rem; border-radius: 999px; font-weight: 650; font-size: 1.05rem; }

  /* Asistente: lista de conversaciones y panel de chat */
  .st-key-historial button { justify-content:flex-start; text-align:left; border-radius:6px; padding:0.4rem 0.65rem; }
  .st-key-historial button p { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .st-key-historial .stButton, .st-key-historial .stButton button { width:100%; }
  .st-key-historial button > div, .st-key-historial button [data-testid="stMarkdownContainer"] { justify-content:flex-start; text-align:left; width:100%; }
  /* Conversación: sin seleccionar, transparente; al pasar el cursor, hielo. Seleccionada: hielo con barra aqua
     (distinta del botón «Nueva conversación», que es la acción principal en petróleo). */
  .st-key-historial .stButton button[kind="tertiary"] { color: var(--ink); border: 1px solid transparent; }
  .st-key-historial .stButton button[kind="tertiary"]:hover { background: #EEF6F8; color: var(--petroleo);
                                                              border-color: var(--line); }
  .st-key-historial .stButton button[kind="primary"],
  .st-key-historial .stButton button[kind="primary"]:hover,
  .st-key-historial .stButton button[kind="primary"]:focus,
  .st-key-historial .stButton button[kind="primary"]:active {
      background: var(--hielo) !important; color: var(--petroleo) !important; border: 1px solid #A9D9E2 !important;
      box-shadow: inset 4px 0 0 var(--aqua-fuerte) !important; }
  .st-key-historial .stButton button[kind="primary"]:hover { background: #CFE8EE !important; }
  .st-key-historial .stButton button[kind="primary"] p { font-weight: 650; color: var(--petroleo) !important; }
  .st-key-mensajes { background: var(--niebla); border-color: var(--line) !important; }
  .st-key-mensajes [data-testid="stChatMessage"] { background:#FFFFFF; border:1px solid var(--line); border-radius:12px;
                                                    padding:0.75rem 0.95rem; box-shadow: 0 1px 2px rgba(0,52,73,.05); }
  /* Preguntas del usuario: burbuja hielo alineada a la derecha. */
  .st-key-mensajes .stChatMessage:has(.pregunta-usuario) { background: var(--hielo); border-color: #BFE3EA;
                                                            margin-left: auto; width: fit-content; max-width: 80%; }
  .pregunta-usuario { padding-top: 0.15rem; font-size: 1.04rem; color: var(--ink); }
  .st-key-mensajes [data-testid="stChatMessageAvatarCustom"] { background: var(--petroleo); color: var(--aqua); border-radius: 8px; }
  .st-key-mensajes [data-testid="stChatMessageAvatarCustom"] [data-testid="stIconMaterial"] { color: var(--aqua) !important; }
  .chips-perfiles { display:flex; flex-wrap:wrap; gap:0.4rem; align-items:center; font-size:0.9rem; }
  .chips-titulo { color: var(--muted); margin-right: 0.2rem; }
  .chips-vacio { color: var(--muted); font-style: italic; }
  /* Etiquetas de perfiles (st.pills): sin elegir, blancas con borde; elegida, hielo con borde aqua y texto en
     negritas (mismo lenguaje que la conversación seleccionada). Cada estado define su hover. */
  [data-testid="stButtonGroup"] button[data-variant="pills"] { background: #FFFFFF; border: 1px solid var(--line);
                                                               color: var(--ink); min-width: 2.6rem; }
  [data-testid="stButtonGroup"] button[data-variant="pills"]:hover { background: #EEF6F8; border-color: var(--aqua-fuerte);
                                                                     color: var(--petroleo); }
  [data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"],
  [data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"]:hover {
      background: var(--hielo); border: 2px solid var(--aqua-fuerte); color: var(--petroleo); }
  [data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"]:hover { background: #CFE8EE; }
  [data-testid="stButtonGroup"] button[data-variant="pills"] p { color: inherit; }
  [data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"] p { font-weight: 700; }
  .chip-perfil { background: var(--hielo); color: var(--petroleo); border: 1px solid #BFE3EA; border-radius: 999px;
                 padding: 0.12rem 0.7rem; font-weight: 600; }
  .chip-activo { background: var(--petroleo); color: #FFFFFF; border-color: var(--petroleo); }
  .chat-vacio { text-align:center; color:var(--muted); margin:1.4rem 0 1.4rem 0; font-size:1rem; }
  .chat-vacio b { color:var(--petroleo); font-size:1.3rem; display:block; margin-bottom:0.2rem; }
  .st-key-card_panel_chat [data-testid="stChatInput"] { border:2px solid var(--petroleo); border-radius:10px; background:#FFFFFF; }
  .st-key-card_panel_chat [data-testid="stChatInputSubmitButton"] { background: var(--petroleo); color: var(--aqua); }
</style>
"""


# ===== Cliente y estado =====
@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient()


def init_state() -> None:
    defaults = {"resultados": None, "lote_id": None, "perfil": None, "perfil_resultado": None,
                "chat": [], "pregunta_pendiente": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


@st.cache_data(ttl=60, show_spinner=False)
def system_status(_client: ApiClient) -> Dict[str, Any]:
    try:
        return _client.estado()
    except ApiError as exc:
        return {"error": str(exc)}


def thresholds() -> Dict[str, float]:
    return system_status(get_client()).get("umbrales_riesgo") or {}


# ===== Cabeceras, tarjetas y textos =====
def card(key: str, parent: Any = None):
    """Contenedor con borde, fondo blanco y sombra de marca (el CSS lo reconoce por la clave card_*)."""
    return (parent or st).container(border=True, key=f"card_{key}")


def page_header(title: str, purpose: str, steps: Optional[List[str]] = None, compact: bool = False) -> None:
    """Título, para qué sirve la página y, si hay, los pasos en una línea.

    compact: título y propósito en una sola línea pequeña (páginas que necesitan el alto, como el asistente).
    """
    steps_html = ""
    if steps:
        items = "".join(f"<span><b>{i}</b>{s}</span>" for i, s in enumerate(steps, start=1))
        steps_html = f"<div class='pasos'>{items}</div>"
    st.markdown(f"<div class='banda{' banda-compacta' if compact else ''}'><div class='banda-titulo'>{title}</div>"
                f"<p class='banda-texto'>{purpose}</p>{steps_html}</div>", unsafe_allow_html=True)
    status = system_status(get_client())
    if status.get("simulado"):
        st.warning("Datos simulados: las cifras son de ejemplo y no describen resultados reales.", icon=":material/science:")
    if "error" in status:
        st.error(status["error"], icon=":material/cloud_off:")
    health = status.get("salud_modelo") or {}
    if health.get("reentrenar"):
        st.error(health["motivo"], icon=":material/monitor_heart:")


def profile_title(p: Dict[str, Any]) -> str:
    return f"{p['producto']} por {p['canal']}, {p['rango_edad']}, score {p['rango_score']}"


def show_findings(findings: list) -> None:
    """Tabla de problemas de un archivo: qué falló, en qué fila y qué hacer."""
    if not findings:
        return
    df = pd.DataFrame(findings).rename(columns={"que_fallo": "Qué falló", "que_hacer": "Qué hacer", "fila": "Fila",
                                                "columna": "Columna", "severidad": "Gravedad"})
    st.dataframe(df[["Gravedad", "Fila", "Columna", "Qué falló", "Qué hacer"]], hide_index=True,
                 use_container_width=True)


def _is_set(value: Any) -> bool:
    return value is not None and not (isinstance(value, float) and pd.isna(value))


def level_badge(label: str, value: Any, colors: Dict[str, str]) -> None:
    """Nivel con color y texto (sin emojis): etiqueta pequeña y una píldora del color del nivel."""
    color = colors.get(value, "#5E6A78")
    text = value if _is_set(value) else "—"
    st.markdown(f"<div class='nivel-etiqueta'>{label}</div><span class='nivel' style='background:{color}1F;"
                f"color:{color}'>● {text}</span>", unsafe_allow_html=True)


# ===== Resultado de un perfil =====
def profile_result(row: Dict[str, Any], show_factors: bool = True, key: str = "") -> None:
    """Resultado de un perfil: termómetro de riesgo, cifras clave, factores y siguiente paso."""
    client = get_client()
    st.subheader(profile_title(row))
    st.caption(f"Estrategia {row['estrategia']} · segmento {row['segmento_estrategia']}")
    if row["estado"] != "ok":
        st.warning(f"No se puede estimar el riesgo de este perfil. {row['motivo']}", icon=":material/block:")
        if _is_set(row.get("linea_promedio")):
            st.metric("Línea esperada por cuenta", f"${row['linea_promedio']:,.0f}")
        return
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        level_badge("Nivel de riesgo", row["nivel_riesgo"], RIESGO_COLOR)
    with c2:
        level_badge("Confianza", row["confianza"], CONFIANZA_COLOR)
    c3.metric("Línea esperada por cuenta", f"${row['linea_promedio']:,.0f}", help=GLOSARIO["Línea promedio"])
    c4.metric("Crédito total", f"${row['monto_total']:,.0f}" if _is_set(row.get("monto_total")) else "—",
              help=GLOSARIO["Monto total"] + " Se calcula si indicas las cuentas planeadas.")
    if row.get("alerta_revision"):
        st.error("Riesgo Crítico: se recomienda revisar este perfil. La herramienta no aprueba ni rechaza créditos.",
                 icon=":material/priority_high:")
    sugerida = row.get("estrategia_sugerida")
    if sugerida in charts.ESTRATEGIA:
        st.info(f"Para producto, canal y edad de este perfil, la estrategia con menos atrasos es **{sugerida}**. "
                "Ve a «Comparar estrategias» para ver el detalle.", icon=":material/lightbulb:")
    if not show_factors:
        return
    # Ficha de la 4B (src/viz/profile.py). En modo simulado, las gráficas propias de la app.
    if luis_profile_sheet(row, key):
        return
    thr = thresholds()
    if thr:
        st.plotly_chart(charts.risk_thermometer(row["tasa_impago"], row["nivel_riesgo"], thr),
                        use_container_width=True, config={"displayModeBar": False}, key=f"termo{key}")
    try:
        explanation = client.explicar({k: row[k] for k in profiles.PERFIL_CLAVES})
    except ApiError as exc:
        st.error(str(exc))
        return
    if explanation.get("contribuciones"):
        st.plotly_chart(charts.factors_chart(explanation["contribuciones"]), use_container_width=True,
                        config={"displayModeBar": False}, key=f"factores{key}")
        st.caption(explanation["nota"])


# ===== Resultado del comparador de estrategias =====
def strategy_result(result: Dict[str, Any], key: str = "") -> None:
    """Conclusión, atrasos por estrategia y la diferencia frente al cero."""
    sugerida = result["estrategia_sugerida"]
    if sugerida in charts.ESTRATEGIA:
        st.success(f"**Estrategia sugerida: {sugerida}.** En este perfil tuvo menos cuentas atrasadas y la "
                   "diferencia es clara. Es una sugerencia para el análisis, no una decisión.", icon=":material/verified:")
    else:
        st.info("**Sin diferencia concluyente.** Las dos estrategias dan resultados parecidos para este perfil, "
                "o los dos métodos no coinciden. No se sugiere ninguna.", icon=":material/balance:")
    observed = {t["estrategia"]: t["tasa_over30"] for t in result["tasas"] if t["metodo"] == "observado"}
    predicted = {t["estrategia"]: t["tasa_over30"] for t in result["tasas"] if t["metodo"] == "prediccion"}
    st.markdown("**De cada 100 cuentas de este perfil, ¿cuántas se atrasaron más de 30 días en 6 meses?**")
    cols = st.columns(2)
    for col, name in zip(cols, ["r.Reca champ", "DARIA 1.6"]):
        color = charts.ESTRATEGIA[name]
        estimate = f"El modelo estima {charts.per100(predicted[name])}." if name in predicted else ""
        col.markdown(f"<div class='estrategia' style='border-left:6px solid {color}'>"
                     f"<div class='estrategia-nombre' style='color:{color}'>{name}</div>"
                     f"<div class='estrategia-cifra'>{charts.per100(observed[name])}</div>"
                     f"<div class='estrategia-pie'>de cada 100 cuentas. {estimate}</div></div>",
                     unsafe_allow_html=True)
    if result.get("intervalo_inferior") is not None:
        st.plotly_chart(charts.strategy_difference(result["diferencia_tasa"], result["intervalo_inferior"],
                                                   result["intervalo_superior"]),
                        use_container_width=True, config={"displayModeBar": False}, key=f"dif{key}")
    with st.expander("¿Cómo se decide?"):
        st.markdown(
            "- Solo se usan las vintages **202511 a 202607**, cuando los clientes se asignaron **al azar** a una u "
            "otra estrategia. Así la diferencia no se debe a que llegaron clientes distintos.\n"
            "- **Observado:** lo que pasó en esas cuentas. **Estimado por el modelo:** la tasa que predice el modelo "
            "para las mismas cuentas; sirve de segunda opinión.\n"
            "- Se sugiere una estrategia **solo si** el rango probable de la diferencia (95%) no cruza el cero **y** "
            "los dos métodos apuntan al mismo lado.")


# ===== Figuras de la 4B/4C (armadas en la API con src/viz de Luis) =====
def plotly_figures(figs: List[Dict[str, Any]], key: str) -> None:
    """Dibuja figuras de Plotly recibidas como JSON desde la API."""
    import json

    import plotly.io as pio
    for i, fig in enumerate(figs):
        st.plotly_chart(pio.from_json(json.dumps(fig)), use_container_width=True, config={"displayModeBar": False},
                        key=f"{key}_{i}")


def luis_profile_sheet(row: Dict[str, Any], key: str) -> bool:
    """Ficha del perfil de la Fase 4B (semáforo, línea comparada, factores y tabla). False si no hay modo real."""
    perfil = {k: row[k] for k in profiles.PERFIL_CLAVES}
    if _is_set(row.get("vintage")):
        perfil["vintage"] = int(row["vintage"])
    if _is_set(row.get("cuentas_planeadas")):
        perfil["cuentas_planeadas"] = int(row["cuentas_planeadas"])
    try:
        sheet = get_client().ficha(perfil)
    except ApiError:
        return False
    if not sheet.get("disponible"):
        return False
    st.info(sheet["frase"], icon=":material/description:")
    plotly_figures(sheet["figuras"], key=f"ficha{key}")
    if sheet.get("nota_mes"):
        st.caption(sheet["nota_mes"])
    return True


# ===== Gráficas del asistente =====
def chart_from_spec(spec: Dict[str, Any], key: str) -> None:
    """Dibuja la gráfica que devolvió la herramienta del asistente."""
    for i, fig in enumerate(charts.figures_from_spec(spec)):
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=f"{key}_{i}")
    if spec.get("nota"):
        st.caption(spec["nota"])
