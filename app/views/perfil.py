"""Evaluar un perfil: formulario guiado y resultado inmediato."""

import streamlit as st

from app.client import ApiError
from app.ui import get_client, page_header, profile_result
from src.data import profiles

page_header("Evaluar un perfil",
            "Elige las características de un perfil de adquisición para ver su riesgo de atraso, la línea esperada "
            "y qué factores pesan más en la estimación.",
            ["Elige la estrategia y el perfil", "Pulsa «Calcular»", "Lee el resultado o pregúntale al asistente"])

client = get_client()
prev = st.session_state.get("perfil") or {}


def index_of(options, value, default=0):
    return options.index(value) if value in options else default


@st.cache_data(ttl=600, show_spinner=False)
def domain(_client) -> list:
    """Combinaciones familia–segmento–producto–canal que los modelos vieron al entrenar."""
    return _client.dominio()["combinaciones"]


try:
    combos = domain(client)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    estrategias = [s for s in profiles.ESTRATEGIAS]
    estrategia = c1.selectbox("Estrategia de adquisición", estrategias,
                              index=index_of(estrategias, prev.get("estrategia"), estrategias.index("r.Reca champ")),
                              help="Define qué segmentos y rangos de score existen (familia Recalibration o DARIA).")
    familia = profiles.family_of(estrategia)
    solo_linea = estrategia in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO
    # Solo combinaciones del dominio de los modelos: con línea y riesgo, o solo línea si la
    # estrategia no es evaluable en riesgo (DARIA 2.0).
    valid = [c for c in combos if c["familia"] == familia and c["linea"] and (solo_linea or c["riesgo"])]
    segmentos = [x for x in profiles.SEGMENTOS[familia] if any(c["segmento_estrategia"] == x for c in valid)]
    segmento = c2.selectbox("Segmento", segmentos, index=index_of(segmentos, prev.get("segmento_estrategia")),
                            help=f"Segmentos de la familia {familia} con datos de entrenamiento.")
    scores = profiles.SCORES[familia]
    score = c3.selectbox("Rango de score", scores, index=index_of(scores, prev.get("rango_score"), len(scores) // 2),
                         help="Ordenados de menor a mayor score. Un score más alto suele asociarse con menos atrasos.")
    c4, c5, c6 = st.columns(3)
    en_segmento = [c for c in valid if c["segmento_estrategia"] == segmento]
    productos = [x for x in profiles.PRODUCTOS if any(c["producto"] == x for c in en_segmento)]
    producto = c4.selectbox("Producto", productos, index=index_of(productos, prev.get("producto")),
                            help="Solo los productos que se vendieron en este segmento.")
    canales = [x for x in profiles.CANALES if any(c["producto"] == producto and c["canal"] == x for c in en_segmento)]
    canal = c5.selectbox("Canal de venta", canales, index=index_of(canales, prev.get("canal")),
                         help="Solo los canales por los que se vendió este producto en este segmento.")
    edad = c6.selectbox("Edad", profiles.RANGOS_EDAD, index=index_of(profiles.RANGOS_EDAD, prev.get("rango_edad"), 1))
    st.caption(f"Solo se muestran combinaciones con historia suficiente para los modelos "
               f"({len(valid)} combinaciones de segmento, producto y canal en la familia {familia})."
               + (" DARIA 2.0 todavía no tiene 6 meses de historia: se estima la línea, no el riesgo." if solo_linea else ""))
    c7, c8, _ = st.columns(3)
    cuentas = c7.number_input("Cuentas planeadas (opcional)", min_value=0, value=0, step=50,
                              help="Si indicas cuántas cuentas se piensan colocar, se calcula el crédito total.")
    vintages = ["Sin indicar"] + [v for v in profiles.vintages() if estrategia in profiles.strategies_for_vintage(v)]
    vintage = c8.selectbox("Mes de apertura (opcional)", vintages, format_func=lambda v: v if v == "Sin indicar"
                           else f"{v % 100:02d}/{v // 100}",
                           help="Solo se usa para la estacionalidad. Sin indicar, se promedia sobre los 12 meses.")
    calcular = st.button("Calcular", type="primary")

perfil = {"estrategia": estrategia, "segmento_estrategia": segmento, "producto": producto, "canal": canal,
          "rango_edad": edad, "rango_score": score}
if calcular:
    payload = {**perfil, "cuentas_planeadas": int(cuentas) or None,
               "vintage": None if vintage == "Sin indicar" else int(vintage)}
    try:
        with st.spinner("Calculando…"):
            st.session_state["perfil_resultado"] = client.predecir([payload])["resultados"][0]
        st.session_state["perfil"] = perfil
    except ApiError as exc:
        st.error(str(exc))

result = st.session_state.get("perfil_resultado")
if result:
    with st.container(border=True):
        profile_result(result, key="perfil")
    st.markdown("**¿Quieres saber más de este perfil?**")
    b1, b2, b3 = st.columns(3)
    preguntas = [(b1, "¿Por qué tiene este riesgo?", "¿Por qué este perfil tiene riesgo alto?"),
                 (b2, "¿Qué estrategia le conviene?", "¿Qué estrategia conviene para este perfil?"),
                 (b3, "Grafica sus factores", "Grafica los factores que explican el riesgo de este perfil")]
    for col, label, question in preguntas:
        if col.button(label, use_container_width=True):
            st.session_state["pregunta_pendiente"] = question
            st.switch_page("views/asistente.py")
else:
    st.info("Elige las características y pulsa «Calcular».", icon=":material/tune:")
