"""Evaluar un perfil: con el formulario guiado o subiendo un CSV, y resultado inmediato."""

import streamlit as st

from app.client import ApiError
from app.ui import card, get_client, page_header, profile_result, show_findings
from src.data import profiles

page_header("Evaluar un perfil",
            "Elige las características de un perfil de adquisición, o sube un CSV con uno o varios, para ver su "
            "riesgo de atraso, la línea esperada y qué factores pesan más en la estimación.",
            ["Usa el formulario o sube un CSV", "Pulsa «Calcular»", "Lee el resultado o pregúntale al asistente"])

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

tab_form, tab_csv = st.tabs([":material/tune: Formulario", ":material/upload_file: Subir un CSV"])

with tab_form, card("perfil_1"):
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
    vintage = c8.selectbox("Mes de apertura", vintages, index=len(vintages) - 1,
                           format_func=lambda v: v if v == "Sin indicar"
                           else f"{v % 100:02d}/{v // 100}",
                           help="Mes y año de apertura de las cuentas. Se usa para la estacionalidad; «Sin indicar» promedia los 12 meses.")
    calcular = st.button("Calcular", type="primary")

with tab_csv, card("perfil_2"):
    st.markdown("Sube un CSV con **una fila por perfil** (las mismas columnas que la plantilla). Si trae varios, "
                "eliges cuál ver; el lote completo también queda en «Evaluar un lote» y para el asistente.")
    u1, u2 = st.columns([3, 1], gap="large")
    archivo = u1.file_uploader("Archivo de perfiles (CSV, UTF-8)", type=["csv"], key="perfil_csv")
    try:
        u2.download_button("Descargar plantilla", client.plantilla(), file_name="plantilla_perfiles.csv",
                           mime="text/csv", use_container_width=True)
        ejemplo = client.lote_ejemplo()
        if ejemplo:
            u2.download_button("Descargar un ejemplo", ejemplo, file_name="lote_ejemplo_sintetico.csv", mime="text/csv",
                               use_container_width=True, help="40 perfiles inventados para probar la carga de un CSV.")
    except ApiError as exc:
        u2.error(str(exc))
    calcular_csv = u2.button("Calcular", type="primary", key="calcular_csv", disabled=archivo is None,
                             use_container_width=True)
    if calcular_csv and archivo is not None:
        with st.spinner("Validando y calculando…"):
            try:
                ok, body = client.predecir_csv(archivo.getvalue())
            except ApiError as exc:
                ok, body = None, None
                st.error(str(exc))
        if ok is False:
            st.error(body["resumen"], icon=":material/error:")
            st.markdown("Corrige estos problemas en el archivo y vuelve a subirlo. Un archivo con errores nunca se calcula.")
            show_findings(body["hallazgos"])
        elif ok:
            # El archivo queda como lote de la sesión (página de lote y asistente) y se elige un perfil.
            st.session_state.update(resultados=body["resultados"], lote_id=body["lote_id"],
                                    perfil_csv_filas=body["resultados"], perfil_csv_elegido=None)
    filas = st.session_state.get("perfil_csv_filas")
    if filas:
        etiquetas = {r["id_perfil"]: f"{r['id_perfil']}: {r['producto']} · {r['canal']} · {r['rango_edad']} · score "
                                     f"{r['rango_score']}" for r in filas}
        elegido = st.selectbox(f"Perfil del archivo ({len(filas)} en total)", list(etiquetas), format_func=etiquetas.get)
        fila = next(r for r in filas if r["id_perfil"] == elegido)
        # Solo cambia el resultado al subir un archivo o elegir otra fila; así no pisa un cálculo del formulario.
        if calcular_csv or st.session_state.get("perfil_csv_elegido") != elegido:
            st.session_state.update(perfil_resultado=fila, perfil_csv_elegido=elegido,
                                    perfil={k: fila[k] for k in profiles.PERFIL_CLAVES})
        if len(filas) > 1:
            st.page_link("views/lote.py", label="Ver el lote completo con resumen, exportaciones y planeador",
                         icon=":material/upload_file:")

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
    with card("perfil_3"):
        profile_result(result, key="perfil")
    # Varios perfiles en una conversación: este se agrega con un nombre y el asistente lo puede comparar.
    pendientes = st.session_state.setdefault("perfiles_comparar", {})
    with st.container(border=True):
        a1, a2, a3 = st.columns([2, 1.3, 1.3], vertical_alignment="bottom")
        nombre = a1.text_input("Nombre para comparar", value=chr(65 + len(pendientes)) if len(pendientes) < 26 else "Perfil", max_chars=40, key="nombre_comparar",
                               help="Así lo llamarás en el asistente: «compara A con B».")
        if a2.button("Agregar a la comparación", icon=":material/library_add:", width="stretch",
                     disabled=len(pendientes) >= 8):
            pendientes[nombre.strip() or "Perfil"] = {k: result[k] for k in profiles.PERFIL_CLAVES}
            st.toast(f"«{nombre}» se agregó. Ve al asistente y pídele que compare los perfiles.", icon=":material/check:")
        if pendientes:
            a3.page_link("views/asistente.py", label=f"Comparar {len(pendientes)} en el asistente", icon=":material/forum:")
            st.caption("Agregados: " + ", ".join(pendientes) + ". El asistente los recibe con tu siguiente pregunta.")
    st.markdown("**¿Quieres saber más de este perfil?**")
    b1, b2, b3 = st.columns(3)
    preguntas = [(b1, "¿Por qué tiene este riesgo?", "¿Por qué este perfil tiene riesgo alto?"),
                 (b2, "¿Qué estrategia le conviene?", "¿Qué estrategia conviene para este perfil?"),
                 (b3, "Grafica sus factores", "Grafica los factores que explican el riesgo de este perfil")]
    for col, label, question in preguntas:
        if col.button(label, use_container_width=True):
            # La pregunta es sobre ESTE perfil: se agrega (si no está) y queda activo en el asistente.
            actual = {k: result[k] for k in profiles.PERFIL_CLAVES}
            todos = {**(st.session_state.get("perfiles_conversacion") or {}), **pendientes}
            nombre = next((n for n, p in todos.items() if p == actual), None)
            if nombre is None:
                nombre = next((chr(c) for c in range(65, 91) if chr(c) not in todos), "Perfil")
                pendientes[nombre] = actual
            st.session_state.update(pregunta_pendiente=question.replace("este perfil", f"el perfil {nombre}"),
                                    perfil_activo_pendiente=nombre)
            st.switch_page("views/asistente.py")
else:
    st.info("Elige las características y pulsa «Calcular», o sube un CSV. Con el resultado podrás agregarlo a la "
            "comparación de perfiles del asistente.", icon=":material/tune:")
