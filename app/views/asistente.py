"""Asistente: preguntas en español con cifras verificadas y gráficas."""

import streamlit as st

from app.client import ApiError
from app.ui import chart_from_spec, get_client, page_header, profile_title

page_header("Preguntar al asistente",
            "Escribe una pregunta en español. El asistente busca la cifra con una herramienta del sistema, la redacta y "
            "verifica que cada número sea real. Si pides una gráfica, la dibuja con esos mismos datos.")
client = get_client()
perfil, lote = st.session_state.get("perfil"), st.session_state.get("lote_id")
contexto = (f"Perfil en uso: <b>{profile_title(perfil)}</b>" if perfil else
            "Sin perfil en uso: elígelo en «Evaluar un perfil» para preguntar por él.")
contexto += f" · Lote: <b>{lote}</b>" if lote else ""
st.markdown(f"<div class='contexto'>{contexto}</div>", unsafe_allow_html=True)

GRUPOS = {
    "Sobre un perfil": ["¿Por qué este perfil tiene riesgo alto?", "¿Qué estrategia conviene para este perfil?",
                        "Grafica los factores que explican el riesgo de este perfil"],
    "Sobre la cartera": ["Compara Costco con Home Depot en Over30",
                         "Grafica la evolución de Over30 en la vintage 202506",
                         "Muestra en una gráfica cómo se relaciona el canal con el impago"],
    "Definiciones y lote": ["¿Qué significa GCL?", "¿Qué es el MOB?", "Resume los resultados del lote"],
}
with st.expander("Ideas de preguntas", expanded=not st.session_state["chat"]):
    cols = st.columns(3)
    for col, (grupo, preguntas) in zip(cols, GRUPOS.items()):
        col.markdown(f"**{grupo}**")
        for q in preguntas:
            if col.button(q, key=f"ej_{q}", use_container_width=True):
                st.session_state["pregunta_pendiente"] = q

typed = st.chat_input("Escribe tu pregunta")
question = typed or st.session_state.pop("pregunta_pendiente", None)
if question:
    with st.spinner("Buscando la evidencia y redactando…"):
        try:
            st.session_state["chat"].append((question, client.chat(question, perfil, lote)))
        except ApiError as exc:
            st.error(str(exc))

ESTADO = {"respondida": ":material/verified: Respuesta verificada",
          "abstenida": ":material/block: No hay datos suficientes para responder",
          "no_soportada": ":material/help: Fuera de lo que puedo responder"}
for i, (q, r) in enumerate(reversed(st.session_state["chat"])):
    with st.chat_message("user", avatar=":material/person:"):
        st.write(q)
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.caption(ESTADO.get(r["estado"], r["estado"]))
        st.write(r["respuesta"])
        for example in r["consultas_disponibles"]:
            st.write("• " + example)
        if r.get("grafica"):
            chart_from_spec(r["grafica"], key=f"chat{len(st.session_state['chat']) - i}")
        if r["simulado"]:
            st.caption("Respuesta con datos simulados.")
        if r["funcion"]:
            with st.expander("De dónde sale esta respuesta"):
                st.markdown(f"Herramienta **{r['funcion']}** con parámetros `{r['parametros']}`.")
                st.markdown("Versiones: " + ", ".join(f"{k} = {v}" for k, v in r["versiones"].items()))
                barrera = r["barrera"]
                st.markdown("Barrera de cifras: " + ("el texto del modelo pasó la revisión." if barrera["aprobada"]
                            else "se mostró la respuesta de plantilla con los datos verificados."))
