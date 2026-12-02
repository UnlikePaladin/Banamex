"""Asistente: preguntas en español con cifras verificadas y gráficas, con historial de conversaciones.

La barra lateral lista las conversaciones guardadas (src/history/store.py, vía la API): se abren con un
clic, se renombran o se borran. Cada pregunta se guarda en la conversación abierta; sin una abierta,
la API crea una nueva con la primera pregunta como título.
"""

from datetime import datetime

import streamlit as st

from app.client import ApiError
from app.ui import chart_from_spec, get_client, page_header, profile_title

page_header("Preguntar al asistente",
            "Escribe una pregunta en español. El asistente busca la cifra con una herramienta del sistema, la redacta y "
            "verifica que cada número sea real. Si pides una gráfica, la dibuja con esos mismos datos.")
client = get_client()
st.session_state.setdefault("conversacion_id", None)


# ===== Historial en la barra lateral =====
def local_time(iso: str) -> str:
    """Fecha ISO en UTC -> 'dd/mm hh:mm' en la hora de esta computadora."""
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d/%m %H:%M")
    except ValueError:
        return ""


def open_conversation(conversation_id: str) -> None:
    detail = client.conversacion(conversation_id)
    st.session_state["chat"] = [(m["pregunta"], m["respuesta"]) for m in detail["mensajes_lista"]]
    st.session_state["conversacion_id"] = conversation_id
    # Se recupera el perfil con que se preguntó por última vez (el lote no: vive solo mientras corre la API).
    perfiles = [m["perfil"] for m in detail["mensajes_lista"] if m.get("perfil")]
    if perfiles:
        st.session_state["perfil"] = perfiles[-1]


def new_conversation() -> None:
    st.session_state.update(chat=[], conversacion_id=None)


with st.sidebar:
    st.markdown("#### Conversaciones")
    st.button("Nueva conversación", icon=":material/add_comment:", type="primary", use_container_width=True,
              on_click=new_conversation)
    try:
        conversations = client.conversaciones()
    except ApiError as exc:
        conversations = []
        st.error(str(exc), icon=":material/cloud_off:")
    if not conversations:
        st.caption("Todavía no hay conversaciones guardadas. Haz una pregunta y aparecerá aquí.")
    with st.container(height=560, border=False):
        for c in conversations:
            current = c["id"] == st.session_state["conversacion_id"]
            row_open, row_menu = st.columns([5, 1], vertical_alignment="center")
            if row_open.button(c["titulo"], key=f"conv_{c['id']}", use_container_width=True,
                               type="primary" if current else "secondary",
                               help=f"{c['mensajes']} pregunta{'s' if c['mensajes'] != 1 else ''} · {local_time(c['actualizada'])}"):
                open_conversation(c["id"])
                st.rerun()
            with row_menu.popover("", icon=":material/more_vert:", use_container_width=True):
                nuevo = st.text_input("Nombre", value=c["titulo"], key=f"nombre_{c['id']}")
                if st.button("Cambiar nombre", key=f"renombrar_{c['id']}", icon=":material/edit:"):
                    client.renombrar_conversacion(c["id"], nuevo)
                    st.rerun()
                if st.button("Borrar conversación", key=f"borrar_{c['id']}", icon=":material/delete:"):
                    client.borrar_conversacion(c["id"])
                    if current:
                        new_conversation()
                    st.rerun()
    st.caption("Se guardan en esta computadora. No se guardan las filas de los lotes, solo su identificador.")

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
            reply = client.chat(question, perfil, lote, st.session_state["conversacion_id"])
            st.session_state["chat"].append((question, reply))
            is_new = st.session_state["conversacion_id"] is None
            st.session_state["conversacion_id"] = reply.get("conversacion_id")
        except ApiError as exc:
            st.error(str(exc))
        else:
            if is_new:
                st.rerun()  # para que la conversación nueva aparezca en la barra lateral

ESTADO = {"respondida": ":material/verified: Respuesta verificada",
          "abstenida": ":material/block: No hay datos suficientes para responder",
          "no_soportada": ":material/help: Fuera de lo que puedo responder"}
for i, (q, r) in enumerate(reversed(st.session_state["chat"])):
    with st.chat_message("user", avatar=":material/person:"):
        st.write(q)
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.caption(ESTADO.get(r["estado"], r["estado"]))
        st.write(r["respuesta"])
        for example in r.get("consultas_disponibles", []):
            st.write("• " + example)
        if r.get("grafica"):
            chart_from_spec(r["grafica"], key=f"chat{len(st.session_state['chat']) - i}")
        if r.get("simulado"):
            st.caption("Respuesta con datos simulados.")
        if r.get("funcion"):
            with st.expander("De dónde sale esta respuesta"):
                st.markdown(f"Herramienta **{r['funcion']}** con parámetros `{r['parametros']}`.")
                st.markdown("Versiones: " + ", ".join(f"{k} = {v}" for k, v in r["versiones"].items()))
                barrera = r["barrera"]
                st.markdown("Barrera de cifras: " + ("el texto del modelo pasó la revisión." if barrera["aprobada"]
                            else "se mostró la respuesta de plantilla con los datos verificados."))
