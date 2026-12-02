"""Asistente: preguntas en español con cifras verificadas y gráficas, con historial de conversaciones.

Diseño de la página (como una aplicación de chat, todo dentro de la página):
    - Columna izquierda: «Conversaciones», con «Nueva conversación» y la lista guardada
      (src/history/store.py, vía la API). Cada una se abre con un clic.
    - Columna derecha: la conversación abierta en un solo panel: título, ideas y menú (renombrar o borrar) arriba, mensajes en
      orden (la más reciente abajo, con desplazamiento) y la caja de pregunta debajo de ellos.
Cada pregunta se guarda en la conversación abierta; sin una abierta, la API crea una nueva con la
primera pregunta como título.
"""

import html
from datetime import datetime

import streamlit as st

from app.client import ApiError
from app.ui import card, chart_from_spec, get_client, page_header, profile_title

page_header("Asistente", "Cifras verificadas en español, con gráficas hechas con los mismos datos.", compact=True)
# Esta página usa todo el ancho y el alto de la ventana: la conversación llena la pantalla.
st.html("""<style>
  .block-container { max-width: 1680px; padding-bottom: 0.5rem; }
  /* Streamlit fija el alto en el contenedor y en su envoltura (también como flex-basis): se cambian por
     uno que depende del alto de la ventana. */
  :root { --alto-mensajes: max(380px, calc(100vh - 400px)); --alto-lista: calc(var(--alto-mensajes) - 10px); }
  [data-testid="stLayoutWrapper"]:has(> .st-key-mensajes), .st-key-mensajes {
      height: var(--alto-mensajes) !important; flex: 0 0 var(--alto-mensajes) !important; }
  [data-testid="stLayoutWrapper"]:has(> .st-key-historial), .st-key-historial {
      height: var(--alto-lista) !important; flex: 0 0 var(--alto-lista) !important; }
  .st-key-mensajes [data-testid="stChatMessage"] p, .st-key-mensajes [data-testid="stChatMessage"] li { font-size: 1.04rem; }
  .pie { margin-top: 0.8rem; }
</style>""")
client = get_client()
st.session_state.setdefault("conversacion_id", None)
# Pregunta en curso. Mientras llega la respuesta, los controles de la página quedan desactivados: en
# Streamlit cualquier clic vuelve a correr la página y cortaba la espera (la pregunta se perdía).
EN_CURSO = st.session_state.get("en_curso")
BUSY = EN_CURSO is not None

ALTURA = 540  # alto inicial de la lista y de los mensajes; el CSS de arriba lo ajusta al alto de la ventana
GRUPOS = {
    "Sobre un perfil": ["¿Por qué este perfil tiene riesgo alto?", "¿Qué estrategia conviene para este perfil?",
                        "Grafica los factores que explican el riesgo de este perfil"],
    "Sobre la cartera": ["Compara Costco con Home Depot en Over30",
                         "Grafica la evolución de Over30 en la vintage 202506",
                         "Muestra en una gráfica cómo se relaciona el canal con el impago"],
    "Definiciones y lote": ["¿Qué significa GCL?", "¿Qué términos hay en el glosario?", "Resume los resultados del lote"],
}
ESTADO = {"respondida": ":material/verified: Respuesta verificada",
          "abstenida": ":material/block: No hay datos suficientes para responder",
          "no_soportada": ":material/help: Fuera de lo que puedo responder",
          "conversacion": ":material/chat: Conversación (sin cifras nuevas)"}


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
    # Perfiles con nombre de la conversación (los guarda el agente; aquí solo se muestran).
    last = detail["mensajes_lista"][-1]["respuesta"] if detail["mensajes_lista"] else {}
    st.session_state["perfiles_conversacion"] = last.get("perfiles") or {}
    st.session_state["perfil_activo_pendiente"] = last.get("perfil_activo")


def new_conversation() -> None:
    st.session_state.update(chat=[], conversacion_id=None, perfiles_conversacion={}, perfiles_comparar={})
    st.session_state.pop("perfil_activo", None)


def ask(question: str) -> None:
    st.session_state["pregunta_pendiente"] = question


def suggestions(columns: int) -> None:
    """Preguntas de ejemplo agrupadas; un clic la envía."""
    cols = st.columns(columns)
    for i, (grupo, preguntas) in enumerate(GRUPOS.items()):
        col = cols[i % columns]
        col.markdown(f"**{grupo}**")
        for q in preguntas:
            col.button(q, key=f"ej_{q}", use_container_width=True, on_click=ask, args=(q,), disabled=BUSY)


def user_bubble(text: str) -> None:
    """Pregunta del usuario; la clase pregunta-usuario le da su burbuja (app/ui.py)."""
    st.markdown(f"<div class='pregunta-usuario'>{html.escape(text)}</div>", unsafe_allow_html=True)


def show_answer(r: dict, key: str) -> None:
    if r.get("compactacion"):
        # Aviso de compactación: el agente resumió lo más antiguo para seguir recordándolo.
        with st.expander(":material/compress: Se resumió la parte más antigua de la conversación para que el "
                         "asistente la siga recordando"):
            st.caption("La conversación completa sigue aquí; el asistente ahora recuerda lo más antiguo por este "
                       "resumen, sin cifras.")
            st.write(r["compactacion"]["resumen"])
    st.caption(ESTADO.get(r["estado"], r["estado"]))
    # «$23,196»: sin escapar, Streamlit lo toma como fórmula matemática.
    st.markdown(r["respuesta"].replace("$", "\\$"))
    for example in r.get("consultas_disponibles", []):
        st.write("• " + example)
    if r.get("grafica"):
        # Abierta solo si se pidió; si no, a un clic, para que no estorbe en respuestas que no la necesitan.
        if r.get("grafica_pedida", True):
            chart_from_spec(r["grafica"], key=key)
        else:
            with st.expander("Ver gráfica", icon=":material/bar_chart:"):
                chart_from_spec(r["grafica"], key=key)
    if r.get("simulado"):
        st.caption("Respuesta con datos simulados.")
    if r.get("funcion"):
        with st.expander("De dónde sale esta respuesta"):
            usadas = r.get("herramientas") or [{"funcion": r["funcion"], "parametros": r["parametros"], "estado": "ok"}]
            for h in usadas:
                st.markdown(f"Herramienta **{h['funcion']}** con parámetros `{h['parametros']}` ({h['estado']}).")
            st.markdown("Versiones: " + ", ".join(f"{k} = {v}" for k, v in r["versiones"].items()))
            st.markdown("Barrera de cifras: " + ("el texto del modelo pasó la revisión." if r["barrera"]["aprobada"]
                        else "se mostró la respuesta de plantilla con los datos verificados."))


try:
    conversations = client.conversaciones()
    history_error = None
except ApiError as exc:
    conversations, history_error = [], str(exc)
# Un enlace con ?c=<id> abre esa conversación (sirve para volver a ella o compartirla en esta computadora).
link_id = st.query_params.get("c")
if link_id and link_id != st.session_state["conversacion_id"] and any(c["id"] == link_id for c in conversations):
    open_conversation(link_id)
# Si la espera se cortó (por ejemplo, al cambiar de página), la API igual terminó y guardó el turno:
# se recupera del historial en vez de perder la pregunta.
if BUSY and EN_CURSO.get("estado") == "enviando":
    candidates = [st.session_state["conversacion_id"]] if st.session_state["conversacion_id"] else \
        [c["id"] for c in conversations[:1]]
    recovered = False
    for cid in candidates:
        try:
            detail = client.conversacion(cid)
        except ApiError:
            continue
        if detail["mensajes_lista"] and detail["mensajes_lista"][-1]["pregunta"] == EN_CURSO["q"]:
            open_conversation(cid)
            recovered = True
    st.session_state.pop("en_curso", None)
    EN_CURSO, BUSY = None, False
    if not recovered:
        st.warning("Una pregunta se interrumpió antes de recibir la respuesta. Vuelve a enviarla.",
                   icon=":material/replay:")
current_id = st.session_state["conversacion_id"]
current = next((c for c in conversations if c["id"] == current_id), None)

col_list, col_chat = st.columns([1, 4], gap="medium")

# ===== Columna izquierda: conversaciones guardadas =====
with col_list, card("panel_conversaciones"):
    st.markdown("**Conversaciones**")
    st.button("Nueva conversación", icon=":material/add_comment:", type="primary", use_container_width=True, disabled=BUSY,
              on_click=new_conversation, key="nueva_conversacion")
    if history_error:
        st.error(history_error, icon=":material/cloud_off:")
    with st.container(height=ALTURA + 12, border=False, key="historial"):
        if not conversations:
            st.caption("Aquí aparecerán tus conversaciones. Haz una pregunta para empezar la primera.")
        for c in conversations:
            is_current = c["id"] == current_id
            # Sin tooltip (help): dentro del contenedor con desplazamiento, los de Streamlit se quedaban pegados.
            # El número de preguntas y la fecha se ven en la cabecera de la conversación abierta.
            if st.button(c["titulo"], key=f"conv_{c['id']}", width="stretch", disabled=BUSY,
                         type="primary" if is_current else "tertiary"):
                open_conversation(c["id"])
                st.rerun()
    st.caption(":material/lock: Se guardan en esta computadora, sin las filas de los lotes.")

# ===== Columna derecha: la conversación abierta =====
with col_chat, card("panel_chat"):
    head, ideas, menu = st.columns([6, 1.3, 0.5], vertical_alignment="center", gap="small")
    head.markdown(f"**{current['titulo'] if current else 'Nueva conversación'}**")
    if current:
        head.caption(f"{current['mensajes']} pregunta{'s' if current['mensajes'] != 1 else ''} · "
                     f"última el {local_time(current['actualizada'])}")
    if st.session_state["chat"]:
        with ideas.popover("Ideas", icon=":material/lightbulb:", width="stretch", disabled=BUSY):
            suggestions(1)
    if current:
        # Renombrar o borrar actúa sobre la conversación abierta.
        with menu.popover("", icon=":material/more_vert:", width="stretch", help="Renombrar o borrar", disabled=BUSY):
            nuevo = st.text_input("Nombre", value=current["titulo"], key=f"nombre_{current['id']}")
            if st.button("Cambiar nombre", key=f"renombrar_{current['id']}", icon=":material/edit:"):
                client.renombrar_conversacion(current["id"], nuevo)
                st.rerun()
            if st.button("Borrar conversación", key=f"borrar_{current['id']}", icon=":material/delete:"):
                client.borrar_conversacion(current["id"])
                new_conversation()
                st.rerun()
    perfil, lote = st.session_state.get("perfil"), st.session_state.get("lote_id")
    # Perfiles con nombre: los de la conversación y los agregados que aún no se envían. Una etiqueta por
    # perfil; la elegida es el perfil activo, el que usa el asistente cuando la pregunta no nombra otro.
    en_conversacion = st.session_state.get("perfiles_conversacion") or {}
    pendientes = st.session_state.setdefault("perfiles_comparar", {})
    todos = {**en_conversacion, **pendientes}
    nombres = list(dict.fromkeys(list(en_conversacion) + list(pendientes)))
    if st.session_state.get("perfil_activo_pendiente") in nombres:
        st.session_state["perfil_activo"] = st.session_state.pop("perfil_activo_pendiente")
    if nombres and st.session_state.get("perfil_activo") not in nombres:
        st.session_state["perfil_activo"] = nombres[0]
    c_pills, c_add, c_cmp = st.columns([4.2, 1.3, 1.5], vertical_alignment="bottom", gap="small")
    with c_pills:
        if nombres:
            st.pills("Perfil activo (el asistente usa este si no nombras otro)", nombres, selection_mode="single", disabled=BUSY,
                     required=True, key="perfil_activo")
        else:
            st.markdown("<div class='chips-perfiles'><span class='chips-titulo'>Perfiles:</span>"
                        "<span class='chips-vacio'>ninguno todavía; agrégalos o descríbelos en tu pregunta</span></div>",
                        unsafe_allow_html=True)
    activo = st.session_state.get("perfil_activo")
    contexto = (f":material/person: **{activo}**: {profile_title(todos[activo])}" if activo in todos else
                (f":material/person: Perfil calculado: {profile_title(perfil)} (se agrega como «A» con tu primera pregunta)"
                 if perfil and not st.session_state["chat"] else ":material/person_off: Sin perfil activo."))
    contexto += f" · :material/upload_file: Lote: **{lote}**" if lote else ""
    with c_add.popover("Agregar", icon=":material/library_add:", width="stretch", disabled=BUSY):
        if perfil:
            st.markdown(f"**Perfil calculado:** {profile_title(perfil)}")
            libre = next((chr(c) for c in range(65, 91) if chr(c) not in todos), "Perfil")
            nombre = st.text_input("Nombre", value=libre, max_chars=40, key="nombre_perfil_chat")
            if st.button("Agregar este perfil", icon=":material/add:", key="agregar_perfil_chat",
                         disabled=len(nombres) >= 8):
                nombre = nombre.strip() or libre
                pendientes[nombre] = dict(perfil)
                st.session_state["perfil_activo_pendiente"] = nombre
                st.rerun()
        else:
            st.caption("Todavía no hay un perfil calculado.")
        st.page_link("views/perfil.py", label="Crear o calcular uno en «Evaluar un perfil»", icon=":material/calculate:")
        st.caption("También puedes escribirlo: «guarda A: r.Reca champ, Costco por Costco, 25 a 30, score 141-150» o "
                   "«crea B igual que A pero mayores de 30».")
    c_cmp.button("Comparar", icon=":material/compare:", width="stretch", on_click=ask, disabled=BUSY or len(nombres) < 2,
                 args=("Compara los perfiles " + ", ".join(nombres[:5]),), key="comparar_perfiles",
                 help="Necesitas al menos dos perfiles." if len(nombres) < 2 else None)
    st.caption(contexto)

    messages = st.container(height=ALTURA, border=True, key="mensajes", autoscroll=True)
    with messages:
        if not st.session_state["chat"]:
            st.markdown("<div class='chat-vacio'><b>Empieza con una pregunta</b><br>Escríbela abajo o elige una "
                        "de estas.</div>", unsafe_allow_html=True)
            suggestions(3)
        for i, (q, r) in enumerate(st.session_state["chat"], start=1):
            with st.chat_message("user", avatar=":material/person:"):
                user_bubble(q)
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                show_answer(r, key=f"chat{i}")

    typed = st.chat_input("Esperando la respuesta…" if BUSY else "Escribe tu pregunta y pulsa Enter", key="pregunta",
                          disabled=BUSY)

# Dos pasos: (1) la pregunta nueva se guarda y la página se vuelve a dibujar con los controles desactivados;
# (2) en esa segunda pasada se pide la respuesta. Así un clic durante la espera no la corta.
question = typed or st.session_state.pop("pregunta_pendiente", None)
if question and not BUSY:
    st.session_state["en_curso"] = {"q": question, "estado": "pendiente"}
    st.rerun()
if BUSY and EN_CURSO.get("estado") == "pendiente":
    question = EN_CURSO["q"]
    EN_CURSO["estado"] = "enviando"
    # La pregunta se ve de inmediato en la conversación mientras llega la respuesta.
    with messages:
        with st.chat_message("user", avatar=":material/person:"):
            user_bubble(question)
        with st.chat_message("assistant", avatar=":material/smart_toy:"), st.spinner("Buscando la evidencia y redactando…"):
            try:
                reply = client.chat(question, perfil, lote, current_id, st.session_state.get("perfiles_comparar"),
                                    st.session_state.get("perfil_activo"))
            except ApiError as exc:
                reply = None
                st.session_state.pop("en_curso", None)
                st.error(str(exc))
    if reply is not None:
        st.session_state.pop("en_curso", None)
        st.session_state["chat"].append((question, reply))
        # Los perfiles agregados ya quedaron en la conversación (estado del agente).
        st.session_state.update(perfiles_comparar={}, perfiles_conversacion=reply.get("perfiles") or {})
        # El widget de etiquetas ya existe en esta ejecución: el activo nuevo se aplica en la siguiente.
        st.session_state["perfil_activo_pendiente"] = reply.get("perfil_activo")
        st.session_state["conversacion_id"] = reply.get("conversacion_id")
        st.rerun()  # para ordenar la lista de conversaciones y dibujar la respuesta con las demás
