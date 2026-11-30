"""Comparar estrategias: r.Reca champ contra DARIA 1.6 para un perfil."""

from typing import Any, Dict

import streamlit as st

from app.client import ApiClient, ApiError
from app.ui import get_client, page_header, strategy_result

page_header("Comparar estrategias",
            "¿Con qué estrategia de adquisición se atrasan menos las cuentas de un perfil? Compara r.Reca champ y "
            "DARIA 1.6 con los clientes que se asignaron al azar a cada una (vintages 202511 a 202607).",
            ["Busca el perfil (producto · canal · edad)", "Pulsa «Comparar»", "Lee la conclusión y la diferencia"])
client = get_client()


@st.cache_data(ttl=600, show_spinner=False)
def strategy_profiles(_client: ApiClient) -> Dict[str, Any]:
    return _client.perfiles_estrategia()


try:
    data = strategy_profiles(client)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

with st.container(border=True):
    only = st.toggle("Mostrar solo perfiles que se pueden comparar", value=False)
    options = [p for p in data["perfiles"] if p["disponible"]] if only else data["perfiles"]
    st.caption(f":material/check_circle: {data['disponibles']} perfiles se pueden comparar · :material/lock: "
               f"{data['bloqueados']} no tienen cuentas en las dos estrategias. Escribe en la lista para buscar.")
    base = st.session_state.get("perfil") or {}
    keys = ("producto", "canal", "rango_edad")
    default = next((i for i, p in enumerate(options) if all(p[k] == base.get(k) for k in keys)),
                   next((i for i, p in enumerate(options) if p["disponible"]), 0))

    def label(p):
        text = f"{p['producto']} · {p['canal']} · {p['rango_edad']}"
        return f"✓  {text}  ({p['resultado']})" if p["disponible"] else f"–  {text}  (sin datos de las dos estrategias)"

    choice = st.selectbox("Perfil", options, index=default, format_func=label)
    if not choice["disponible"]:
        st.info(f"{choice['motivo']} Elige un perfil marcado con ✓.", icon=":material/lock:")
    go = st.button("Comparar", type="primary", disabled=not choice["disponible"])

if go:
    perfil = {"estrategia": "r.Reca champ", "segmento_estrategia": "Costco", "rango_score": "141-150",
              **{k: choice[k] for k in keys}}
    try:
        st.session_state["comparacion"] = client.comparar(perfil)
    except ApiError as exc:
        st.error(str(exc))

result = st.session_state.get("comparacion")
if result:
    if result["estado"] != "ok":
        st.warning(result["motivo"])
    else:
        with st.container(border=True):
            st.subheader(" · ".join(result["perfil"][k] for k in ("producto", "canal", "rango_edad")))
            strategy_result(result, key="estrategias")
