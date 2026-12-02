# Contrato: servicio de chat

> **Estado:** en uso por los dos frentes. Cambiarlo requiere acuerdo de ambos.
> **Lado que implementa:** Ernesto (`src/assistant/agent.py`, agente de LangGraph; `src/assistant/chat.py`, flujo fijo de respaldo; Fase 5B). **Lados que lo usan:** la API (`api/`) y la app (`app/`), Fase 4.
> **Depende de:** [evidencia.md](evidencia.md) (formato del paquete de evidencia).

El chat es un agente conversacional (LangGraph): recibe una pregunta en español dentro de una conversación, recuerda los turnos anteriores y decide si contesta directo (saludos, qué puede hacer) o si llama a una o varias herramientas, una por consulta del catálogo (C1 a C7). Las cifras solo salen de las herramientas, y la barrera numérica revisa el texto final. **Nunca** calcula cifras por su cuenta. Si el modelo de lenguaje no responde, la API usa el flujo fijo (clasificador por reglas y respuesta de plantilla), con el mismo formato de salida.

---

## 1. Entrada

```json
{
  "pregunta": "¿Por qué este perfil tiene riesgo alto?",
  "perfil": {
    "estrategia": "r.Reca champ",
    "segmento_estrategia": "Costco",
    "producto": "Costco",
    "canal": "Costco",
    "rango_edad": "02| Young 25-30",
    "rango_score": "141-150"
  },
  "lote_id": null
}
```

| Campo | Tipo | Obligatorio | Qué contiene |
|---|---|---|---|
| `pregunta` | texto | Sí | La pregunta del usuario, en lenguaje natural. |
| `perfil` | objeto o `null` | No | El perfil en sesión, con las claves de `perfil` en [evidencia.md](evidencia.md#parámetros). Lo usan C1 y C4 cuando la pregunta no trae el perfil. |
| `lote_id` | texto o `null` | No | El lote cargado en sesión. Lo usa C6. |
| `conversacion_id` | texto o `null` | No | Conversación del historial donde se guarda el turno. Sin ella, la API crea una nueva y la devuelve. Con ella, el chat entiende seguimientos: «¿puedes darme más detalle?» repite la consulta del turno anterior y redacta con toda su evidencia; «¿y NCL?» / «¿y la 202507?» la repite con el valor nuevo. Los seguimientos pasan por el mismo filtro de inyección, la misma evidencia y la misma barrera numérica. |
| `perfiles` | objeto o `null` | No | `perfil` (el calculado en «Evaluar un perfil») solo se agrega como «A» si la conversación todavía no tiene perfiles. Perfiles con nombre que se agregan a la conversación (`{"A": {perfil}, …}`, hasta 8), por ejemplo desde «Agregar a la comparación». El agente también los crea con `fijar_perfil`. |
| `perfil_activo` | texto o `null` | No | Perfil que el usuario eligió como activo (una etiqueta de la interfaz). Sin él se queda el que había. |
| `guardar` | booleano | No | `true` por defecto; `false` para no guardar el turno en el historial. |

---

## 2. Salida

```json
{
  "respuesta": "La tasa de impago estimada a 6 meses para este perfil es 8.7%, nivel de riesgo Alto. ...",
  "estado": "respondida",
  "consulta_id": "C1",
  "funcion": "evidence.explain_profile",
  "parametros": {"perfil": {"estrategia": "r.Reca champ", "...": "..."}},
  "versiones": {"modelo_s3": "s3/simulado", "datos_sha256": "simulado", "horizonte_mob": 6},
  "estado_evidencia": "ok",
  "motivo": null,
  "barrera": {"aprobada": true, "cifras_sin_respaldo": [], "uso_plantilla": false},
  "consultas_disponibles": [],
  "simulado": true
}
```

| Campo | Tipo | Qué contiene |
|---|---|---|
| `respuesta` | texto | El texto que ve el usuario, en español claro. Si la barrera rechaza el texto redactado, es la respuesta de plantilla con los datos verificados. |
| `estado` | texto | `respondida`, `abstenida`, `no_soportada` o `conversacion` (ver §3). |
| `consulta_id` | texto o `null` | `C1` a `C7` (la última herramienta con evidencia del turno); `null` si no se llamó ninguna. |
| `funcion` | texto o `null` | La función de evidencia usada (`evidence.<nombre>`). |
| `parametros` | objeto | Los parámetros con los que se pidió la evidencia (ya validados contra los catálogos). |
| `versiones` | objeto | Copia de `versiones` del paquete de evidencia. La app las muestra en cada respuesta. |
| `estado_evidencia` | texto o `null` | Copia de `estado` del paquete (`ok`, `no_evaluable`, `sin_evidencia`); `null` si no se pidió evidencia. |
| `motivo` | texto o `null` | Por qué el chat se abstuvo o no pudo responder. |
| `barrera` | objeto | `aprobada` (si el texto redactado pasó), `cifras_sin_respaldo` (las cifras rechazadas, como texto) y `uso_plantilla` (si se mostró la respuesta de plantilla). |
| `consultas_disponibles` | lista | Solo con `no_soportada`: ejemplos de lo que sí se puede preguntar (uno por consulta del catálogo). |
| `simulado` | booleano | Copia de `simulado` del paquete; la app avisa cuando la respuesta usa datos simulados. |
| `conversacion_id` | texto o `null` | Conversación donde quedó guardado el turno; `null` si se pidió `guardar = false`. |
| `herramientas` | lista | Herramientas que llamó el agente en este turno, en orden: `{"funcion", "parametros", "estado"}` (`estado` del paquete, o `error` si los parámetros no pasaron la validación). Vacía si contestó sin herramientas o con el flujo fijo. |
| `perfiles` | objeto | Perfiles con nombre de la conversación después del turno (solo campos del catálogo, sin cifras). |
| `perfil_activo` | texto o `null` | El perfil que usan las herramientas cuando la pregunta no nombra otro (la etiqueta elegida en la interfaz). |
| `grafica_pedida` | booleano | `true` si la pregunta pidió una gráfica («grafica…», «muéstrame en una gráfica…»). La app abre la gráfica solo entonces; si no, la deja en «Ver gráfica». |
| `compactacion` | objeto o `null` | Si en este turno el agente resumió la parte más antigua de la conversación (la memoria pasó del presupuesto: `fraccion_historial` × `num_ctx`): `{"resumen": texto}`. La app lo avisa y muestra el resumen. `null` si no hubo compactación. |
| `grafica` | objeto o `null` | Gráfica que acompaña la respuesta, generada por la herramienta `src/assistant/charts.py` **solo con `cifras` y `tablas` del paquete** (tipos `factores`, `barras`, `linea`, `estrategia`). `null` si la consulta no tiene gráfica (C7) o el chat no respondió. *Agregado al integrar las Fases 1–3.* |

---

## 3. Estados

| Estado | Cuándo | Qué muestra |
|---|---|---|
| `respondida` | La pregunta corresponde a una consulta del catálogo y la evidencia tiene `estado = "ok"`. | El texto redactado si pasó la barrera; si no, la respuesta de plantilla (`barrera.uso_plantilla = true`). |
| `abstenida` | La evidencia tiene `estado` `no_evaluable` o `sin_evidencia`; los parámetros faltan o no se pudieron validar; los datos son raros (fuera de dominio, sin historia, o el monitoreo marca el modelo publicado para reentrenar); o el asistente no tiene certeza total de lo que diría. | Que no puede dar una respuesta adecuada y el `motivo` en lenguaje claro, sin cifras. |
| `conversacion` | El agente contestó sin herramientas: saludos, qué puede hacer, cómo usar la herramienta, aclaraciones, o una respuesta con cifras que ya estaban en la conversación (pasan por la barrera contra los resultados anteriores). | El texto del agente. Si traía cifras sin respaldo, se cambia a `no_soportada`. |
| `no_soportada` | El clasificador no ubica la pregunta con certeza en una consulta del catálogo (incluidas las ambiguas, las que piden algo que la herramienta no hace y los intentos de inyección de instrucciones). | Un mensaje breve y la lista `consultas_disponibles`. |

**Regla de certeza (CLAUDE.md §4.13):** el asistente no alucina. Ante la duda, se abstiene con su motivo; abstenerse bien cuenta como una respuesta correcta y adivinar nunca. Una cifra con confianza Baja sí se puede dar, con su confianza escrita junto. Si el monitoreo marca el modelo publicado como "Revisar" (no "Reentrenar"), el asistente responde y agrega un aviso con el motivo.

---

## 4. Ejemplos

**Abstenida (DARIA 2.0 no es evaluable en riesgo):**

```json
{
  "respuesta": "No puedo estimar el riesgo de este perfil: DARIA 2.0 solo tiene MOB 0 y 1, así que todavía no hay desempeño de riesgo a 6 meses.",
  "estado": "abstenida",
  "consulta_id": "C1",
  "funcion": "evidence.explain_profile",
  "parametros": {"perfil": {"estrategia": "DARIA 2.0", "...": "..."}},
  "versiones": {"modelo_s1": "s1/simulado", "modelo_s3": "s3/simulado", "datos_sha256": "simulado", "horizonte_mob": 6},
  "estado_evidencia": "no_evaluable",
  "motivo": "DARIA 2.0 solo tiene MOB 0 y 1: tiene línea asignada pero todavía no hay desempeño de riesgo a 6 meses.",
  "barrera": {"aprobada": true, "cifras_sin_respaldo": [], "uso_plantilla": false},
  "consultas_disponibles": [],
  "simulado": true
}
```

**No soportada:**

```json
{
  "respuesta": "Esa pregunta está fuera de lo que puedo responder. Puedes preguntarme, por ejemplo:",
  "estado": "no_soportada",
  "consulta_id": null,
  "funcion": null,
  "parametros": {},
  "versiones": {},
  "estado_evidencia": null,
  "motivo": "La pregunta no corresponde a ninguna consulta del catálogo.",
  "barrera": {"aprobada": true, "cifras_sin_respaldo": [], "uso_plantilla": false},
  "consultas_disponibles": [
    "¿Por qué este perfil tiene riesgo alto?",
    "¿Cómo afecta el canal a la tasa de impago?",
    "Compara Costco con Home Depot en Over30",
    "¿Qué estrategia conviene para este perfil?",
    "¿Cómo evoluciona Over30 en la vintage 202506?",
    "Resume los resultados del lote",
    "¿Qué significa GCL?"
  ],
  "simulado": false
}
```

---

## 5. Pendiente de acordar

- Si la respuesta incluye las `tablas` del paquete para que la app las muestre, o solo el texto.
- El tiempo máximo de espera de Ollama (`ollama.timeout_seconds` en `configs/config.json`) y qué responde el chat si se agota.
- ~~Si se guarda un historial de la conversación.~~ **Decidido:** sí, en la API (`src/history/store.py`, SQLite local por ahora; PostgreSQL con contenedores). Se guarda cada turno con la respuesta completa (incluida la gráfica), el perfil en uso y el `lote_id`, **nunca las filas del lote**. Servicios: `GET/POST /conversaciones`, `GET/PATCH/DELETE /conversaciones/{id}`.
