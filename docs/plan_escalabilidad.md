# Plan de escalabilidad

> **Estado:** plan. Está implementada la fase E1 (historial de conversaciones y memoria del agente, en local con SQLite). Las fases E2 a E5 están solo escritas.
> **Qué describe:** cómo pasar de la instalación local actual (un proceso de API, uno de interfaz y Ollama en la misma computadora) a contenedores que se puedan replicar, y cómo cambiar el modelo de lenguaje por un servicio administrado (por ejemplo Amazon Bedrock).
> **Responsable:** Ernesto (frente de la API, la app y el asistente). Lo que toque los artefactos de Luis se acuerda con él.
> **Regla que se mantiene:** nada puede depender de Docker (CLAUDE.md §4.4). Todo debe seguir corriendo con `python -m venv` + `pip install`; Docker es una forma más de levantarlo.

---

## 1. Punto de partida

| Pieza | Hoy | Qué la limita para escalar |
|---|---|---|
| Interfaz | Streamlit en `127.0.0.1:8501` (`app/`) | Las sesiones viven en el proceso: con varias copias, cada usuario debe quedarse en la misma |
| API | FastAPI + uvicorn en `127.0.0.1:8000` (`api/`) | Los lotes cargados viven en memoria (`src/evidence/batches.py` y `ruled_by_batch` en `api/main.py`): solo los ve la copia que los recibió |
| Agente | Grafo de LangGraph (`src/assistant/agent.py`): modelo ⇄ herramientas C1–C7, con compactación del historial | Corre dentro de la API; escala con ella |
| Memoria del agente | Checkpointer de LangGraph en SQLite (`data/historial/agente.db`), una conversación por `thread_id` | Un archivo local: varias copias de la API no deben escribirlo a la vez |
| Historial que ve la interfaz | SQLAlchemy con SQLite (`data/historial/conversaciones.db`, `src/history/store.py`) | Igual: un archivo local |
| Modelo de lenguaje | Ollama local (`llama3.1:8b`), de 6 a 10 s por respuesta del agente (una o dos llamadas al modelo) | Es el cuello de botella: una sola instancia y sin GPU |
| Base documental | Chroma persistente en `data/chroma/` | Un archivo local: varias copias no deben escribirlo a la vez |
| Modelos y reportes | Archivos de Luis en `models/`, `data/processed/`, `reports/` | Solo lectura; no limitan, pero hay que llevarlos a cada copia |

## 2. Cómo está armado el asistente

- **Orquestación con LangGraph.** `build_graph()` compila un `StateGraph` con tres nodos: `compactar` → `agente` (el modelo con las siete herramientas enlazadas) ⇄ `herramientas` (`ToolNode`). El modelo decide si contesta directo (saludos, qué puede hacer, aclaraciones) o si llama una o varias herramientas, y ve la conversación completa, incluidos los resultados de las herramientas de turnos anteriores.
- **Herramientas.** Cada una corresponde a una consulta del catálogo (C1–C7). Antes de pedir la evidencia valida los parámetros que pidió el modelo contra los catálogos (`intent.resolve_parameters`); después valida el paquete contra el contrato. El paquete completo queda como *artifact* del mensaje de la herramienta.
- **Barreras (no cambian con la escala).** Filtro de inyección antes del grafo; barrera numérica sobre el texto final, contra todo lo que devolvieron las herramientas en la conversación; abstención si todas las herramientas de un turno se abstienen; respuesta de plantilla si el texto no pasa. La memoria guarda lo que vio el usuario, no el borrador rechazado.
- **Memoria y compactación.** El checkpointer guarda el estado de cada conversación (`thread_id` = `conversacion_id`). Cuando el historial pasa del presupuesto (`asistente.fraccion_historial` × `asistente.num_ctx`, hoy 0.4 × 8192), el nodo `compactar` resume los turnos más viejos con el mismo modelo y los quita del estado (`RemoveMessage`); el resumen va en el mensaje de sistema. La respuesta de ese turno trae `compactacion` y la interfaz lo avisa con el resumen. Al cambiar de modelo basta con ajustar `num_ctx`.
- **Respaldo.** Si Ollama no responde, la API usa el flujo fijo (`src/assistant/chat.py`: clasificador por reglas y plantilla).

**Lo que ya está abstraído para cambiar de proveedor:**
- **Modelo de chat.** El grafo recibe cualquier `BaseChatModel` de LangChain con `bind_tools`; hoy es `ChatOllama` (`agent.make_chat_model`). Las pruebas pasan un modelo falso guionizado.
- **Memoria.** El grafo recibe cualquier checkpointer de LangGraph (`agent.make_checkpointer`); hoy `SqliteSaver`.
- **Embeddings del RAG.** Una sola clase, `OllamaPrefixedEmbedding` en `src/rag/index.py`, con la interfaz `EmbeddingFunction` de Chroma.
- **Evidencia y predicción.** `evidence_mode` y `prediction_mode` eligen entre ejemplos y datos reales.
- **Configuración.** Hosts, puertos y modelos salen de `configs/config.json`, con sobrescritura por variables de entorno (`OLLAMA_HOST`, `OLLAMA_MODEL`, `DATABASE_URL`, `BANAMEX_*_MODE`).

## 3. Historial y memoria (fase E1, implementada en local)

Son dos cosas distintas que se guardan juntas:

| Qué | Para qué | Dónde (local) | Con contenedores |
|---|---|---|---|
| Historial de conversaciones (`src/history/store.py`) | Lo que lista y reabre la interfaz: título, preguntas, respuestas con su gráfica, perfil y `lote_id` | `data/historial/conversaciones.db` (SQLAlchemy) | PostgreSQL con la misma clase (`DATABASE_URL=postgresql+psycopg://…`) |
| Memoria del agente (checkpointer de LangGraph) | Lo que el modelo recuerda: mensajes, llamadas y resultados de herramientas, el resumen de lo compactado y los perfiles con nombre de la conversación (`perfiles`, `perfil_activo`; solo campos del catálogo) | `data/historial/agente.db` (`SqliteSaver`) | `PostgresSaver` (`langgraph-checkpoint-postgres`) en la misma base |

- **Servicios de la API:** `POST /chat` con `conversacion_id` (sin ella crea una); `GET/POST /conversaciones`; `GET/PATCH/DELETE /conversaciones/{id}`. Borrar una conversación borra también su memoria (`delete_thread`).
- **Privacidad (PLAN.md 4.6):** se guarda el `lote_id`, nunca las filas del lote. Las herramientas solo devuelven resúmenes del lote.
- **Esquema:** las tablas del historial se crean al iniciar (`create_all`); el checkpointer crea las suyas. Las migraciones (Alembic) solo hacen falta si cambia el esquema con conversaciones que haya que conservar.
- **Dependencias:** `psycopg` y `langgraph-checkpoint-postgres`, solo en la fase de contenedores (psycopg ya aprobado por Ernesto; el checkpointer de Postgres pide visto bueno, CLAUDE.md §4.2).

## 4. Contenedores (Docker Compose)

| Servicio | Qué corre | Copias | Publicado |
|---|---|---|---|
| `app` | Streamlit | Varias, con sesión fija por usuario en el balanceador | **Solo `127.0.0.1:8501`** |
| `api` | FastAPI + agente de LangGraph + modelos en solo lectura | Varias, detrás de un balanceador interno | No (red interna) |
| `db` | PostgreSQL con volumen persistente: historial, memoria del agente y lotes | Una | No |
| `ollama` | `llama3.1:8b` y `nomic-embed-text` | Una o más; idealmente con GPU | No |
| `chroma` | Chroma en modo servidor (si hay varias copias de `api`) | Una | No |

**Reglas de seguridad** (las de CLAUDE.md y la revisión de seguridad):
- Solo la interfaz se publica, y solo en `127.0.0.1` (`ports: ["127.0.0.1:8501:8501"]`). Base de datos, API, Ollama y Chroma usan la red interna del Compose y no publican puertos.
- Contraseñas en un `.env` fuera de git, referenciadas como `${POSTGRES_PASSWORD:?define POSTGRES_PASSWORD en .env}`; ningún archivo versionado lleva credenciales.
- Los modelos, `data/processed/` y `reports/` de Luis se montan como volúmenes de **solo lectura** en `api`, no se copian a la imagen.
- Las imágenes parten de `python:3.10-slim` e instalan `requirements/lock.txt`; XGBoost necesita `libgomp1` en Linux.
- Sin trazas externas: `LANGSMITH_TRACING=false` (el agente ya lo fuerza).

**Lo que hay que cambiar en el código para tener varias copias de `api`:**
1. Memoria del agente: `make_checkpointer` devuelve `PostgresSaver` cuando `DATABASE_URL` es de PostgreSQL. Como toda la memoria está en la base, cualquier copia puede atender el siguiente turno de una conversación.
2. Lotes cargados: de memoria a la base (tabla `lotes` con el resultado de cada perfil y su fecha), con un tiempo de vida definido.
3. Chroma: de archivo local a cliente HTTP del servicio `chroma` cuando `CHROMA_HOST` esté definido.
4. Estado del motor (`src/serving/engine.py`): ya es de solo lectura; cada copia carga los modelos una vez al arrancar.

## 5. Proveedor de modelo intercambiable (por ejemplo, Bedrock)

Con LangGraph el cambio se reduce a pasar otro modelo de chat al grafo.

**Cambio en el código:**
- `make_chat_model(config)` devuelve `ChatBedrockConverse` (`langchain-aws`) cuando `"asistente": {"proveedor": "bedrock", "modelo": …, "region": …}`; si no, `ChatOllama`. La API *Converse* soporta llamadas a herramientas, así que el grafo, las herramientas y la compactación no cambian.
- Errores y tiempo agotado del proveedor siguen cayendo al flujo fijo (como hoy con Ollama caído).
- Embeddings: `BedrockEmbeddings` (por ejemplo Titan) junto a `OllamaPrefixedEmbedding`, elegida con la misma configuración. **Cambiar de modelo de embeddings obliga a reindexar** (`scripts/05b_asistente/09_indexar_chroma.py`).

**No cambian:** las siete herramientas y su validación, la barrera numérica, la regla de certeza, la herramienta de gráficas, la memoria, los contratos ni la interfaz.

**Antes de cambiar, hay que decidir:**
- **«Todo local» (CLAUDE.md §4.3).** Con un servicio administrado, preguntas, conversación y paquetes de evidencia salen de la máquina. Lo decide el equipo y, con datos reales, el banco: región, residencia de datos y si se usan datos sintéticos o reales.
- **Credenciales.** Rol de IAM (firma SigV4), nunca llaves en archivos ni variables versionadas. En contenedores, el rol de la tarea o del nodo.
- **Dependencias nuevas:** `langchain-aws` y `boto3` (piden visto bueno, CLAUDE.md §4.2).
- **Costo y latencia** por llamada, comparados con Ollama. El agente hace una o dos llamadas por pregunta, más una para compactar de vez en cuando.
- **Volver a medir** el asistente con `scripts/05b_asistente/07_evaluar_asistente.py --flujo agente`: los criterios del plan se cumplen por modelo. Un modelo más grande debería resolver mejor las referencias («¿cuál de los dos?») que `llama3.1:8b`.

## 6. Fases

Cada fase deja el sistema funcionando y se puede detener ahí.

| Fase | Qué se hace | Listo cuando |
|---|---|---|
| E1. Historial y memoria ✅ (local) | Historial con SQLAlchemy y SQLite; agente de LangGraph con checkpointer `SqliteSaver` y compactación; servicios de conversaciones; columna de conversaciones en el asistente | Una conversación se guarda, se reabre con sus gráficas, el agente recuerda los turnos anteriores (también tras reiniciar la API) y al borrarla se borra su memoria |
| E2. Lotes persistentes | Lotes de memoria a la base, con tiempo de vida | Un lote subido se resume desde cualquier copia de la API; los registros siguen sin guardar filas |
| E3. Contenedores | Dockerfiles de `app` y `api`; Compose con `db`, `ollama` y, si hace falta, `chroma`; `PostgresSaver` y PostgreSQL para el historial; `.env.example` sin secretos | `docker compose up` levanta todo, solo `127.0.0.1:8501` responde desde fuera de la red del Compose, y la prueba de extremo a extremo pasa contra el `api` del contenedor |
| E4. Varias copias | Balanceador para `api`; sesión fija para `app`; Ollama con GPU o varias instancias | Con dos copias de `api`, una conversación sigue con memoria aunque cada turno lo atienda una copia distinta, y la evaluación del asistente sigue pasando |
| E5. Proveedor administrado (opcional) | `ChatBedrockConverse` y embeddings de Bedrock en `make_chat_model`, elegidos por configuración | Con el proveedor nuevo, `07_evaluar_asistente.py --flujo agente` cumple los cinco criterios y la revisión de seguridad está actualizada |
