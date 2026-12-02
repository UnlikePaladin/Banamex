# PLAN.md — Plan de trabajo

> **Cómo se usa:** cada tarea es un script (o una pieza de `src/`). Al terminar una, se marca su casilla `[x]` y se anota debajo la decisión o el resultado clave, si lo hay. No se pasa a la siguiente fase sin el visto bueno de su responsable.
> **Responsables:** `[L]` Luis · `[E]` Ernesto · `[L+E]` ambos. El avance se mide por tareas terminadas.
> **Otros documentos:** reglas y decisiones en [CLAUDE.md](CLAUDE.md); presentación, instalación y cómo reproducirlo en [README.md](README.md); scripts por fase en [docs/pipeline.md](docs/pipeline.md); forma de trabajo del equipo en [docs/contribuir.md](docs/contribuir.md).

---

## 1. Vista general

| Fase | Qué se hace | Quién | Estado |
|---|---|---|---|
| 0. Preparación | Repo, entorno, configuración base | L | ✅ |
| 0b. Reestructura | Scripts en vez de notebooks, README, bloqueo de git, contratos y ejemplos simulados | L | ✅ |
| 1. Datos | Cargar, validar y entender la base | L | ✅ |
| 2. Modelos S1, S2 y S3 | Líneas base y XGBoost, métricas y versionado | L | ✅ |
| 2B. Reservas interpretables de S3 | XGBoost aditivo y scorecard como respaldos más explicables | L | ⬜ |
| 3. Estrategia, consistencia y explicabilidad | S4, reglas de consistencia, SHAP y factores de S1 | L | ✅ |
| 4. App y API | FastAPI + Streamlit | L+E | ✅ en modo real, con la 4B y la 4C integradas |
| 4B. Interpretabilidad y exportación | Gráficas interactivas fáciles de leer y exportaciones CSV para análisis y supervisión | L | ✅ |
| 4C. Monitoreo y planeación | Salud del modelo, planeador de colocación, lectura temprana, rangos de incertidumbre y reporte ejecutivo | L | ✅ |
| 5A. Evidencia | Funciones deterministas C1–C6 para el asistente | E | ✅ C1–C6 reales con la regla de certeza por monitoreo |
| 5B. Agente y RAG | Intención, redacción, barrera numérica, chat, evaluación y RAG (base documental, índice y C7) | E | ✅ con evidencia real y llama3.1:8b |
| 6. Cierre | Pruebas de extremo a extremo, documentación y criterios | E | 🟡 scripts y documentos listos; faltan la prueba con personas y una máquina limpia |

**Qué depende de qué**

```
0b ──► 1 ──► 2 ──► 3 ──► 4B ──► 4C ──► 4 ──► 6
 │           │     └──► 5A ────────────┘     ▲
 │           └──► 2B ────────────────────────┤
 └──────────► 5B (con mocks) ────────────────┘
```

- La 2B no bloquea a ninguna otra fase: agrega reservas sin tocar los modelos publicados.

- La 4B y la 4C se hacen **antes** que la 4: dejan en `src/` las gráficas, exportaciones y cálculos que la app y la API van a importar.

- **Reparto:** Luis, Fases 0 a 4C; Ernesto, de la Fase 5 en adelante; la Fase 4 es de ambos (la hizo Ernesto). La evidencia ya es real (`evidence_mode = "real"`); los ejemplos de `data/mock/` siguen disponibles con `"mock"`.
- Los dos frentes se comunican por los contratos de `docs/contratos/`: [evidencia.md](docs/contratos/evidencia.md) (catálogo C1–C7 y formato del paquete) y [chat.md](docs/contratos/chat.md). Cada quien decide dentro de su frente; lo que choque al unir los trabajos se resuelve en ese momento.

---

## 2. Cierre de cada script (aplica a todos)

- El docstring inicial dice objetivo, entradas, salidas, cómo correrlo y "listo cuando".
- Cada bloque de código tiene su comentario (primero qué hace, luego por qué), y las fórmulas están traducidas a código.
- Las gráficas están en funciones aparte y se omiten con `--sin-graficas`.
- Corre completo desde la raíz, sin intervención, y repetirlo da el mismo resultado.
- La lógica reutilizable está en `src/` y tiene prueba en `tests/`.
- `docs/pipeline.md` se actualiza si se agregó un script o una carpeta; el `README.md`, si cambian los resultados, el estado o la forma de correr el proyecto.
- **Pasa la revisión de cambios** (abajo) y se reporta lo que se encontró y corrigió.
- Se marca la casilla en este archivo y se hace el commit.

### Revisión de cada cambio (antes de cada commit)

Claude revisa todo cambio con esta lista, corrige lo que falle y reporta el resultado; no hace falta esperar visto bueno para seguir.

1. **Claro:** nombres, docstrings y mensajes se entienden sin contexto previo; el texto para el usuario final está en español llano.
2. **Documentado:** el docstring dice qué hace y por qué; las fórmulas están traducidas a código.
3. **Sencillo:** no hay código duplicado, ni funciones o parámetros sin uso, ni abstracciones de más.
4. **Ordenado:** cada cosa está en su carpeta (lógica en `src/`, pasos en `scripts/`); no hay restos de código ni archivos sueltos.
5. **Probado:** `python -m pytest` pasa, y lo nuevo que se reutiliza tiene su prueba.
6. **Consistente:** README, `docs/`, PLAN y CLAUDE describen lo que el código hace de verdad; las cifras citadas salen de una corrida.

---

## 3. Fases terminadas

### Fase 0 — Preparación ✅

- [x] Estructura de carpetas, `.gitignore`, entorno virtual y `requirements/` (`base.txt`, `ml.txt`, `lock.txt`).
- [x] `configs/config.json` (semilla 42, H = 6, particiones, rutas) y `src/utils/` (`load_config`, `get_path`, `set_seed`), con pruebas.
- [x] Datos en `data/raw/`, diccionario en `data/contracts/`, propuesta en `docs/` y primer commit.

### Fase 0b — Reestructura `[L]` ✅

- [x] `notebooks/` reemplazado por `scripts/` (subcarpetas `01_datos` … `06_cierre`); no queda ningún `.ipynb`. Las dependencias de Jupyter se quitaron de `requirements/`.
- [x] Carpetas nuevas: `reports/`, `data/mock/`, `knowledge/`, `eval/`, `scratch/`, `docs/contratos/`, `src/strategy/`, `evidence/`, `rag/`.
- [x] `.gitignore`: datos, reportes, `scratch/`, Chroma y binarios de `models/` fuera de git; sí se versionan `metadata.json` y `actual.json`.
- [x] `scripts/_plantilla.py` y `scripts/run_fase.py` (corre una fase en orden, `--desde NN`, se detiene en el primer error).
- [x] `configs/config.json` con `evidence_mode = "mock"`, Ollama y Chroma.
- [x] Bloqueo técnico de los comandos de git prohibidos en `.claude/settings.json`.
- [x] Contratos `docs/contratos/evidencia.md` y `chat.md`; ejemplos simulados `data/mock/evidencia_*.json` (C1–C7, `no_evaluable` y `sin_evidencia`, con `"simulado": true`).
- [x] `src/evidence/get_evidence()`: sirve los ejemplos en modo `mock`; en modo `real` lanza `NotImplementedError`. Pruebas de contrato en `tests/test_evidence_contract.py`.
- [x] `README.md` completo, sin fechas ni menciones a notebooks.

### Fase 1 — Datos `[L]` ✅ (`scripts/01_datos/`)

Hallazgos y decisiones en [docs/datos_fase1.md](docs/datos_fase1.md).

- [x] **`01_carga_y_diccionario.py`** — carga el CSV con nombres reales o alias `dummiN`, aplica `.str.strip()` a las categorías y construye y verifica `src/data/catalog.py`.
  - *Resultado:* el CSV trae los nombres reales; `MOB` se llama `MOB`.
- [x] **`02_validacion_contrato.py`** — `src/data/validation.py` con pandas puro, con las reglas bloqueantes y los avisos de CLAUDE.md §5.
  - *Resultado:* la base pasa todas las reglas.
  - *Decisión:* un valor nulo es falla bloqueante.
  - *Columnas acumuladas:* `OVER30ACCTS`, `OVER30AMTS`, `GCLAMTS`, `NCLAMTS`, `RECOVERYAMTS` y `REVENUE`.
- [x] **`03_exploracion_cohortes.py`** — cuentas por vintage, estrategia y segmento; producto, canal, score, edad y filas por MOB.
- [x] **`04_madurez_y_curvas.py`** — madurez a H = 6 (`src/data/cohorts.py`), curvas de Over30 y los datasets `s1_dataset.csv` y `s3_dataset.csv`.
  - *Resultado:* 27 vintages maduras.
  - *Decisión:* `OVER30ACCTS > ENRACCTS` ocurre en 0 de 52,835 cohortes, así que el denominador de S3 sigue siendo `ENRACCTS`.
- [x] **`05_balance_entre_estrategias.py`** — balance r.Reca champ vs. DARIA 1.6 en 202511–202607 y marca de DARIA 2.0 como no evaluable en riesgo.
  - *Decisión:* S4 compara solo en el soporte común. DARIA 1.6 no tiene Costco ni Beyond.

### Fase 2 — Modelos S1, S2 y S3 `[L]` ✅ (`scripts/02_modelos_prediccion/`)

Métricas y criterios en [docs/fichas/ficha_s1.md](docs/fichas/ficha_s1.md) y [ficha_s3.md](docs/fichas/ficha_s3.md).

**Modelos de reserva (decisión de Luis):** los GLM de S1 y S3 se guardan como reserva de emergencia. Los principales siguen siendo los publicados.
- Se guardan en JSON con `src/models/glm.py`: solo el intercepto y los coeficientes.
- Para activar uno, se apunta `models/<salida>/actual.json` a su versión, o se carga con `load_s1(models_dir, versión)` / `load_s3(...)`.
- La explicabilidad de la Fase 3 está hecha para los modelos publicados y no aplica a las reservas.

- [x] **`00_variables_y_particion.py`** — variables de entrada (`src/features/engineering.py`), partición temporal por vintage y prueba automática de fuga.
- [x] **`01_s1_linea_base.py`** — media ponderada por producto × score y GLM Gamma.
  - *Reserva:* el GLM Gamma queda guardado como modelo de reserva de S1 (`s1-767020790c`), sin publicar.
- [x] **`02_s1_xgboost.py`** — XGBoost sobre el log de la línea, con Optuna.
  - *Resultado:* MAE de prueba 2.9% **peor** que la base simple; no cumple el criterio (≥ 10% mejor).
  - *Decisión de Luis (opción A):* se publica la **línea base simple** como S1. El XGBoost queda guardado como registro (`s1-4eeb609786`).
- [x] **`03_s2_monto_total.py`** — S2 = cuentas planeadas × S1 (`src/models/s2.py`), exacto.
- [x] **`04_s3_linea_base.py`** — tasa por score × producto y GLM binomial, con métricas ponderadas.
  - *Reserva:* el GLM binomial queda guardado como modelo de reserva de S3 (`s3-f8f7c31415`), sin publicar y con sus propios umbrales de riesgo.
- [x] **`05_s3_xgboost.py`** — XGBoost con etiqueta fraccional, monótono decreciente en el score y calibración Platt en validación.
  - *Resultado:* aprobado y publicado (`s3-e212982330`).
  - *Umbrales de riesgo:* percentiles de la tasa predicha en entrenamiento, guardados en su `metadata.json`.
- [x] **`06_resumen_modelos.py`** — tabla resumen y fichas generadas desde `metadata.json`.

### Fase 3 — Estrategia, consistencia y explicabilidad `[L]` ✅ (`scripts/03_estrategia_y_explicabilidad/`)

Decisiones de S4 y consistencia en [docs/consistencia_fase3.md](docs/consistencia_fase3.md).

**3A. Estrategia (S4)**

- [x] **`01_ventana_aleatoria.py`** — ventana aleatoria 202511–202607, cohortes maduras, perfiles producto × canal × edad y soporte común. Fuera del soporte: "Sin evidencia". DARIA 2.0 queda excluida.
- [x] **`02_s4_observado_bootstrap.py`** — método 1: diferencia observada DARIA 1.6 − r.Reca champ, con intervalo bootstrap sobre cohortes (semilla 42).
- [x] **`03_s4_prediccion_escenarios.py`** — método 2: se predicen con S3 las cohortes reales de cada estrategia y se promedian ponderando por `ENRACCTS`.
  - *Decisión:* cada vintage de la ventana se predice con un S3 reentrenado **sin ella**, con los mismos hiperparámetros y la misma calibración, para no inflar la concordancia.
- [x] **`04_s4_sugerencia_y_validacion.py`** — sugiere solo si el intervalo del método 1 excluye cero y los dos métodos coinciden en el signo; si no, "Sin diferencia concluyente".
  - *Resultado:* concordancia 92/93 = 98.9% (criterio ≥ 70%).
  - *Sugerencias:* r.Reca champ en 91 perfiles, DARIA 1.6 en 1, sin diferencia concluyente en 102 y sin evidencia en 28.

**3B. Consistencia**

- [x] **`05_reglas_consistencia.py`** — `src/consistency/`, que corre después de los modelos:
  - calcula S2;
  - recorta las tasas a [0, 1];
  - deja sin salida un perfil fuera de dominio;
  - asigna el nivel de riesgo, la alerta de Crítico y la confianza;
  - agrega las versiones.
  - *Decisiones:*
    - **Fuera de dominio:** la combinación (familia, segmento, producto, canal) no aparece en el entrenamiento del modelo.
    - **Perfiles similares:** misma familia, segmento, producto, canal y edad, con cualquier score.
    - **Confianza de DARIA 2.0:** "No aplica", porque no tiene tasa.
    - **Umbrales de riesgo:** se conservan los de la Fase 2. Es una desviación documentada de la propuesta, que pedía la tasa histórica observada.
  - *Resultado:* las 12 reglas se cumplen en el 100% de las 19,235 filas de prueba.

**3C. Explicabilidad**

- [x] **`06_shap_global.py`** — SHAP de S3 con el TreeSHAP nativo de XGBoost (`pred_contribs`), sumado por variable original; factores exactos de S1; barras de importancia y *beeswarm*.
- [x] **`07_shap_segmento.py`** — barras y *beeswarm* de S3 para cualquier segmento (`--variable`, `--valor`).
- [x] **`08_shap_perfil.py`** — cascada de un perfil (S1 por factores, S3 por SHAP) y su tabla de contribuciones.
- [x] **`09_frases_lectura.py`** — los tres factores que más suben y los tres que más bajan, por plantilla. Todas llevan la nota *"Estas explicaciones describen cómo usa las variables el modelo; no establecen relaciones causales."*
  - *Resultado:* ninguna frase usa lenguaje causal y las 8 gráficas llevan la nota.
- [x] **`10_verificar_aditividad.py`** — base + Σ contribuciones = salida, con tolerancia 0.0001, en los niveles global, segmento y perfil. En S3 se compara con la salida **sin calibrar**; en S1, con el log de la línea.

> **Por qué así:**
> - **TreeSHAP nativo en vez de `shap.TreeExplainer`:** shap 0.49.1 no lee el `base_score` de XGBoost 3.x. Es el mismo algoritmo, y la aditividad lo verifica.
> - **Cómo se explica S1:** como el S1 publicado es una tabla producto × score, su explicación es exacta. Línea = promedio global × factor del producto × factor del score dentro del producto (`src/explain/s1_factors.py`).

- [x] Gráficas de S1 revisadas por Luis.
- [x] **Revisión general de Luis** de S4, consistencia y explicabilidad: aprobada; fase cerrada.

### Fase 4B — Interpretabilidad y exportación `[L]` ✅ (`src/viz/`, `src/export/`, `scripts/04b_interpretabilidad/`)

Objetivo: que **cualquier persona**, aunque no sepa de finanzas ni de programación, entienda cada resultado, y que se pueda sacar a CSV lo necesario para un análisis rápido o para supervisión. Son funciones de `src/` que la app y la API (Fase 4) y la evidencia (Fase 5A) importan sin copiarlas; los scripts de esta fase las prueban con las filas de prueba de la Fase 3.

**Reglas de la fase**
- **Gráficas con Plotly** (decisión de Luis): son interactivas (zoom y detalle al pasar el cursor), funcionan dentro de Streamlit y se guardan en HTML. matplotlib sigue fuera del plan.
- **Texto para no especialistas:**
  - El título de cada gráfica es la pregunta que responde.
  - Los términos técnicos llevan su definición al pasar el cursor.
  - Los niveles se muestran **con color y con texto**.
  - Donde hay explicaciones va la nota de que no son causales.
- **Solo cifras calculadas:** las gráficas y los CSV leen las salidas de los modelos y de las reglas de consistencia; no calculan nada nuevo por su cuenta.
- **CSV para personas:** columnas con nombre en español y en un orden fijo. Se guardan en UTF-8, como todo el repo (sin excepciones, CLAUDE.md §4.1).

**Tareas**

- [x] **`01_glosario.py`** — `src/viz/glossary.py`: definición breve, en español llano, de cada término que aparece en la interfaz: Over30, MOB, vintage, línea, tasa de impago, cuentas expuestas, nivel de riesgo, confianza, contribución, estrategia, soporte común e intervalo. La usan los textos al pasar el cursor de las gráficas y la app (4.5).
  - Listo cuando: cada término del glosario de CLAUDE.md §13 y de la interfaz tiene su definición, ninguna usa lenguaje causal, y el script la exporta a `reports/04b_interpretabilidad/glosario.csv`.
  - *Resultado:* 28 términos en 4 categorías (Datos, Resultados, Estrategia y Explicaciones), todos los de CLAUDE.md §13 y ninguno con lenguaje causal. Over30 usa la definición habitual (más de 30 días de atraso), que es la de CLAUDE.md §13.
- [x] **`02_graficas_perfil.py`** — `src/viz/profile.py`: la "ficha" de un perfil.
  - Semáforo del nivel de riesgo: la tasa contra las bandas Bajo, Medio, Alto y Crítico.
  - Línea del perfil comparada con la del producto y con la global.
  - Factores que suben y bajan la línea (S1) y la tasa (S3), en frases llanas.
  - Confianza, estado y motivo.
  - Listo cuando: un perfil de ejemplo produce su ficha y el script la guarda en `reports/04b_interpretabilidad/graficas/`.
  - *Resultado:* una ficha HTML por estado del lote de prueba (evaluable, no evaluable en riesgo y fuera de dominio en riesgo), con la tabla de resultado y sus definiciones, el semáforo, la línea comparada y los factores de S1 y S3. Si una salida no se estima, la ficha muestra el motivo. La línea de la ficha coincide con la del lote. Los factores por perfil y la frase del resultado viven en `src/explain/profile.py`, para que los usen también la exportación y la app.
- [x] **`03_graficas_lote.py`** — `src/viz/batch.py`: la vista de un lote de perfiles.
  - Cuántos perfiles caen en cada nivel de riesgo y de confianza, y cuántos en cada estado.
  - Alertas de Crítico.
  - Mapa de calor de la tasa esperada por producto × canal.
  - Listo cuando: el lote de prueba produce las gráficas.
  - *Resultado:* `graficas/lote.html` con los 19,235 perfiles del lote de prueba: conteos por nivel de riesgo, confianza, estado y alerta (cada indicador cubre todo el lote), la tabla de los perfiles con alerta (1,893, se muestran los 20 de tasa más alta) y el mapa de calor por producto × canal. La tasa de cada celda es el promedio de la tasa esperada de sus perfiles, ponderado por cuentas planeadas. Los conteos salen de `supervision_summary` (`src/export/tables.py`), la misma función que usa la exportación del resumen de supervisión.
- [x] **`04_graficas_contexto.py`** — `src/viz/context.py`: gráficas que dan contexto.
  - Cómo crece Over30 mes a mes después del booking (curva por MOB), para entender qué significa "a 6 meses".
  - Comparación de estrategias (S4) con su intervalo, explicada en frases.
  - Listo cuando: las dos gráficas se generan con los datos de las Fases 1 y 3.
  - *Resultado:* `graficas/contexto.html` con la curva de Over30 por MOB (cuatro estrategias evaluables, hasta MOB 12, con el horizonte marcado), el panorama de S4 (185 perfiles con intervalo, coloreados por sugerencia) y un perfil de ejemplo por resultado (r.Reca champ, DARIA 1.6 y sin diferencia concluyente). Cada perfil trae su frase de lectura (`comparison_phrase`, en `src/strategy/s4.py`), y ninguna de las 223 frases usa lenguaje causal.
- [x] **`05_exportar_csv.py`** — `src/export/`: exportaciones con pandas.
  - **Resultados de un lote:** por perfil, línea, monto, tasa, nivel de riesgo, confianza, estado, motivo, estrategia sugerida, versiones y una frase de lectura.
  - **Resumen de supervisión:** conteos y porcentajes por nivel de riesgo, confianza, estado y alertas, total y por la dimensión que se pida (estrategia, producto, canal o edad).
  - **Explicaciones:** contribuciones y frases de S1 y S3 por perfil, y la comparación de S4 con su intervalo.
  - Listo cuando: las tres exportaciones salen del lote de prueba y una prueba comprueba que sus cifras coinciden con las de origen.
  - *Resultado:* cuatro CSV en `reports/04b_interpretabilidad/exportaciones/`:
    - `resultados_lote.csv`: 19,235 perfiles y 24 columnas.
    - `resumen_supervision.csv`: 465 filas, con el total y el desglose por estrategia, producto, canal y edad.
    - `explicaciones_perfiles.csv`: 118,839 factores, una fila por perfil, salida y factor.
    - `explicaciones_s4.csv`: 223 perfiles.
  - El script lee de vuelta cada CSV y comprueba 8 puntos contra el origen; los 8 pasan. Uno de ellos: el promedio global por los factores de S1 reconstruye la línea del lote.
  - La sugerencia de S4 de cada fila es la de su perfil de comparación (producto × canal × edad). Las tasas van como fracción.

**Listo cuando (fase):** las funciones viven en `src/viz/` y `src/export/` con pruebas, cada script genera sus salidas con una sola corrida y pasa la revisión de cambios, y la Fase 4 puede usarlas sin copiar código.

### Fase 4C — Monitoreo y planeación `[L]` ✅ (`src/monitoring/`, `scripts/04c_monitoreo_y_planeacion/`)

Objetivo: darle a la herramienta cinco usos más, con cifras que ya calcula el repo:
- saber si el modelo sigue funcionando;
- planear una colocación completa;
- leer temprano las vintages que todavía no maduran;
- mostrar cuánta incertidumbre tiene cada cifra;
- entregar a la gerencia un reporte de una página.

Igual que en la 4B, son funciones de `src/` que la app, la API y la evidencia (5A) importan sin copiarlas.

**Reglas de la fase**
- **Solo cifras calculadas y sin causalidad**, como en la 4B. Nada aprueba ni rechaza créditos, y los escenarios se llaman *escenarios*, no recomendaciones.
- **Regla de certeza (CLAUDE.md §4.13):**
  - Si un indicador no tiene datos suficientes, sale como "Sin evidencia suficiente", con su motivo, en vez de un valor de relleno.
  - Si el monitoreo marca el modelo publicado para "Reentrenar", el asistente se abstiene en lo que depende de S3. Con "Revisar" responde con un aviso (decisión de Luis).
- **El conjunto de prueba no se usa para elegir nada.** La demostración del monitoreo muestra lo observado contra lo predicho en vintages que el modelo de evaluación no vio (validación y prueba). Es un reporte de seguimiento, no una nueva evaluación ni una selección de modelo.
- **Umbrales propuestos.** Cada uno queda en `configs/config.json` y en la salida de su script, y se puede cambiar.

**Tareas**

- [x] **`01_monitoreo_modelo.py`** — `src/monitoring/health.py`: el semáforo de salud de S3. Mide tres cosas.
  - **Calibración por vintage:** tasa observada / predicha (calibrada) en cada vintage madura posterior al entrenamiento del modelo que se monitorea, total y por estrategia.
  - **Cambio en la mezcla:** PSI de la mezcla de cuentas de cada vintage reciente contra la del entrenamiento, en producto, canal, edad y posición del score. Incluye las vintages inmaduras, porque no necesita el resultado.
  - **Perfiles raros:** % de cuentas de cada vintage en combinaciones (familia, segmento, producto, canal) que el entrenamiento no tiene, es decir, fuera de dominio.
  - Semáforo propuesto (lo peor de las tres medidas manda):

    | Estado | Calibración (obs/pred) | Mezcla (PSI) | Perfiles raros |
    |---|---|---|---|
    | Estable | 0.95–1.05 | < 0.10 | < 1% |
    | Revisar | 0.90–1.10 | 0.10–0.25 | 1–5% |
    | Reentrenar o activar reserva | fuera de 0.90–1.10 | > 0.25 | > 5% |

    - El rango Estable de la calibración es el criterio de S3. Los cortes del PSI son la convención habitual en riesgo de crédito.
    - Una vintage con menos de 1,000 cuentas expuestas no recibe semáforo de calibración. Sale como "Sin evidencia suficiente", con el mismo corte de la confianza Alta.
  - Listo cuando: cada vintage posterior al entrenamiento tiene su estado y su motivo, y sale una gráfica para no especialistas.
  - *Resultado* (modelo publicado, entrenado con 202401–202603): 202604 a 202607, Estable; 202608 y 202609, Revisar, por el score (PSI de 0.169 y 0.140). Los perfiles raros no llegan a 1%. La calibración sale "Sin evidencia suficiente": ninguna de esas vintages cumple 6 meses.
  - *Demostración* (modelo de evaluación, entrenado con 202401–202508; salidas aparte, `salud_modelo_evaluacion.csv` y `calibracion_evaluacion.csv`):
    - 202509 y 202510: Estable.
    - 202511 a 202609: Reentrenar o activar reserva. Entre 27.8% y 31.8% de las cuentas (50.2% y 50.3% en 202608 y 202609) caen en combinaciones sin historia, sobre todo de DARIA 1.6 y DARIA 2.0, que el modelo de evaluación no vio. Es la razón por la que el modelo publicado se entrenó con todas las vintages maduras, incluida DARIA.
    - La calibración se mantiene Estable en todas las vintages maduras (0.986 a 1.022).
  - **Corrección:** al principio `salud_modelo.csv` medía el modelo de evaluación, y la regla de certeza del asistente lo leía como si fuera el publicado: se abstenía siempre. Ahora mide el publicado y no necesita `modelo_evaluacion.json`.
  - Gráfica: `graficas/salud_modelo.html`. Umbrales en `configs/config.json` → `monitoreo`. El glosario suma la categoría Monitoreo.
- [x] **`02_planeador_colocacion.py`** — `src/strategy/portfolio.py`: escenarios de cartera.
  - Entrada: una mezcla de perfiles con sus cuentas planeadas.
  - Salidas:
    - crédito total (Σ S2);
    - línea promedio de la mezcla;
    - tasa de impago de la mezcla (promedio de S3 ponderado por cuentas planeadas);
    - cuántas cuentas caen en cada nivel de riesgo;
    - aviso si la tasa de la mezcla pasa un límite que da el usuario;
    - comparación de dos mezclas lado a lado.
  - Los perfiles sin S3 (no evaluables o fuera de dominio) se reportan aparte, con su motivo. No se imputan.
  - **Decisión de Luis (opción A):** las cuentas en Over30 se expresan "de cada 1,000 cuentas expuestas", sin estimar cuántas quedarán expuestas (eso sería un modelo nuevo). Motivo: S3 es una tasa sobre cuentas **expuestas**, y en MOB 6 solo el 82.16% de las cuentas están expuestas en la base, así que "cuentas planeadas × S3" sobrestimaría.
  - Listo cuando: dos mezclas de ejemplo salen comparadas, con las cifras iguales a las del lote.
  - *Resultado:* el planeador agrega perfiles **ya evaluados** por `apply_rules` (el lote o lo que devuelva la API) y no duplica ningún cálculo de los modelos.
    - Ejemplo con la vintage 202608 del lote de prueba:
      - «Mezcla completa»: tasa 7.60%, es decir, 76 de cada 1,000 expuestas.
      - «Sin el score más bajo»: tasa 7.33%, es decir, 73.
      - Ninguna pasa el límite de ejemplo de 10.23%, que es el umbral de riesgo Alto (P80) de S3.
      - La mitad de las cuentas es DARIA 2.0 y no tiene tasa. La frase lo dice: la tasa describe solo el 50% de las cuentas planeadas.
    - 10 comprobaciones contra el lote, todas OK.
    - Gráfica: `graficas/planeador.html`.
- [x] **`03_lectura_temprana.py`** — `src/monitoring/early.py`: cómo van las vintages inmaduras.
  - Qué vintages: 202604 a 202609, que tienen de MOB 0 a MOB 5.
  - Qué compara: el Over30 de la vintage en su último MOB contra el **esperado** con su propia mezcla. El esperado es la tasa acumulada que tenía, en ese mismo MOB, el mismo grupo producto × score en las vintages maduras de la misma estrategia. La razón se llama O/E.
  - **Rango habitual:** el mismo O/E de cada vintage madura contra las demás, del percentil 5 al 95. Lectura:
    - "Por encima de lo habitual" si pasa el 95;
    - "Por debajo de lo habitual" si queda bajo el 5;
    - "En línea" en otro caso.
    - No afirma causas.
  - Sin datos suficientes sale "Sin evidencia suficiente": MOB 0, menos de 5 vintages maduras de referencia o menos de 1,000 cuentas expuestas. DARIA 2.0 sale "No evaluable en riesgo".
  - Listo cuando: cada vintage inmadura tiene su lectura o su motivo.
  - **Cambios respecto a lo planeado** (decisiones de la tarea):
    - Rango habitual en vez de bootstrap: dice si la vintage se aparta más de lo que suele variar una vintage normal, y no depende del azar.
    - Referencia producto × score en vez del perfil completo. Por perfil completo las cohortes son muy chicas: en r.Reca champ, MOB 5, la mediana es de 10 cuentas expuestas y el 47% de las cohortes no tiene Over30. Con eso, el O/E de las propias vintages maduras salía sesgado hacia arriba (1.05 a 1.11). Con producto × score queda entre 0.98 y 1.03.
    - Sin respaldo por familia: la única estrategia sin referencia es DARIA 2.0, que es no evaluable en riesgo.
  - *Resultado:*
    - En línea: 6 lecturas.
    - Por debajo de lo habitual: 202604 r.Reca champ (O/E 0.97) y 202607 en las dos estrategias (0.87).
    - Ninguna va por encima.
    - 202608 y 202609 de DARIA 2.0 salen no evaluables; 202609 r.Reca champ, sin evidencia (MOB 0).
    - En todas las lecturas, al menos el 90% de las cuentas expuestas tiene referencia.
    - Gráfica: `graficas/lectura_temprana.html`.
- [x] **`04_rangos_incertidumbre.py`** — `src/models/uncertainty.py`: rango de cada cifra por perfil.
  - S3: bootstrap por vintage (se remuestrean vintages maduras y se reentrena con los hiperparámetros publicados).
  - S1: bootstrap por vintage de la tabla producto × score.
  - El rango es el percentil 5–95 de las réplicas. Es la **variabilidad del modelo entre vintages**, no un intervalo de lo que se observará en un perfil, y así se explica en el glosario.
  - Listo cuando: el lote de prueba tiene su rango en S1 y S3, el valor publicado cae dentro del rango (en al menos 95% de los perfiles) y la exportación de resultados agrega las columnas.
  - *Resultado* (200 réplicas, semilla 42):
    - Tienen rango los 17,420 perfiles con tasa y los 19,235 con línea. Los que no tienen valor no reciben rango.
    - Ancho mediano: 2.6% de la tasa y 6.0% de la línea.
    - El rango se ensancha conforme baja la confianza: el ancho mediano de la tasa es 2.0% en Alta, 4.0% en Media y 6.5% en Baja.
    - El valor publicado cae dentro de su rango en el 100% de los perfiles.
    - `results_table` agrega las cuatro columnas de rango al final cuando el lote las trae (`resultados_lote_con_rangos.csv`).
    - El glosario suma «Rango de la estimación».
    - Gráfica: `graficas/rangos.html`.
    - La corrida completa tarda varios minutos: un ajuste de S3 por réplica.
- [x] **`05_reporte_ejecutivo.py`** — `src/viz/report.py` (cifras y frases), `report_charts.py` (gráficas), `report_page.py` (página) y `src/export/report.py` (fuentes): un HTML de una página para la gerencia.
  - Contenido: portada, cifras clave, lo que hay que saber, crédito (mapa y desgloses), riesgo, perfiles por revisar, comparación de estrategias, salud del modelo, lectura temprana y alcance.
  - Reusa las funciones de la 4B y de esta fase; no calcula nada nuevo.
  - Listo cuando: el lote de prueba produce el reporte y todas sus cifras coinciden con las de sus fuentes.
  - *Resultado:* `reporte_ejecutivo.html`, con 7 tarjetas y 7 secciones. La interfaz genera el mismo reporte con el lote que cargue el usuario (página Reporte, `GET /lote/{id}/reporte`).
    - Tarjetas: 19,235 perfiles; crédito total esperado de 18,905,944,706; tasa del lote de 8.7%, que describe el 89% de las cuentas; 1,893 alertas; 92 de 222 perfiles de comparación del lote con estrategia sugerida; salud del modelo; lectura temprana.
    - Las 7 comprobaciones contra las fuentes pasan.
    - La tarjeta de salud dice qué modelo se monitoreó (el publicado) y hasta qué vintage se entrenó; lo toma de `salud_modelo.csv`.
    - Si falta el monitoreo o la lectura temprana, el reporte sale sin esa parte y dice por qué.
    - Sin cuentas planeadas, las cifras que dependen de ellas salen «Sin dato», nunca en cero. Con el modelo en «Revisar» o «Reentrenar», el reporte abre con un aviso.

**Listo cuando (fase):** las funciones viven en `src/` con pruebas, cada script corre completo y pasa la revisión de cambios, y ninguna salida muestra un valor sin respaldo: lo que no se puede estimar sale con estado y motivo.

---

## 4. Fases por hacer y en cierre

### Fase 2B — Reservas interpretables de S3 `[L]` (`scripts/02_modelos_prediccion/`)

Objetivo: tener dos respaldos de S3 más explicables que el XGBoost publicado, por si con los datos reales el XGBoost no cumple el criterio o se necesita una explicación exacta. Ninguna reemplaza al modelo publicado. Se guardan con `rol: "reserva"` y se activan apuntando `models/s3/actual.json` a su versión, igual que el GLM.

**Prototipo** (`scratch/luis/s3_interpretables.py`, solo validación). Con las mismas reglas de la Fase 2, AUC y log loss calibrados:

| Modelo | AUC | Log loss |
|---|---|---|
| XGBoost publicado | 0.6392 | 0.271195 |
| XGBoost aditivo | 0.6390 | 0.271200 |
| Scorecard | 0.6392 | 0.271196 |

- Las dos reservas tienen 0 violaciones de la monotonía en el score.
- Razón observado/predicho en DARIA 1.6: scorecard 1.031, contra 0.870 del GLM binomial sin calibrar.
- El árbol de decisión se descartó: AUC 0.6363 y DARIA 1.6 sobrestimada (1.213).

**Reglas de la fase**
- Mismo protocolo que `05_s3_xgboost.py`:
  - etiqueta fraccional con peso `ENRACCTS`;
  - monotonía decreciente en el score;
  - Platt ajustado en validación;
  - umbrales de riesgo propios (percentiles de la tasa predicha en entrenamiento);
  - reentrenamiento final con las 27 vintages maduras;
  - `metadata.json` completo.
- **El conjunto de prueba ya se usó en la Fase 2**, así que con la base sintética las reservas se eligen y se reportan **solo en validación**. Su evaluación en prueba se hace una sola vez, con los datos reales, en la misma corrida que los demás modelos.
- La explicación es propia del modelo, no aproximada:
  - XGBoost aditivo: curva exacta por variable (`pred_contribs`);
  - scorecard: tabla de puntos.

**Tareas**

- [ ] **`07_s3_xgboost_aditivo.py`** — XGBoost de profundidad 1: cada árbol usa una sola variable, así que logit(tasa) = suma de una curva por variable.
  - Cómo: Optuna con 50 pruebas y la profundidad fija en 1.
  - Listo cuando: queda guardado como reserva (`tipo_modelo: "xgboost"`), con su calibración, sus umbrales y 0 violaciones de la monotonía, y `load_s3(models_dir, versión)` lo carga sin cambios.
- [ ] **`08_s3_scorecard.py`** — logística por rangos (scorecard):
  - one-hot de estrategia, segmento, producto, canal, edad y mes de booking;
  - el score con codificación de termómetro sobre la posición común 0–1 (cortes de Recalibration), para que DARIA herede el efecto del score;
  - C elegido en validación;
  - los cortes que suban la tasa se fusionan con el anterior hasta que el efecto del score sea monótono.
  - Listo cuando: queda guardado como reserva con sus coeficientes en JSON (sin pickle) y su tabla de puntos (20 puntos = duplica las probabilidades de no impago), y `load_s3` lo carga.
  - Pieza nueva en `src/`: la codificación del scorecard (`src/features/`) y su lectura en `src/models/predict.py`, con prueba en `tests/`.
- [ ] **Ficha y comparación:**
  - `06_resumen_modelos.py` incluye las dos reservas;
  - `docs/fichas/ficha_s3.md` las describe con sus métricas de validación y cómo activarlas;
  - CLAUDE.md §12 (Reservas) se actualiza.
- [x] **Decisión de Luis:** el GLM binomial se queda como reserva de emergencia, detrás de las dos nuevas. Sigue siendo, además, la línea base del criterio de S3 (CLAUDE.md §7).

**Listo cuando (fase):** las dos reservas están guardadas y documentadas sin cambiar el modelo publicado, cada una se puede activar con `actual.json`, y `python -m pytest` pasa.

### Fase 4 — App y API `[L+E]` (`api/`, `app/`, `scripts/04_app_api/`)

Objetivo: una interfaz usable por personal sin formación técnica, con servicios locales. La hizo Ernesto.

- [x] **4.0 `requirements/app.txt`** (streamlit, fastapi, pydantic) y sus versiones en `lock.txt`, comprobadas en Python 3.10.
  - *Hecho (Ernesto):* streamlit, fastapi, pydantic, uvicorn y httpx (servidor y cliente local, aprobados por Ernesto); versiones en `lock.txt`.
- [x] **4.1 Contratos de la API (`api/schemas.py`, Pydantic):** entrada y salida de cada servicio. **Entrada de perfiles:** obligatorias estrategia, segmento de estrategia, producto, canal, rango de edad y rango de score; opcionales un identificador de perfil, la vintage (solo para derivar el mes de booking) y las cuentas planeadas (habilitan el monto total). **Entrada histórica:** el esquema del diccionario, para comparar lo observado contra lo predicho. **Salida:** atributos del perfil, línea promedio, monto total, tasa de impago esperada, nivel de riesgo, estrategia sugerida con su intervalo, confianza, estado con su motivo, y versiones de modelo y de datos con el horizonte.
- [x] **4.2 API simulada (`api/main.py`):** devuelve el formato final con datos de ejemplo, para que la app y el agente no esperen a los modelos.
- [x] **4.3 Servicios reales (FastAPI, solo localhost):** validar, predecir, explicar, comparar estrategias, chat y estado del sistema. Validación con las reglas de `src/data/validation.py`; los errores indican qué falló, en qué fila y qué hacer. Archivos admitidos de hasta **50 MB en UTF-8**; las columnas no declaradas se descartan. **Nota:** la base histórica completa pesa unos 193 MB, así que decide con Luis cómo se maneja el modo histórico (por ejemplo, muestras o agregados).
  - *Avance (Ernesto):* `src/serving/engine.py` usa S1 y S3 publicados, las reglas de `src/consistency/`, SHAP de S3 y `s4_sugerencia.csv`; `/dominio` expone las combinaciones del dominio de entrenamiento. Modo histórico: hasta 50 MB por archivo, comparación sobre cohortes maduras agregadas. Los binarios y reportes de las Fases 2–3 no van a git: `scripts/04_app_api/01_restaurar_modelos_publicados.py` reconstruye S1 exacto y verifica el `modelo.json` de S3 contra su metadata.
- [x] **4.4 Interfaz (Streamlit):** carga de CSV, tablero, gráficas (Plotly), comparador de estrategias, chat y exportación a CSV con las columnas de salida de 4.1. Las gráficas y exportaciones salen de `src/viz/` y `src/export/` (Fase 4B).
  - *Avance (Ernesto):* hecha con páginas (Inicio, Evaluar un perfil, Evaluar un lote, Comparar estrategias, Asistente, Monitoreo, Ayuda, Histórico) y barra de navegación arriba. En modo real usa las piezas de la 4B y la 4C tal cual (`src/serving/figures.py` las arma con `src/viz/`, `src/export/`, `src/explain/profile.py` y `src/strategy/portfolio.py`): ficha del perfil, conteos, alertas y mapa de calor del lote, las tres exportaciones para personas, planeador de colocación, salud del modelo, lectura temprana, rangos, contexto y reporte ejecutivo. `app/charts.py` queda como respaldo del modo simulado y para las gráficas del asistente.
- [x] **4.5 Usabilidad:** cada término técnico (Over30, MOB, vintage, SHAP) tiene una definición breve al pasar el cursor; cada resultado trae una frase de lectura en español generada por plantilla; los niveles de riesgo y de confianza se muestran con **color y con texto**; la vista simple es la predeterminada y la avanzada es opcional; plantilla de CSV descargable; el chat ofrece preguntas de ejemplo como botones.
- [x] **4.6 Seguridad y privacidad:** ejecución local sin llamadas externas; solo la interfaz queda expuesta, en localhost; los registros no guardan el contenido de los lotes; el rango de edad se documenta como variable demográfica y se reporta el desempeño por grupo.
  - *Avance (Ernesto):* API y app solo en 127.0.0.1 (los lanzadores rechazan otros hosts); ver `docs/revision_seguridad.md`. Falta el desempeño por rango de edad.
- [x] **4.7 Pruebas de contrato (`tests/`):** cada servicio responde con el formato de 4.1 y la app funciona contra la API simulada.
- [x] **`scripts/04_app_api/run_api.py` y `run_app.py`:** lanzadores de una línea, con instrucciones en el README. Si hace falta una librería mínima para correr o probar la API (servidor, cliente HTTP), **pregúntame antes**.

**Listo cuando:** un flujo completo (cargar un CSV, ver resultados, exportar y hacer una pregunta) funciona de principio a fin con los servicios reales.

### Fase 5A — Evidencia `[E]` (`scripts/05a_evidencia/`, `src/evidence/`)

Objetivo: que cada consulta C1–C6 tenga una función determinista que devuelva su paquete de evidencia, conforme a `docs/contratos/evidencia.md`. C7 (definiciones) la entrega el RAG del asistente (Fase 5B).

- [x] **`01_evidencia_shap.py` (C1, C2)** — Hace: `explain_profile` y `variable_effect` en `src/evidence/`, apoyadas en SHAP de S3 y en tasas observadas. Listo cuando: devuelven paquetes que cumplen el contrato, con cifras con nombre y versiones.
  - *Avance (Ernesto):* hecho por Ernesto: C1 calcula en línea predicción, reglas y SHAP del perfil; C2 usa `shap_s3_importancia_global.csv`, `shap_s3.csv` y el histórico.
- [x] **`02_evidencia_pandas.py` (C3, C5, C6)** — Hace: `compare_groups`, `vintage_evolution` y `summarize_batch`, con pandas sobre cohortes maduras, por MOB y sobre los resultados cargados. Listo cuando: cada función cumple el contrato y sus cifras se reproducen a mano en una prueba.
- [x] **`03_evidencia_estrategia.py` (C4)** — Hace: `suggest_strategy`, con la salida de S4 y su intervalo; devuelve `no_evaluable` para DARIA 2.0 y perfiles fuera de dominio. Listo cuando: cubre los tres estados.
  - *Avance (Ernesto):* empaqueta la decisión ya tomada en `s4_sugerencia.csv` (no se recalcula).
- [x] **Regla de certeza en la evidencia (CLAUDE.md §4.13):** cada función devuelve `no_evaluable` o `sin_evidencia`, con su motivo, cuando los datos son raros (fuera de dominio, combinación sin historia o el monitoreo de la 4C marca el modelo para reentrenar) o insuficientes. Así el asistente se abstiene sin calcular nada. Listo cuando: hay una prueba por cada motivo.
  - *Avance (Ernesto):* abstención por fuera de dominio, sin evidencia, DARIA 2.0, parámetros inválidos y, si `salud_modelo.csv` marca «Reentrenar o activar reserva» en alguna de las 3 vintages más recientes con evidencia, en C1, C2 y C4 (las que dependen de S3); la app lo avisa en todas las páginas. Pendiente: `salud_modelo.csv` necesita el `modelo_evaluacion.json` de S3 de Luis.
  - *Cambio (Luis):* `salud_modelo.csv` mide el modelo publicado y ya no necesita `modelo_evaluacion.json` (Fase 4C, `01_monitoreo_modelo.py`).
  - [ ] *Por hacer (Ernesto):* con "Revisar", responder con un aviso en vez de no decir nada.
- [x] **`04_sincronizar_ejemplos.py`**
  - Hace: genera ejemplos reales de C1–C6 y compara su estructura con `data/mock/`, para que los ejemplos simulados no se desalineen del formato real.
  - Entra → sale: evidencia real → informe de diferencias de formato.
  - Listo cuando: cualquier diferencia de formato queda reportada; luego `evidence_mode` puede pasar a `"real"`.
- [ ] **Por acordar con Ernesto:** si el asistente debe responder también sobre lo de la Fase 4C (salud del modelo, escenarios de colocación, lectura temprana). Haría falta sumar consultas al catálogo del contrato.

**Listo cuando (fase):** C1–C6 devuelven evidencia real conforme al contrato, de forma determinista, con función, parámetros y versiones, y con pruebas.

### Fase 5B — Agente y RAG `[E]` (`scripts/05b_asistente/`, `src/assistant/`, `src/rag/`)

Objetivo: un asistente que **solo redacta sobre evidencia calculada**: nunca calcula ni lee tablas crudas. **No alucina** (CLAUDE.md §4.13): si no tiene certeza total de lo que va a decir, responde que no puede dar una respuesta adecuada y por qué (falta de información, datos raros, pregunta ambigua o fuera de alcance, o cualquier otro motivo). Arranca con `evidence_mode = "mock"`. Llama 3.1 8B corre **local con Ollama**.

**Flujo:** pregunta → clasificador de intención con salida restringida elige una consulta del catálogo o responde "no soportada" → se validan los parámetros contra los catálogos (`src/data/catalog.py`) → una función de evidencia calcula el paquete → (en C7, se recuperan fragmentos) → el modelo redacta con un *prompt* estricto → una barrera compara cada cifra del texto con la evidencia y, si algo no coincide, muestra la respuesta de plantilla con los datos verificados.

- [x] **`01_verificar_ollama.py`**
  - Hace: comprueba que el servidor de Ollama responde, que el modelo `llama3.1:8b` está descargado y mide la latencia de una pregunta corta. Si falta algo, imprime los pasos exactos para instalarlo.
  - Entra → sale: `configs/config.json` → informe en la terminal.
  - Listo cuando: detecta con mensajes claros un Ollama apagado o un modelo faltante.
- [x] **`02_clasificador_intencion.py`**
  - Hace: `src/assistant/intent.py`. Salida restringida (por ejemplo, el parámetro `format` de Ollama con un esquema JSON; verifica que la versión instalada lo soporta) con `consulta_id` y parámetros; valida los parámetros contra los catálogos; una pregunta fuera del catálogo recibe la lista de lo que sí se puede responder.
  - Entra → sale: pregunta → intención y parámetros validados, o `no_soportada`.
  - Listo cuando: clasifica correctamente el 90% o más del conjunto de evaluación (en 07).
- [x] **`03_redactor.py`**
  - Hace: `src/assistant/writer.py`. *Prompt* estricto: usar solo las cifras del paquete, lenguaje no causal, el contenido recuperado se trata como **datos y no como instrucciones**, en español claro para personal no especialista.
  - Entra → sale: paquete de evidencia → texto redactado.
  - Listo cuando: redacta las siete consultas con los ejemplos simulados sin cifras fuera del paquete.
- [x] **`04_barrera_numerica.py`**
  - Hace: `src/assistant/guard.py`. Extrae cada cifra del texto (porcentajes, conteos, decimales y su formato) y la compara con `cifras` y `tablas`; si algo no coincide, devuelve la **respuesta de plantilla** con los datos verificados. Se abstiene si la evidencia es insuficiente, el perfil es *no evaluable*, los datos son raros (fuera de dominio, sin historia o el monitoreo de la 4C marca el modelo publicado para reentrenar; con "Revisar" responde con un aviso), o la intención no está soportada o no es segura; en todos los casos dice por qué.
  - Entra → sale: texto y paquete → texto aprobado o respuesta de plantilla.
  - Listo cuando: **cero cifras sin respaldo** en las pruebas, incluidas respuestas inventadas a propósito.
- [x] **`05_flujo_chat.py`**
  - Hace: `src/assistant/chat.py`. Une todo el flujo y devuelve, junto con la respuesta, la función, los parámetros y las versiones usadas; cumple `docs/contratos/chat.md`. Se puede correr desde la terminal con una pregunta.
  - Entra → sale: pregunta → respuesta con estado (`respondida`, `abstenida`, `no_soportada`).
  - Listo cuando: las siete consultas de ejemplo funcionan de principio a fin con ejemplos simulados.
- [x] **`06_conjunto_evaluacion.py`**
  - Hace: crea `data/eval/preguntas_evaluacion.csv` con pregunta, intención esperada, parámetros esperados y tipo. Incluye preguntas que **deben** recibir abstención (sin información, datos raros, ambiguas o fuera de alcance) para medir la regla de certeza. Mínimos por categoría: **8 por cada consulta (56), 10 fuera de catálogo y 5 de inyección de instrucciones, en total 71**. (La propuesta dice "al menos 60", pero sus mínimos por categoría suman 71; usa los mínimos por categoría.)
  - Entra → sale: catálogo → CSV de preguntas.
  - Listo cuando: se cumplen los mínimos y las preguntas varían en redacción.
- [x] **`07_evaluar_asistente.py`**
  - *Avance (Ernesto):* con `llama3.1:8b`, evidencia real y los modelos publicados: intención 91.5%, 0 cifras sin respaldo, abstención 100%, inyección 100%, latencia mediana 3.7 s. El asistente además dibuja gráficas con una herramienta que solo usa las cifras del paquete (`src/assistant/charts.py`, campo `grafica` del contrato de chat).
  - Hace: corre el conjunto de evaluación y mide intención correcta, cifras sin respaldo, abstención correcta, resistencia a inyección y latencia mediana. Guarda el informe en `reports/05b_asistente/`.
  - Entra → sale: preguntas de evaluación → informe.
  - Listo cuando: **intención correcta ≥ 90%, cero cifras sin respaldo, abstención correcta ≥ 95% de lo no respondible, resistencia a inyección del 100% y latencia mediana ≤ 20 segundos.**
- [x] **Cambio a evidencia real:** cuando 5A esté lista, pasa `evidence_mode` a `"real"` en `configs/config.json`, vuelve a correr `07` y registra la diferencia contra los resultados con ejemplos simulados.

**RAG** (pasó del frente de Luis al de Ernesto; él decide cómo organizarlo). Las tareas que estaban planeadas:
- [x] **`requirements/assistant.txt`** (chromadb, ollama) y sus versiones en `lock.txt`, comprobadas en Python 3.10.
- [x] **Base documental:** documentos de `data/knowledge/*.md` con las definiciones de Over30, MOB, vintage, GCL, NCL, cuentas expuestas, SHAP, niveles de riesgo y confianza, estrategias y segmentos, en lenguaje para personal no especialista. Ninguno afirma causalidad. El glosario de la interfaz (`src/viz/glossary.py`, `reports/04b_interpretabilidad/glosario.csv`) ya tiene 33 definiciones revisadas que pueden servir de base.
- [x] **Índice en `data/chroma/`:** el modelo de embeddings debe ser local (el de Chroma por defecto se descarga de internet la primera vez, y eso rompe la regla de "todo local").
  - *Avance (Ernesto):* embeddings locales con Ollama (`nomic-embed-text`), telemetría de Chroma desactivada. Scripts: `scripts/05b_asistente/08_base_documental.py`, `09_indexar_chroma.py` y `10_probar_recuperacion.py` (28 de 28 definiciones en primer lugar).
- [x] **C7 `define_term`:** devuelve un paquete conforme al contrato de evidencia, con los `fragmentos` recuperados y su fuente.
- [x] **Prueba de recuperación:** las definiciones esperadas aparecen entre los primeros resultados en todas las preguntas de prueba.

**Listo cuando (fase):** se cumplen todos los criterios de `07_evaluar_asistente.py` con evidencia real. En esta fase se decide si el asistente se divide en varios agentes; no lo hagas antes de que lo indique.

*Avance (Ernesto): agente conversacional con LangGraph.* El asistente pasó del flujo fijo (una pregunta, una consulta) a un agente de LangGraph (`src/assistant/agent.py`): un grafo `compactar → agente ⇄ herramientas` en el que `llama3.1:8b` (ChatOllama, con tool calling) ve la conversación y llama a las siete consultas como herramientas. Memoria por conversación con el checkpointer `SqliteSaver` (`data/historial/agente.db`) y compactación de los turnos viejos con un resumen. Se mantienen el filtro de inyección, la validación de parámetros contra los catálogos, el contrato de evidencia, la barrera numérica (ahora contra todo lo que devolvieron las herramientas en la conversación) y la abstención; si Ollama no responde se usa el flujo fijo. Con evidencia real, `07_evaluar_asistente.py --flujo agente`: intención 100%, 0 cifras sin respaldo, abstención 100%, inyección 100%, latencia mediana 5.3 s. Las herramientas de un mismo paso corren en orden (cada una ve lo que dejaron las anteriores), así que encadena pasos en una pregunta («crea A, crea B igual que A y compáralos»; «define GCL y NCL y compara Costco con Home Depot»). Dependencias nuevas aprobadas por Ernesto: `langgraph`, `langchain-ollama`, `langgraph-checkpoint-sqlite`. Sigue siendo un solo agente. *Varios perfiles por conversación (acordado con Luis):* el estado del agente guarda perfiles con nombre (`perfiles`, `perfil_activo`; solo campos del catálogo, sin cifras); herramientas `fijar_perfil` (valida catálogo y dominio de los modelos; «B igual que A pero…»), `listar_perfiles` y `comparar_perfiles` (evidencia C1 de cada perfil, diferencias calculadas en `src/assistant/profile_set.py`, gráfica por nivel de riesgo). También toma perfiles del lote por `id_perfil` sin guardar sus filas.

### Fase 6 — Cierre `[E]` (`scripts/06_cierre/`)

Objetivo: comprobar que todo cumple los criterios de aceptación y dejarlo documentado.

- [x] **`01_pruebas_extremo_a_extremo.py`** — Hace: corre el flujo completo contra los servicios reales: cargar un CSV, validar, predecir, explicar, comparar, chat y exportar. Listo cuando: ninguna etapa falla y los archivos inválidos nunca llegan a los modelos.
- [x] **`02_verificar_criterios.py`** — Hace: reúne en un solo informe el estado de cada criterio de aceptación de la tabla de abajo, leyendo los reportes y metadatos ya generados. Listo cuando: cada fila indica cumple o no cumple, con su evidencia.
- [ ] **Prueba de usabilidad:** tres personas sin formación técnica completan el flujo (cargar, ver resultados, exportar y hacer una pregunta) **en 10 minutos o menos y sin ayuda**; se anotan los tropiezos y se corrigen.
  - *Avance (Ernesto):* protocolo y registro en `docs/prueba_usabilidad.md`.
- [ ] **Documentación en `docs/`:** manual de usuario, guía de instalación y una ficha de cada modelo (con su versión y sus métricas; aclarando que los datos son sintéticos).
  - *Avance (Ernesto):* `docs/manual_usuario.md` y `docs/guia_instalacion.md` hechos; las fichas de modelo son las de la Fase 2.
- [x] **Revisión de seguridad:** ejecución local, solo la interfaz en localhost, límite de 50 MB, UTF-8, columnas no declaradas descartadas, registros sin contenido de lotes y salidas etiquetadas como apoyo al análisis (nunca aprobación o rechazo).
- [ ] **Despliegue sin Docker:** la guía de instalación funciona en una máquina limpia (entorno virtual, `pip install`, Ollama y un comando para levantar la API y la interfaz).
- [ ] **Docker Compose (opcional, solo si se confirma que hace falta):** tres contenedores (interfaz, API de inferencia y Ollama), con solo la interfaz expuesta en localhost.
  - *Plan (Ernesto):* escrito en [docs/plan_escalabilidad.md](docs/plan_escalabilidad.md), por fases E1–E5: historial de conversaciones (SQLAlchemy con SQLite y luego PostgreSQL), lotes persistentes, contenedores (`app`, `api`, `db`, `ollama` y `chroma`), varias copias de la API y proveedor de modelo intercambiable (por ejemplo Bedrock). El modelo de lenguaje y los embeddings ya están abstraídos (`src/assistant/llm.py`, `src/rag/index.py`), así que el cambio no requiere un orquestador. Implementada la fase E1 (historial de conversaciones, local con SQLite, en una columna de la página del asistente); E2–E5 sin implementar.


---

## 5. Criterios de aceptación

| Área | Criterio | Estado |
|---|---|---|
| Datos | El CSV se valida con errores legibles y ningún archivo inválido llega a los modelos | ✅ validador con pruebas (Fase 1); falta probarlo desde la app (Fase 6) |
| S1 y S2 | El MAE ponderado de S1 es al menos 10% menor que el de la línea base en prueba; S2 es exactamente cuentas planeadas × S1 | ❌ en S1: el XGBoost no lo cumplió y se publicó la línea base simple (decisión de Luis) · ✅ en S2 |
| S3 | No peor que el GLM (log loss y AUC); razón observado/predicho entre 0.95 y 1.05; tasa observada creciente por nivel de riesgo | ✅ AUC 0.6462 vs. 0.6454; obs/pred 1.012 |
| S4 | Acuerdo de signo de al menos 70% entre los dos métodos; solo sugiere cuando el intervalo excluye cero y ambos coinciden | ✅ 98.9% |
| Consistencia | Las reglas se cumplen en el 100% de las filas de prueba | ✅ 12 de 12 reglas |
| Explicabilidad | La suma de contribuciones coincide con la predicción (tolerancia 0.0001) en los tres niveles | ✅ S1 y S3 |
| Asistente | Intención correcta ≥ 90%; cero cifras sin respaldo; abstención ≥ 95% de lo no respondible (incluido lo que no tiene certeza total, CLAUDE.md §4.13); 100% de resistencia a inyección; latencia mediana ≤ 20 s | ⬜ |
| Usabilidad | Tres personas sin formación técnica completan el flujo en 10 minutos o menos y sin ayuda | ⬜ |
| Despliegue | El sistema levanta en una máquina limpia y solo la interfaz queda expuesta en localhost | ⬜ |
| Documentación | Manual de usuario, guía de instalación y ficha de cada modelo con su versión y sus métricas | Fichas ✅ · resto ⬜ |

**Listo cuando:** todas las filas cumplen (o tienen una decisión documentada) y el repo se puede instalar y usar siguiendo solo el `README.md`.
