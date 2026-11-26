# Manual de usuario

Esta herramienta estima, para **perfiles de adquisición** de tarjetas de crédito, la línea promedio, el monto total, la tasa de impago a 6 meses y la estrategia sugerida, y permite preguntar en español sobre los resultados.

> Es un **apoyo al análisis**: no aprueba ni rechaza créditos y no predice clientes individuales. Un riesgo **Crítico** solo genera una alerta de revisión.

## 1. Abrir la herramienta

Abre <http://127.0.0.1:8501> en el navegador (quien la instaló debe haber levantado la API y la interfaz; ver `docs/guia_instalacion.md`). Si arriba aparece un recuadro amarillo que dice **Datos SIMULADOS**, las cifras son de ejemplo.

## 2. Cargar perfiles

1. En la pestaña **Cargar perfiles**, pulsa **Descargar plantilla CSV**.
2. Llénala en Excel u otro programa: una fila por perfil. Columnas obligatorias: `estrategia`, `segmento_estrategia`, `producto`, `canal`, `rango_edad`, `rango_score`. Opcionales: `id_perfil`, `vintage` (AAAAMM) y `cuentas_planeadas` (si la llenas, se calcula el monto total).
3. Guárdala como **CSV UTF-8 (delimitado por comas)**, de hasta 50 MB.
4. Súbela y pulsa **Validar y calcular**.

Si el archivo tiene problemas, verás una tabla con **qué falló, en qué fila y qué hacer**. Corrige y vuelve a subirlo: un archivo con errores nunca se calcula. Las columnas que no están en la plantilla se descartan y se avisa.

Para probar sin archivo, pulsa **Probar con el perfil de ejemplo**.

## 3. Ver resultados

En **Resultados**:

- Arriba, los totales: perfiles, cuántos se pudieron evaluar en riesgo, alertas de revisión y monto total.
- La tabla muestra cada perfil con su **lectura** en una frase. Pasa el cursor sobre el título de cada columna para ver qué significa.
- El **nivel de riesgo** se muestra con color y texto: 🟢 Bajo, 🟡 Medio, 🟠 Alto, 🔴 Crítico. La **confianza** dice cuánta historia respalda el resultado: 🟢 Alta, 🟡 Media, 🔴 Baja.
- "No evaluable" significa que no se puede estimar el riesgo (por ejemplo, DARIA 2.0 todavía no tiene 6 meses de historia).
- Elige un perfil en **Detalle de un perfil** para ver qué factores usa el modelo. Esas explicaciones describen cómo usa las variables el modelo; no indican causas.
- **Exportar resultados a CSV** descarga todas las columnas, con las versiones de modelo y de datos.

## 4. Comparar estrategias

En **Comparar estrategias**, elige producto, canal y rango de edad y pulsa **Comparar**. La herramienta solo sugiere una estrategia cuando la diferencia es concluyente; si no, dice **Sin diferencia concluyente**.

## 5. Preguntar al asistente

En **Asistente**, pulsa una pregunta de ejemplo o escribe la tuya. El asistente puede:

| Puedes preguntar | Ejemplo |
|---|---|
| Por qué un perfil tiene su riesgo | ¿Por qué este perfil tiene riesgo alto? |
| Cómo se relaciona una variable con el impago | ¿Cómo afecta el canal a la tasa de impago? |
| Comparar dos grupos | Compara Costco con Home Depot en Over30 |
| Qué estrategia conviene | ¿Qué estrategia conviene para este perfil? |
| Evolución de una vintage | ¿Cómo evoluciona Over30 en la vintage 202506? |
| Resumen del lote cargado | Resume los resultados del lote |
| Qué significa un término | ¿Qué significa GCL? |

"Este perfil" es el que elegiste en **Resultados**. El asistente solo usa cifras ya calculadas; si no tiene datos verificados, lo dice y no responde. En **Detalles** de cada respuesta ves la función, los parámetros y las versiones usadas.

## 6. Vista avanzada

En la barra lateral, **Vista avanzada** muestra todas las columnas, la gráfica de contribuciones y la pestaña **Histórico**, que compara la tasa observada de un CSV histórico (esquema del diccionario, hasta 50 MB) contra la predicha.

## 7. Si algo falla

| Mensaje | Qué hacer |
|---|---|
| No hay conexión con la API local | Pide que levanten la API (`python scripts/04_app_api/run_api.py`). |
| El archivo no está en UTF-8 | Guárdalo como "CSV UTF-8 (delimitado por comas)". |
| El archivo pesa más de 50 MB | Divídelo en varios archivos. |
| El asistente responde solo con plantillas | Ollama está apagado o falta el modelo; avisa a quien lo instaló. |
