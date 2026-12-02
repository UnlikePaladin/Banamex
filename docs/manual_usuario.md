# Manual de usuario

Esta herramienta estima, para **perfiles de adquisición** de tarjetas de crédito, la línea promedio, el monto total, la tasa de impago a 6 meses y la estrategia sugerida, y permite preguntar en español sobre los resultados.

> Es un **apoyo al análisis**: no aprueba ni rechaza créditos y no predice clientes individuales. Un riesgo **Crítico** solo genera una alerta de revisión.

## 1. Abrir la herramienta

Abre <http://127.0.0.1:8501> en el navegador (quien la instaló debe haber levantado la API y la interfaz; ver `docs/guia_instalacion.md`). Si arriba aparece un recuadro amarillo que dice **Datos SIMULADOS**, las cifras son de ejemplo.

## 2. Cómo está organizada

La barra de la izquierda tiene las secciones. Cada página empieza diciendo para qué sirve y qué pasos seguir.

| Sección | Para qué sirve |
|---|---|
| **Inicio** | Qué hace la herramienta, cómo se leen las cifras y a dónde ir. |
| **Evaluar › Un perfil** | Eliges estrategia, segmento, score, producto, canal y edad, y pulsas «Calcular». Ves el termómetro de riesgo, la línea esperada, el crédito total y los factores que más pesan. |
| **Evaluar › Un lote (CSV)** | Subes un CSV con muchos perfiles (descarga la plantilla). Si hay errores, ves qué falló, en qué fila y qué hacer. Luego, en pestañas: el resumen (conteos, alertas y mapa de calor), la tabla con las exportaciones para personas, el planeador de colocación y el detalle de cada perfil. |
| **Reporte** | Eliges el lote que cargaste o el de prueba y pulsas «Generar reporte». Sale una página para la gerencia que puedes descargar o guardar como PDF. |
| **Analizar › Comparar estrategias** | Buscas un perfil (producto · canal · edad). Los marcados con 🔒 no tienen datos de las dos estrategias. Ves la conclusión, los atrasos de cada estrategia y si la diferencia es clara. |
| **Asistente** | Escribes tu pregunta en la caja de abajo de la conversación o pulsas una idea («Ideas» arriba a la derecha). Si pides «grafica…», la respuesta trae una gráfica hecha con las mismas cifras verificadas. La columna «Conversaciones» de la izquierda guarda tus conversaciones: ábrelas con un clic; con el menú «⋮» de la conversación abierta cámbiale el nombre o bórrala. El asistente recuerda la conversación y puede manejar varios perfiles con nombre: «guarda A: Costco por Costco, 25 a 30, score 141-150», «crea B igual que A pero mayores de 30», «compara A y B». También puedes agregarlos desde «Evaluar un perfil» con «Agregar a la comparación»; aparecen como etiquetas arriba de la conversación; la etiqueta elegida es el perfil activo, el que usa el asistente cuando no nombras otro. |
| **Monitoreo** | Si el modelo de riesgo sigue funcionando con las vintages nuevas, cómo van las que aún no cumplen 6 meses y qué tan seguras son las estimaciones. |
| **Ayuda › Glosario y guía** | Términos, cómo leer cada gráfica y qué no hace la herramienta. |
| **Ayuda › Histórico (avanzado)** | Para analistas: compara lo que pasó con lo que estima el modelo. |

## 3. Cómo leer las cifras

- **Atrasos esperados «9.7 de cada 100»:** de cada 100 cuentas del perfil, se espera que unas 10 se atrasen más de 30 días en sus primeros 6 meses.
- **Termómetro de riesgo:** cuatro zonas (Bajo, Medio, Alto, Crítico) con sus límites; la línea negra es el perfil. Crítico solo pide revisión.
- **Factores:** a la derecha lo que el modelo asocia con más atrasos; a la izquierda, con menos. No son causas.
- **Diferencia entre estrategias:** si la barra no cruza el centro (0), la diferencia es clara.

## 4. Si algo falla

| Mensaje | Qué hacer |
|---|---|
| No hay conexión con la API local | Pide que levanten la API (`python scripts/04_app_api/run_api.py`). |
| El archivo no está en UTF-8 | Guárdalo como "CSV UTF-8 (delimitado por comas)". |
| El archivo pesa más de 50 MB | Divídelo en varios archivos. |
| El asistente responde solo con plantillas | Ollama está apagado o falta el modelo; avisa a quien lo instaló. |
