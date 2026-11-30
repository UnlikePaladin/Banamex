"""Definiciones breves que la app muestra al pasar el cursor (tarea 4.5) y textos fijos de la interfaz."""

GLOSARIO = {
    "Over30": "Cuentas que se fueron a mora de más de 30 días. Se cuenta de forma acumulada: todas las que llegaron a Over30 hasta ese mes.",
    "MOB": "Month on books: meses desde que se abrió la cuenta. MOB 0 es el mes de apertura (booking).",
    "Vintage": "Mes y año en que se abrieron las cuentas (formato AAAAMM). Agrupa cuentas que empezaron juntas.",
    "SHAP": "Método que muestra cuánto pesa cada variable en la estimación del modelo. Describe cómo usa el modelo las variables; no indica causas.",
    "Línea promedio": "Límite de crédito promedio esperado por cuenta para este perfil (S1), en pesos.",
    "Monto total": "Crédito total esperado: cuentas planeadas × línea promedio (S2), en pesos.",
    "Tasa de impago": "Fracción esperada de cuentas que llegan a Over30 en los primeros 6 meses (S3).",
    "Nivel de riesgo": "Bajo, Medio, Alto o Crítico según la tasa de impago comparada con la historia. Crítico genera una alerta de revisión, nunca un rechazo.",
    "Confianza": "Qué tanta historia respalda el resultado: Alta con 1,000 o más cuentas maduras en perfiles similares, Media de 200 a 999, Baja con menos de 200.",
    "Estrategia sugerida": "Estrategia de adquisición con menor tasa de impago para el perfil, solo si la diferencia es concluyente. Es una sugerencia, no una decisión.",
    "Cuentas planeadas": "Cuántas cuentas se piensa colocar con este perfil. Si se indica, se calcula el monto total.",
    "GCL": "Pérdida bruta: saldos de cuentas que se dieron por perdidas, antes de descontar lo recuperado.",
    "NCL": "Pérdida neta: pérdida bruta (GCL) menos lo recuperado.",
    "No evaluable": "No se puede estimar el riesgo: por ejemplo DARIA 2.0, que todavía no tiene 6 meses de historia.",
}

# Etiquetas de texto (sin emojis); el color lo pone la interfaz con RIESGO_COLOR / CONFIANZA_COLOR.
RIESGO_ICONO = {"Bajo": "● Bajo", "Medio": "● Medio", "Alto": "● Alto", "Crítico": "● Crítico"}
RIESGO_COLOR = {"Bajo": "#2E7D5B", "Medio": "#C49A1C", "Alto": "#D2691E", "Crítico": "#B3261E"}
CONFIANZA_ICONO = {"Alta": "● Alta", "Media": "● Media", "Baja": "● Baja"}
CONFIANZA_COLOR = {"Alta": "#2E7D5B", "Media": "#C49A1C", "Baja": "#B3261E"}

AVISO_APOYO = ("Herramienta de apoyo al análisis: estima resultados para perfiles de adquisición. "
               "No aprueba ni rechaza créditos ni predice clientes individuales.")
AVISO_SIMULADO = ("Datos SIMULADOS: los modelos todavía no están publicados, así que las cifras son de ejemplo "
                  "y no describen resultados reales.")
