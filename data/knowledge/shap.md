# SHAP (explicación de los resultados)

## SHAP

SHAP es un método que describe cómo usa el modelo cada variable para llegar a su estimación para un perfil: qué variables suben la estimación, cuáles la bajan y en qué medida. Cada resultado de la herramienta se acompaña de su explicación con SHAP.

Otros nombres: valores SHAP; contribuciones; explicación del modelo; importancia de variables.

## SHAP no es causal

SHAP explica al modelo, no al mundo: describe cómo combina el modelo las variables, pero no demuestra que una variable cambie el comportamiento de pago. Que el canal tenga una contribución grande no significa que cambiar de canal cambie la tasa de impago. La herramienta no afirma relaciones causales.

Otros nombres: causalidad; correlación; relación causal.

## SHAP en la tasa de impago (escala logit)

En la tasa de impago (S3), las contribuciones SHAP están en escala logit, no en puntos porcentuales. El logit es una transformación de la tasa en la que las contribuciones se suman. Una contribución positiva sube la tasa estimada y una negativa la baja, pero su tamaño no se lee directamente como porcentaje.

Otros nombres: logit; log-odds; escala logit; contribucion_logit.
