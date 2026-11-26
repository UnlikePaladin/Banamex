# Tasa de impago esperada (S3)

## Tasa de impago esperada (S3)

S3 responde a la pregunta: ¿qué fracción de las cuentas de este perfil estará en Over30 a 6 meses? Es la tasa acumulada de Over30 a 6 meses: las cuentas que llegaron a Over30 hasta el MOB 6 (OVER30ACCTS) entre las cuentas expuestas (ENRACCTS) en el MOB 6. Se guarda como fracción entre 0 y 1 y se muestra como porcentaje.

Otros nombres: S3; tasa de impago; tasa de mora; tasa de Over30; tasa acumulada de Over30; tasa de Over30 a 6 meses.

## Cómo se estima S3

S3 se estima con un modelo XGBoost que usa como peso las cuentas expuestas. El modelo está restringido para que, a mayor rango de score, la tasa estimada no suba (restricción monótona), y está calibrado para que la tasa estimada coincida con la observada. Solo se publica si no es peor que un modelo GLM binomial y si la razón entre lo observado y lo estimado queda entre 0.95 y 1.05.

Otros nombres: modelo de impago; calibración; restricción monótona; XGBoost de S3.
