# Línea de crédito promedio (S1)

## Línea promedio esperada (S1)

S1 responde a la pregunta: ¿qué límite de crédito promedio recibe una cuenta de este perfil? Se mide como el monto total de líneas asignadas entre el número de cuentas (CREDITLINESAMTS ÷ ACCOUNTS) en el MOB 0, que es la línea que se asigna al booking. Se expresa en pesos.

Otros nombres: S1; línea promedio; línea de crédito promedio; límite promedio; límite de crédito promedio.

## Cómo se estima S1

S1 se estima con un modelo XGBoost entrenado una sola vez, fuera de línea, con las vintages 202401 a 202609. El modelo trabaja sobre el logaritmo de la línea y da más peso a los perfiles con más cuentas. Solo se publica si su error promedio (MAE) es al menos 10% menor que el de una línea base simple. La interfaz solo consulta el modelo; no lo entrena.

Otros nombres: modelo de línea; XGBoost de S1.
