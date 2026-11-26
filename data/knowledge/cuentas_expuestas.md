# Cuentas expuestas (ENRACCTS)

## Cuentas expuestas (ENRACCTS)

Las cuentas expuestas son las cuentas con saldo vigente en un mes. Son el denominador de la tasa de impago: tasa de impago = cuentas en Over30 acumuladas ÷ cuentas expuestas, medida en el MOB 6. En los datos están en la columna ENRACCTS.

Otros nombres: ENRACCTS; cuentas con saldo; exposición; cuentas con saldo vigente.

## Cuentas expuestas como peso

ENRACCTS no es una variable de entrada de los modelos: se usa como peso al estimar la tasa de impago, de modo que un perfil con más cuentas expuestas cuenta más que uno con pocas.

Otros nombres: peso del modelo; ponderación.

## Over30 mayor que las cuentas expuestas

Como las cuentas en Over30 son un acumulado y las cuentas expuestas son el saldo vigente del mes, puede ocurrir que OVER30ACCTS sea mayor que ENRACCTS. La validación de datos lo marca como aviso, no como error.

Otros nombres: OVER30ACCTS mayor que ENRACCTS.

## Número de cuentas (ACCOUNTS)

La columna ACCOUNTS es el número de cuentas de la cohorte. Se usa para calcular la línea promedio (S1 = CREDITLINESAMTS ÷ ACCOUNTS en el MOB 0) y como peso del modelo de S1; no es una variable de entrada.

Otros nombres: cuentas totales.
