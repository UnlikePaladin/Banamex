# Segmentos y rangos de score

## Segmento de estrategia

El segmento de estrategia (STRATEGY_SEGMENT) es la subdivisión de las cuentas dentro de una estrategia. Cada familia tiene sus propios segmentos: Recalibration tiene 7 y DARIA tiene 17. En los modelos entra como variable de entrada.

Otros nombres: segmento; segmentos; STRATEGY_SEGMENT; segmento_estrategia.

## Segmentos de Recalibration

Los 7 segmentos de la familia Recalibration son: Brands-NonPayroll-OffUs&LE, Brands-NonPayroll-OnUs, Brands-Payroll-OffUs&LE, Brands-Payroll-OnUs, Costco, HomeDepot & Affinity y Priority & Affluent.

Otros nombres: segmentos Recalibration; segmentos de Reca.

## Segmentos de DARIA

Los 17 segmentos de la familia DARIA son: AAC Off Us Non-Payroll, AAC Off Us Payroll, AAC On Us, Affinity, Affluent, Costco - Young <31, Costco - Non-LE, Costco - LE, Home Depot - Young <31, Home Depot - LE, Home Depot - Non-LE, LE Commun. & NTR, LE Inq Only & No Hit, LE Thin, Priority Qualified, Young < 25 y Young 25-30.

Otros nombres: segmentos DARIA.

## Rango de score

El rango de score (SCORE_TAG) agrupa las cuentas según su score. Cada familia tiene sus propios rangos: Recalibration tiene 8 y DARIA tiene 9. Los modelos usan la posición relativa del rango dentro de su familia, entre 0 (el rango más bajo) y 1 (el más alto), junto con la familia; por eso los rangos de familias distintas no se comparan por su nombre.

Otros nombres: score; SCORE_TAG; rango_score; posición relativa del score.

## Rangos de score de Recalibration

Los 8 rangos de score de la familia Recalibration, del más bajo al más alto, son: <130, 130-140, 141-150, 151-160, 161-170, 171-180, 181-190 y 190+.

Otros nombres: scores Recalibration; rangos Recalibration.

## Rangos de score de DARIA

Los 9 rangos de score de la familia DARIA, del más bajo al más alto, son: a.<=154, b.155-159, c.160-164, d.165-169, e.170-174, f.175-189, g.190-199, h.200-204 e i.205+.

Otros nombres: scores DARIA; rangos DARIA.

## Dimensiones compartidas

Producto, canal y rango de edad son compartidos por las dos familias de estrategia; las comparaciones entre estrategias se hacen sobre ellos. El rango de edad tiene tres valores: 01| Young < 25, 02| Young 25-30 y 03| Mature >30; los modelos lo usan en ese orden, del 1 al 3.

Otros nombres: producto; canal; rango de edad; AGE_TAG; PRODUCT; CHANNEL.
