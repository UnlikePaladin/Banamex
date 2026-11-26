# Prueba de usabilidad

**Criterio:** tres personas sin formación técnica completan el flujo (cargar, ver resultados, exportar y hacer una pregunta) **en 10 minutos o menos y sin ayuda**.

## Protocolo

1. Prepara la máquina: API e interfaz levantadas (`docs/guia_instalacion.md`) y un CSV de perfiles válido en el escritorio.
2. Da a la persona solo esta instrucción, por escrito: *"Carga el archivo del escritorio, revisa qué perfil tiene el riesgo más alto, exporta los resultados y pregúntale al asistente por qué ese perfil tiene ese riesgo."*
3. No ayudes. Toma el tiempo desde que abre la página hasta que recibe la respuesta del asistente.
4. Anota cada tropiezo (dónde dudó, qué buscó, qué malinterpretó).
5. Después, corrige los tropiezos que se repitan y vuelve a probar con otra persona.

## Registro

| Persona (rol, sin nombre) | ¿Completó sin ayuda? | Tiempo | Tropiezos | Corrección aplicada |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |

Cuando las tres sesiones estén hechas, escribe en la línea de abajo `RESULTADO: CUMPLE` o `RESULTADO: NO CUMPLE` (la lee `scripts/06_cierre/02_verificar_criterios.py`).

RESULTADO: pendiente
