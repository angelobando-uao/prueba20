---
name: jan-project-standar
description: Estandariza proyectos Python de visión por computador con auditoría, Makefile, pytest y ejecución real. Úsala cuando el usuario pida auditoría de proyecto, implementar la skill jan-project-standar, montar un Makefile, agregar pruebas unitarias con pytest o ejecutar entrenamiento/inferencia de un proyecto de detección de neumonía.
---

# jan-project-standar

Aplica el estándar de trabajo para proyectos Python de visión por computador.

## 1. Auditoría

Entrega `AUDITORIA.md` con una tabla de hallazgos: `ID`, severidad (`Crítica`, `Alta`, `Media`, `Baja`), `archivo:línea`, impacto y recomendación. Cierra con el estado de cada hallazgo: `Corregido`, `Mitigado` o `Pendiente`. No mezcles opiniones con hechos verificables.

## 2. Refactor mínimo

- Ningún efecto costoso en import: ni descarga de pesos, ni `load_model`, ni creación de la app.
- Efectos en `main()` o detrás de getters lazy; dependencias inyectables por parámetro.
- Mantener la API pública existente y añadir parámetros opcionales al final.
- Unificar preprocesado entre entrenamiento e inferencia; separar validación del set de test.

## 3. Makefile

Targets obligatorios: `help`, `install`, `test`, `test-cov`, `preparar-datos`, `train`, `train-quick`, `app`, `clean`. Usar `.venv/Scripts/python.exe` en Windows con variable `PYTHON`, rutas configurables por variables de entorno y `.PHONY`.

## 4. Pruebas

-pytest con `python -m pytest -q`.
- Un archivo por responsabilidad; nombres `test_*.py` y funciones `test_*`.
- Sin red, sin GPU y sin entrenamiento real: mocks/stubs de TensorFlow, Gradio, archivos y fechas.
- Cubrir caso nominal, límites, errores y efectos secundarios (llamadas a dependencias).
- Respetar el número exacto de pruebas solicitado.

## 5. Verificación

Ejecutar, en este orden: pruebas, compilación (`compileall`), preparación de datos y ejecución real del proyecto. Reportar resultados y tiempos. No hacer commit salvo petición explícita.
