# Auditoría del proyecto de detección de neumonía

Fecha: 29/11/2026. Alcance: `datos_modelo.py`, `modulo_entrenar.py`, `modulo3_gradcam.py`, `modulo4_interfaz_web.py`, ZIP del repositorio, dataset/modelo copiados desde `C:\Users\yanac\mi_proyecto-git` y entorno `.venv` (Python 3.12.10, TensorFlow 2.21.0, Gradio 6.32.0). Las ubicaciones `archivo:línea` corresponden a la versión original, antes del refactor.

## Hallazgos

| ID | Severidad | Ubicación original | Impacto | Recomendación | Estado |
|---|---|---|---|---|---|
| A1 | Crítica | `datos_modelo.py:13-18`, `modulo4_interfaz_web.py:17-24` | VGG16 se construía y `load_model` se ejecutaba en import: cualquier prueba o herramienta fallaba sin pesos/modelo y se descargaba ImageNet innecesariamente. | Eliminar efectos en import; `get_model()` lazy y `base_factory` inyectable. | Corregido |
| A2 | Alta | `modulo_entrenar.py:65-71` | `test/` se usaba como validación para early stopping y checkpoint: fuga de datos y métricas finales sesgadas. | Tomar validación de `train/` y evaluar `test/` solo al final. | Corregido |
| A3 | Alta | `modulo_entrenar.py:21-28`, `modulo4_interfaz_web.py:270-273` | `rescale=1/255` en entrenamiento y `/255` manual en inferencia no coinciden con `preprocess_input` de VGG16. | Usar `preprocesar_lote` (VGG16 `preprocess_input`) en entrenamiento, validación, test e inferencia, sin doble escalado. | Corregido |
| A4 | Alta | `modulo_entrenar.py:18`, `datos_modelo.py:24-28` | `zip_filename` se ignoraba; el único ZIP presente era un scaffold de código sin imágenes y no estaba en los candidatos. | `resolver_ruta_zip()` con parámetro explícito y variable `DATASET_ZIP`; copiar el dataset real al proyecto. | Corregido |
| A5 | Media | `modulo4_interfaz_web.py:108-115,248` | Nombres temporales con resolución de segundo: colisiones entre pacientes y archivos huérfanos. | Añadir microsegundos al timestamp para evitar colisiones. | Mitigado |
| A6 | Media | Raíz del repositorio | Sin `requirements.txt`, Makefile, pruebas ni `.gitignore`; `.venv`, `__pycache__` y el dataset de 1.2 GB quedaban sin exclusiones. | Añadir requirements, Makefile con 9 targets, 120 pruebas y `.gitignore`. | Corregido |
| A7 | Baja | `modulo_entrenar.py:43-47` | `compute_class_weight` se mapeaba con `enumerate` asumiendo que `.classes` contenían nombres; Keras entrega índices numéricos. | `calcular_pesos_clases` acepta índices o nombres y respeta `class_indices`. | Corregido |
| A8 | Baja | Repositorio Git | Sin commits y sin remoto; todo el trabajo está como archivos sin seguimiento. | Revisar y confirmar antes de crear cualquier commit. | Pendiente (sin autorización) |

## Verificación

- `python -m pytest -q`: 120 pruebas, 120 passed (8,7 s; repetido tras el ajuste final: 11,5 s).
- `python -m pytest -q --cov=... --cov-report=term-missing`: 120 passed, cobertura total 87% (331 sentencias, 43 sin cubrir).
- `python -m compileall`: correcto para los 4 módulos y los 5 archivos de pruebas.
- `preparar-datos`: dataset extraído en `dataset_extraido/chest_xray/{train,test}`.
- Entrenamiento real: 10 épocas configuradas, early stopping en la época 5 (mejor época 2, `val_accuracy` 0.90718). Métricas finales en test: pérdida 0.30241, exactitud 0.88622. Modelo guardado en `best_pneumonia_vgg16.keras`.
- Smoke de inferencia real con dos radiografías de test: probabilidades coherentes, Grad-CAM generado y PDF creado en `%TEMP%`.
- `make` no está instalado en la shell actual; los targets se validaron ejecutando sus comandos equivalentes.
- Git: rama `main` sin commits y sin remoto (`git remote -v` vacío); A8 permanece a la espera de autorización.
- Skill `jan-project-standar` creada en `.opencode/skills/`; requiere reiniciar opencode para que se cargue en la sesión.
