# Detección de Neumonía Torácica con Deep Learning

Sistema de apoyo al diagnóstico que clasifica radiografías de tórax en **NORMAL** o **NEUMONÍA** usando transfer learning con **VGG16**, explica la decisión con mapas de calor **Grad-CAM** y genera un **informe clínico en PDF** descargable.

> Aviso: herramienta académica de tamizaje. No sustituye el criterio de un profesional de la salud.

## Características

- Clasificación binaria (`NORMAL` / `NEUMONÍA`) con VGG16 preentrenado en ImageNet.
- Preprocesado unificado con `preprocess_input` de VGG16 (entrenamiento e inferencia).
- Entrenamiento con pesos balanceados por clase y validación separada del set de test.
- Explicabilidad visual mediante Grad-CAM sobre la última capa convolucional (`block5_conv3`).
- Interfaz web con Gradio: carga de imagen, distribución de probabilidad y mapa de calor.
- Informe PDF con datos del paciente, dictamen, probabilidades y ambas imágenes.

## Estructura del proyecto

```
prueba20/
├── datos_modelo.py          # Constantes, extracción del dataset, modelo VGG16, preprocesado
├── modulo_entrenar.py       # Generadores, pesos de clase, callbacks y bucle de entrenamiento
├── modulo3_gradcam.py       # Grad-CAM: heatmap y superposición sobre la radiografía
├── modulo4_interfaz_web.py  # Interfaz Gradio, diagnóstico e informe PDF
├── tests/                   # 120 pruebas unitarias con pytest (mocks de TF, CV, PDF)
├── Makefile                 # Atajos: install, test, train, app, clean, ...
├── requirements.txt         # Dependencias fijadas
├── AUDITORIA.md             # Hallazgos y estado de la auditoría técnica
├── modelo.h5                # Modelo entrenado por defecto
├── best_pneumonia_vgg16.keras  # Checkpoint del mejor modelo (val_accuracy)
└── dataset_extraido/        # Dataset extraído (chest_xray/{train,test})
```

## Requisitos

- Python 3.12 (probado con 3.12.10)
- `tensorflow==2.21.0`, `numpy`, `scikit-learn`, `opencv-python`, `gradio`, `fpdf2`, `pytest`, `pytest-cov` (ver `requirements.txt`)
- Dataset **Chest X-Ray Images (Pneumonia)** en un ZIP en la raíz del proyecto.

El dataset debe colocar su archivo `Pneumonia Detection Dataset.zip` en la raíz. La extracción busca automáticamente una carpeta con subcarpetas `train/` y `test/`. También puedes definir las variables de entorno `DATASET_ZIP`, `DATASET_EXTRACT_DIR` y `MODEL_PATH`.

## Instalación

```bash
# Crear y activar el entorno virtual
python -m venv .venv
.venv/Scripts/activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# Instalar dependencias
make install
# o: pip install -r requirements.txt
```

## Uso

El `Makefile` usa `.venv/Scripts/python.exe` por defecto (Windows). En otros sistemas ejecuta los comandos equivalentes con tu intérprete.

| Objetivo | Descripción |
|---|---|
| `make help` | Lista los objetivos disponibles |
| `make install` | Instala dependencias |
| `make test` | Ejecuta las 120 pruebas unitarias |
| `make test-cov` | Pruebas con reporte de cobertura |
| `make preparar-datos` | Extrae el ZIP del dataset |
| `make train` | Entrena 10 épocas con el dataset real |
| `make train-quick` | Entrena 1 época (comprobación rápida) |
| `make app` | Inicia la interfaz Gradio en `http://127.0.0.1:7860` |
| `make clean` | Borra cachés de Python, pytest y cobertura |

### Flujo típico

```bash
make install
make preparar-datos
make train          # genera modelo.h5 y best_pneumonia_vgg16.keras
make app            # abre la interfaz web
```

También puedes ejecutar los módulos directamente:

```bash
python datos_modelo.py          # extrae el dataset y valida la arquitectura
python modulo_entrenar.py       # entrenamiento completo
python modulo4_interfaz_web.py  # interfaz web
```

## Cómo funciona

1. **Datos** (`datos_modelo.py`): localiza y extrae el ZIP, expone rutas de `train`/`test`, y define constantes (`IMG_SIZE=224`, `BATCH_SIZE=16`, `EPOCHS=10`, `CLASS_NAMES`).
2. **Modelo**: VGG16 sin la cabeza (`include_top=False`, pesos ImageNet) congelado, seguido de `GlobalAveragePooling2D → Dense(128) → Dropout(0.5) → Dense(softmax 2)`.
3. **Entrenamiento** (`modulo_entrenar.py`): data augmentation solo en train, validación como split de `train` (20 %) y evaluación final sobre `test`. Usa `class_weight` balanceado, checkpoint por `val_accuracy` y early stopping por `val_loss` (patience 3).
4. **Inferencia** (`modulo4_interfaz_web.py`): normaliza la imagen a RGB, redimensiona a 224×224, aplica `preprocess_input` y predice con el modelo cargado de forma lazy.
5. **Explicabilidad** (`modulo3_gradcam.py`): calcula Grad-CAM con `GradientTape` y superpone el heatmap sobre la radiografía.
6. **Informe** (`generar_reporte_pdf`): genera un PDF A4 con dictamen, probabilidades, imágenes original y Grad-CAM y nota clínica.

## Pruebas

```bash
python -m pytest -q
python -m pytest -q --cov=datos_modelo --cov=modulo_entrenar \
  --cov=modulo3_gradcam --cov=modulo4_interfaz_web --cov-report=term-missing
```

120 pruebas sin red, GPU ni entrenamiento real: usan stubs de TensorFlow, OpenCV, Gradio, PDF y fechas (`tests/helpers.py`).

## Resultados de referencia

Entrenamiento de 10 épocas con early stopping en la época 5 (mejor época 2):

- `val_accuracy`: **0.907**
- Test: pérdida **0.302**, exactitud **0.886**

Ver `AUDITORIA.md` para el detalle de la auditoría técnica y sus hallazgos.

## Notas

- La interfaz carga el modelo solo al analizar (`get_model`); no descarga pesos ni entrena al importar.
- Los nombres de archivo temporales del PDF incluyen microsegundos para evitar colisiones entre consultas.
