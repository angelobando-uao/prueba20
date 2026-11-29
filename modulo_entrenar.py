import os

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from datos_modelo import (
  BATCH_SIZE,
  EPOCHS,
  IMG_SIZE,
  MODEL_PATH,
  construir_modelo,
  preparar_dataset,
  preprocesar_lote,
)


def crear_generadores(
  train_dir,
  test_dir,
  batch_size=BATCH_SIZE,
  validation_split=0.2,
  generador_cls=None,
  preprocesar=None,
  imprimir=print,
):
  """Crea generadores de train/validación/test con el mismo preprocesado."""
  if generador_cls is None:
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    generador_cls = ImageDataGenerator
  if preprocesar is None:
    preprocesar = preprocesar_lote

  train_datagen = generador_cls(
    preprocessing_function=preprocesar,
    validation_split=validation_split,
    shear_range=0.15,
    zoom_range=0.15,
    rotation_range=10,
    horizontal_flip=True,
  )
  validation_datagen = generador_cls(
    preprocessing_function=preprocesar, validation_split=validation_split
  )
  test_datagen = generador_cls(preprocessing_function=preprocesar)

  entrenamiento = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
  )
  validacion = validation_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
  )
  prueba = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False,
  )
  imprimir(f'Mapeo de clases: {entrenamiento.class_indices}')
  return entrenamiento, validacion, prueba


def calcular_pesos_clases(clases, class_indices=None, calculadora=None):
  """Calcula pesos balanceados respetando el índice de cada clase."""
  if calculadora is None:
    calculadora = compute_class_weight
  clases_unicas = np.unique(clases)
  valores = calculadora(
    class_weight='balanced', classes=clases_unicas, y=clases
  )
  if class_indices is None:
    return dict(enumerate(valores))
  if not isinstance(clases_unicas[0], str):
    return {
      int(indice): float(valor) for indice, valor in zip(clases_unicas, valores)
    }
  return {
    int(class_indices[nombre]): float(valor)
    for nombre, valor in zip(clases_unicas, valores)
  }


def crear_callbacks(
  model_path=MODEL_PATH,
  fabrica=None,
  monitor_checkpoint='val_accuracy',
  monitor_early='val_loss',
  patience=3,
):
  """Devuelve los callbacks de checkpoint y early stopping."""
  if fabrica is None:
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    fabrica = {'ModelCheckpoint': ModelCheckpoint, 'EarlyStopping': EarlyStopping}
  return [
    fabrica['ModelCheckpoint'](
      model_path,
      monitor=monitor_checkpoint,
      save_best_only=True,
      mode='max',
      verbose=1,
    ),
    fabrica['EarlyStopping'](
      monitor=monitor_early,
      patience=patience,
      restore_best_weights=True,
      verbose=1,
    ),
  ]


def entrenar(
  zip_filename=None,
  *,
  zip_path=None,
  extract_dir=None,
  epochs=EPOCHS,
  batch_size=BATCH_SIZE,
  validation_split=0.2,
  creador_generadores=None,
  constructor_modelo=None,
  creador_callbacks=None,
  modelo=None,
  imprimir=print,
):
  """Entrena con validación separada del test y evalúa al final."""
  ruta_zip = zip_path or zip_filename
  train_dir, test_dir = preparar_dataset(zip_path=ruta_zip, extract_dir=extract_dir)
  generar = creador_generadores or crear_generadores
  entrenamiento, validacion, prueba = generar(
    train_dir,
    test_dir,
    batch_size=batch_size,
    validation_split=validation_split,
    imprimir=imprimir,
  )

  pesos = calcular_pesos_clases(
    entrenamiento.classes, getattr(entrenamiento, 'class_indices', None)
  )
  if modelo is None:
    modelo = (constructor_modelo or construir_modelo)()
  callbacks = (creador_callbacks or crear_callbacks)()

  modelo.fit(
    entrenamiento,
    validation_data=validacion,
    epochs=epochs,
    class_weight=pesos,
    callbacks=callbacks,
  )
  metricas = modelo.evaluate(prueba, verbose=0)
  imprimir(f'\nMétricas finales en test: {metricas}')

  if not os.path.exists(MODEL_PATH):
    modelo.save(MODEL_PATH)
  imprimir(f'\nEntrenamiento finalizado. Modelo guardado en:\n{MODEL_PATH}')
  return modelo, metricas


def main():
  entrenar()


if __name__ == '__main__':
  main()
