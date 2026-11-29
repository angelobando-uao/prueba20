import os
import zipfile

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '1')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

ZIP_CANDIDATES = [
  os.path.join(BASE_DIR, 'Pneumonia Detection Dataset.zip'),
  os.path.join(PARENT_DIR, 'Pneumonia Detection Dataset.zip'),
  os.path.join(BASE_DIR, 'pneumonia detection datase.zip'),
  os.path.join(PARENT_DIR, 'pneumonia detection datase.zip'),
]

EXTRACT_DIR = os.environ.get(
  'DATASET_EXTRACT_DIR', os.path.join(BASE_DIR, 'dataset_extraido')
)
MODEL_PATH = os.environ.get(
  'MODEL_PATH', os.path.join(BASE_DIR, 'best_pneumonia_vgg16.keras')
)
IMG_SIZE = (224, 224)
IMG_SHAPE = (*IMG_SIZE, 3)
CLASS_NAMES = ['NORMAL', 'NEUMONÍA']
DATASET_CLASS_NAMES = ['NORMAL', 'PNEUMONIA']
LAST_CONV_LAYER = 'block5_conv3'
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-4


def resolver_ruta_zip(zip_path=None):
  """Devuelve la primera ruta de ZIP existente o la indicada explícitamente."""
  candidatos = [zip_path] if zip_path else [os.environ.get('DATASET_ZIP')] + ZIP_CANDIDATES
  for ruta in candidatos:
    if ruta and os.path.exists(ruta):
      return ruta
  raise FileNotFoundError(
    'No se encontró el ZIP del dataset. Colócalo en '
    f"'{BASE_DIR}' o define DATASET_ZIP."
  )


def preparar_dataset(zip_path=None, extract_dir=None):
  """Localiza el ZIP, lo extrae si hace falta y devuelve (train, test)."""
  zip_encontrado = resolver_ruta_zip(zip_path)
  destino = extract_dir or EXTRACT_DIR

  if not os.path.exists(destino):
    with zipfile.ZipFile(zip_encontrado, 'r') as zip_ref:
      zip_ref.extractall(destino)

  train_dir, test_dir = None, None
  for root, dirs, _ in os.walk(destino):
    if 'train' in dirs and 'test' in dirs:
      train_dir = os.path.join(root, 'train')
      test_dir = os.path.join(root, 'test')
      break

  if not train_dir or not test_dir:
    raise FileNotFoundError(
      'El ZIP se extrajo pero no se encontraron las carpetas train y test.'
    )
  return train_dir, test_dir


def preprocesar_lote(imagenes, funcion=None):
  """Aplica el preprocesado de VGG16, igual en entrenamiento e inferencia."""
  if funcion is None:
    from tensorflow.keras.applications.vgg16 import preprocess_input as funcion
  return funcion(imagenes)


def construir_modelo(learning_rate=LEARNING_RATE, base_factory=None, namespace=None):
  """Construye el modelo VGG16 con transfer learning y cabeza softmax."""
  if namespace is None:
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    namespace = {
      'Dense': Dense,
      'Dropout': Dropout,
      'GlobalAveragePooling2D': GlobalAveragePooling2D,
      'Model': Model,
      'Adam': Adam,
    }

  if base_factory is None:
    from tensorflow.keras.applications import VGG16

    def base_factory():
      return VGG16(input_shape=IMG_SHAPE, weights='imagenet', include_top=False)

  base_model = base_factory()
  for layer in base_model.layers:
    layer.trainable = False

  x = namespace['GlobalAveragePooling2D'](name='gap')(base_model.output)
  x = namespace['Dense'](128, activation='relu', name='fc_1')(x)
  x = namespace['Dropout'](0.5, name='dropout')(x)
  predictions = namespace['Dense'](
    len(CLASS_NAMES), activation='softmax', name='predictions'
  )(x)

  model = namespace['Model'](inputs=base_model.input, outputs=predictions)
  model.compile(
    optimizer=namespace['Adam'](learning_rate=learning_rate),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
  )
  return model


def main():
  train_dir, test_dir = preparar_dataset()
  print(f'Ruta Train: {train_dir}')
  print(f'Ruta Test:  {test_dir}')
  construir_modelo()
  print('Arquitectura VGG16 construida correctamente.')


if __name__ == '__main__':
  main()
