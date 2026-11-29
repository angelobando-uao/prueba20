from types import SimpleNamespace

import numpy as np


class Tensor:
  def __init__(self, datos):
    self.datos = np.asarray(datos)

  def __array__(self, dtype=None):
    return np.asarray(self.datos, dtype=dtype) if dtype else self.datos

  def __getitem__(self, clave):
    return Tensor(self.datos[clave])

  def __matmul__(self, otro):
    return Tensor(self.datos @ np.asarray(otro))

  def __truediv__(self, otro):
    return Tensor(self.datos / np.asarray(otro))

  def __mul__(self, otro):
    return Tensor(self.datos * np.asarray(otro))

  def __add__(self, otro):
    return Tensor(self.datos + np.asarray(otro))

  def __sub__(self, otro):
    return Tensor(self.datos - np.asarray(otro))

  def numpy(self):
    return self.datos


class FakeTape:
  def __init__(self):
    self.gradient_llamadas = []

  def __enter__(self):
    return self

  def __exit__(self, tipo, valor, traza):
    return False

  def gradient(self, y, x):
    self.gradient_llamadas.append((y, x))
    return Tensor(np.ones_like(np.asarray(x)))


def fake_tf(conv=None, predicciones=None):
  conv = np.ones((1, 2, 2, 1)) if conv is None else np.asarray(conv)
  predicciones = [[0.2, 0.8]] if predicciones is None else predicciones
  salida = (Tensor(conv), Tensor(predicciones))
  modelos = []

  class Model:
    def __init__(self, inputs, outputs):
      self.inputs = inputs
      self.outputs = outputs
      self.entradas = []
      modelos.append(self)

    def __call__(self, imagenes):
      self.entradas.append(imagenes)
      return salida

  return SimpleNamespace(
    keras=SimpleNamespace(models=SimpleNamespace(Model=Model)),
    GradientTape=FakeTape,
    argmax=lambda x: int(np.argmax(np.asarray(x))),
    reduce_mean=lambda x, axis: Tensor(np.mean(np.asarray(x), axis=axis)),
    squeeze=lambda x: Tensor(np.squeeze(np.asarray(x))),
    maximum=lambda x, y: Tensor(np.maximum(np.asarray(x), np.asarray(y))),
    math=SimpleNamespace(reduce_max=lambda x: float(np.max(np.asarray(x)))),
    newaxis=None,
    modelos=modelos,
  )


class FakeCV:
  COLORMAP_JET = 2
  COLOR_BGR2RGB = 4
  COLOR_RGB2BGR = 3
  COLOR_GRAY2RGB = 6
  COLOR_RGBA2RGB = 7

  def __init__(self):
    self.llamadas = []

  def resize(self, imagen, tamaño):
    self.llamadas.append(('resize', imagen, tamaño))
    return np.full((tamaño[1], tamaño[0], 3), 0.5)

  def applyColorMap(self, imagen, mapa):
    self.llamadas.append(('applyColorMap', imagen, mapa))
    return imagen

  def cvtColor(self, imagen, código):
    self.llamadas.append(('cvtColor', imagen, código))
    if código == FakeCV.COLOR_GRAY2RGB:
      return np.repeat(imagen[..., None], 3, axis=-1)
    if código == FakeCV.COLOR_RGBA2RGB:
      return imagen[..., :3]
    return imagen

  def addWeighted(self, a, wa, b, wb, gamma):
    self.llamadas.append(('addWeighted', a, wa, b, wb, gamma))
    return a + b

  def imwrite(self, ruta, imagen):
    self.llamadas.append(('imwrite', ruta, imagen))
    return True


class FakePDF:
  def __init__(self, **kwargs):
    self.kwargs = kwargs
    self.llamadas = []

  def __getattr__(self, nombre):
    def metodo(*args, **kwargs):
      self.llamadas.append((nombre, args, kwargs))
      return None
    return metodo

  def textos(self):
    return [
      args[2]
      for nombre, args, _ in self.llamadas
      if nombre in ('cell', 'multi_cell') and len(args) > 2
    ]


class FakeFecha:
  def strftime(self, formato):
    formatos = {
      '%d/%m/%Y %H:%M:%S': '01/02/2024 03:04:05',
      '%Y%m%d_%H%M%S_%f': '20240201_030405_000123',
    }
    return formatos[formato]


class FakeCapa:
  def __init__(self):
    self.trainable = True


class FakeBase:
  def __init__(self):
    self.layers = [FakeCapa(), FakeCapa(), FakeCapa()]
    self.input = 'entrada_base'
    self.output = 'salida_base'


def registro_capas():
  registro = {'Dense': [], 'Dropout': [], 'GAP': [], 'Adam': [], 'modelos': []}

  def crear(nombre):
    def factory(*args, **kwargs):
      registro[nombre].append((args, kwargs))
      return lambda x: x
    return factory

  class Model:
    def __init__(self, inputs, outputs):
      self.inputs = inputs
      self.outputs = outputs
      self.compile_kwargs = None
      registro['modelos'].append(self)

    def compile(self, **kwargs):
      self.compile_kwargs = kwargs

  class Adam:
    def __init__(self, learning_rate):
      self.learning_rate = learning_rate
      registro['Adam'].append(learning_rate)

  espacio = {
    'Dense': crear('Dense'),
    'Dropout': crear('Dropout'),
    'GlobalAveragePooling2D': crear('GAP'),
    'Model': Model,
    'Adam': Adam,
  }
  return espacio, registro


class FakeModeloEntrenar:
  def __init__(self):
    self.fit_args = None
    self.evaluate_args = None
    self.guardado = None

  def fit(self, *args, **kwargs):
    self.fit_args = (args, kwargs)

  def evaluate(self, *args, **kwargs):
    self.evaluate_args = (args, kwargs)
    return [0.25, 0.9]

  def save(self, ruta):
    self.guardado = ruta


class FakeModeloPrediccion:
  def __init__(self, probabilidades):
    self.probabilidades = probabilidades
    self.predicciones = []

  def predict(self, imagenes, verbose=0):
    self.predicciones.append((imagenes, verbose))
    return [np.asarray(self.probabilidades)]


class FakeFlujo:
  def __init__(self, clases, nombre):
    self.classes = np.asarray(clases)
    self.class_indices = {'NORMAL': 0, 'PNEUMONIA': 1}
    self.nombre = nombre


class FakeGenerador:
  instancias = []

  def __init__(self, **kwargs):
    self.kwargs = kwargs
    self.flujos = []
    FakeGenerador.instancias.append(self)

  def flow_from_directory(self, directorio, **kwargs):
    self.flujos.append((directorio, kwargs))
    if kwargs.get('subset') == 'validation':
      return FakeFlujo([0, 1], 'validacion')
    if kwargs.get('subset') == 'training':
      return FakeFlujo([0, 1, 1, 0], 'entrenamiento')
    return FakeFlujo([0, 1], 'prueba')


class FakeZip:
  def __init__(self, ruta, modo):
    self.ruta = ruta
    self.modo = modo
    self.extractall_llamadas = []

  def __enter__(self):
    return self

  def __exit__(self, tipo, valor, traza):
    return False

  def extractall(self, destino):
    self.extractall_llamadas.append(destino)
