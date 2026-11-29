import numpy as np
import pytest

import datos_modelo
import modulo_entrenar
from helpers import FakeGenerador, FakeModeloEntrenar


@pytest.fixture
def contexto_entrenar(monkeypatch, tmp_path):
  from types import SimpleNamespace
  from helpers import FakeFlujo
  entrenamiento = FakeFlujo([0, 1, 1, 0], 'entrenamiento')
  validacion = FakeFlujo([0, 1], 'validacion')
  prueba = FakeFlujo([0, 1], 'prueba')
  rutas = []
  llamadas_generador = []

  def crear_generadores(*args, **kwargs):
    llamadas_generador.append((args, kwargs))
    return entrenamiento, validacion, prueba

  monkeypatch.setattr(
    modulo_entrenar,
    'preparar_dataset',
    lambda **kwargs: rutas.append(kwargs) or ('/train', '/test'),
  )
  ruta_modelo = tmp_path / 'modelo.keras'
  monkeypatch.setattr(modulo_entrenar, 'MODEL_PATH', str(ruta_modelo))
  modelo = FakeModeloEntrenar()
  callbacks = ['checkpoint', 'early']

  def ejecutar(**kwargs):
    parametros = dict(
      modelo=modelo,
      creador_generadores=crear_generadores,
      creador_callbacks=lambda: callbacks,
      imprimir=lambda *args: None,
    )
    parametros.update(kwargs)
    modulo_entrenar.entrenar(**parametros)

  return SimpleNamespace(
    entrenamiento=entrenamiento,
    validacion=validacion,
    prueba=prueba,
    rutas=rutas,
    llamadas_generador=llamadas_generador,
    modelo=modelo,
    callbacks=callbacks,
    ruta_modelo=ruta_modelo,
    ejecutar=ejecutar,
  )


def test_crear_generadores_usa_clase_inyectada():
  FakeGenerador.instancias = []
  entrenamiento, validacion, prueba = modulo_entrenar.crear_generadores(
    '/train', '/test', generador_cls=FakeGenerador, imprimir=lambda *args: None
  )
  assert len(FakeGenerador.instancias) == 3
  assert (entrenamiento.nombre, validacion.nombre, prueba.nombre) == (
    'entrenamiento',
    'validacion',
    'prueba',
  )


def test_crear_generadores_configura_aumentacion():
  FakeGenerador.instancias = []
  modulo_entrenar.crear_generadores(
    '/train', '/test', generador_cls=FakeGenerador, imprimir=lambda *args: None
  )
  entrenamiento, validacion, prueba = FakeGenerador.instancias
  assert entrenamiento.kwargs['shear_range'] == 0.15
  assert entrenamiento.kwargs['horizontal_flip'] is True
  assert 'shear_range' not in validacion.kwargs
  assert 'shear_range' not in prueba.kwargs


def test_crear_generadores_configura_validation_split():
  FakeGenerador.instancias = []
  modulo_entrenar.crear_generadores(
    '/train',
    '/test',
    validation_split=0.25,
    generador_cls=FakeGenerador,
    imprimir=lambda *args: None,
  )
  assert all(instancia.kwargs['validation_split'] == 0.25 for instancia in FakeGenerador.instancias[:2])
  assert 'validation_split' not in FakeGenerador.instancias[2].kwargs


def test_crear_generadores_flujo_entrenamiento_subset():
  FakeGenerador.instancias = []
  modulo_entrenar.crear_generadores(
    '/train', '/test', generador_cls=FakeGenerador, imprimir=lambda *args: None
  )
  directorio, opciones = FakeGenerador.instancias[0].flujos[0]
  assert directorio == '/train'
  assert opciones['subset'] == 'training'
  assert opciones['target_size'] == datos_modelo.IMG_SIZE


def test_crear_generadores_flujo_validacion_sin_shuffle():
  FakeGenerador.instancias = []
  modulo_entrenar.crear_generadores(
    '/train', '/test', generador_cls=FakeGenerador, imprimir=lambda *args: None
  )
  _, opciones = FakeGenerador.instancias[1].flujos[0]
  assert opciones['subset'] == 'validation'
  assert opciones['shuffle'] is False


def test_crear_generadores_flujo_test_directorio():
  FakeGenerador.instancias = []
  modulo_entrenar.crear_generadores(
    '/train', '/test', generador_cls=FakeGenerador, imprimir=lambda *args: None
  )
  directorio, opciones = FakeGenerador.instancias[2].flujos[0]
  assert directorio == '/test'
  assert 'subset' not in opciones
  assert opciones['shuffle'] is False


def test_crear_generadores_preprocesado_por_defecto():
  FakeGenerador.instancias = []
  modulo_entrenar.crear_generadores(
    '/train', '/test', generador_cls=FakeGenerador, imprimir=lambda *args: None
  )
  funciones = [instancia.kwargs['preprocessing_function'] for instancia in FakeGenerador.instancias]
  assert all(funcion is datos_modelo.preprocesar_lote for funcion in funciones)


def test_crear_generadores_imprime_mapeo():
  mensajes = []
  modulo_entrenar.crear_generadores(
    '/train',
    '/test',
    generador_cls=FakeGenerador,
    imprimir=mensajes.append,
  )
  assert 'Mapeo de clases' in mensajes[0]


def test_calcular_pesos_sin_indices():
  resultado = modulo_entrenar.calcular_pesos_clases(
    np.array([0, 1, 1, 0]), calculadora=lambda **kwargs: np.array([1.0, 2.0])
  )
  assert resultado == {0: 1.0, 1: 2.0}


def test_calcular_pesos_con_indices():
  resultado = modulo_entrenar.calcular_pesos_clases(
    np.array(['NORMAL', 'PNEUMONIA', 'PNEUMONIA']),
    class_indices={'NORMAL': 0, 'PNEUMONIA': 1},
    calculadora=lambda **kwargs: np.array([1.0, 2.0]),
  )
  assert resultado == {0: 1.0, 1: 2.0}


def test_calcular_pesos_respetan_indices_invertidos():
  resultado = modulo_entrenar.calcular_pesos_clases(
    np.array(['NORMAL', 'PNEUMONIA']),
    class_indices={'NORMAL': 1, 'PNEUMONIA': 0},
    calculadora=lambda **kwargs: np.array([1.0, 2.0]),
  )
  assert resultado == {1: 1.0, 0: 2.0}


def test_calcular_pesos_usa_calculadora():
  vistos = []
  def calculadora(**kwargs):
    vistos.append(kwargs)
    return np.array([1.0])
  modulo_entrenar.calcular_pesos_clases(np.array(['NORMAL']), calculadora=calculadora)
  assert vistos[0]['class_weight'] == 'balanced'
  assert list(vistos[0]['classes']) == ['NORMAL']


def test_calcular_pesos_clase_unica():
  resultado = modulo_entrenar.calcular_pesos_clases(
    np.array(['NORMAL']), calculadora=lambda **kwargs: np.array([1.0])
  )
  assert resultado == {0: 1.0}


def test_crear_callbacks_checkpoint(tmp_path):
  creados = []
  class Checkpoint:
    def __init__(self, *args, **kwargs):
      self.args, self.kwargs = args, kwargs
      creados.append(self)
  class Early:
    def __init__(self, *args, **kwargs):
      self.args, self.kwargs = args, kwargs
      creados.append(self)
  modulo_entrenar.crear_callbacks(
    str(tmp_path), fabrica={'ModelCheckpoint': Checkpoint, 'EarlyStopping': Early}
  )
  assert creados[0].args[0] == str(tmp_path)
  assert creados[0].kwargs['save_best_only'] is True
  assert creados[0].kwargs['mode'] == 'max'


def test_crear_callbacks_early_stopping():
  creados = []
  class Checkpoint:
    def __init__(self, *args, **kwargs):
      creados.append(self)
  class Early:
    def __init__(self, *args, **kwargs):
      self.kwargs = kwargs
      creados.append(self)
  modulo_entrenar.crear_callbacks(
    'modelo.keras', fabrica={'ModelCheckpoint': Checkpoint, 'EarlyStopping': Early}
  )
  assert creados[1].kwargs['restore_best_weights'] is True
  assert creados[1].kwargs['patience'] == 3


def test_crear_callbacks_devuelve_dos():
  fabrica = {
    'ModelCheckpoint': lambda *args, **kwargs: 'checkpoint',
    'EarlyStopping': lambda *args, **kwargs: 'early',
  }
  assert modulo_entrenar.crear_callbacks(fabrica=fabrica) == ['checkpoint', 'early']


def test_entrenar_prepara_dataset(contexto_entrenar):
  contexto_entrenar.ejecutar()
  assert contexto_entrenar.rutas == [{'zip_path': None, 'extract_dir': None}]


def test_entrenar_separa_validacion(contexto_entrenar):
  contexto_entrenar.ejecutar()
  _, opciones = contexto_entrenar.modelo.fit_args
  assert opciones['validation_data'] is contexto_entrenar.validacion
  assert contexto_entrenar.modelo.fit_args[0][0] is contexto_entrenar.entrenamiento


def test_entrenar_pasa_pesos_callbacks(contexto_entrenar):
  contexto_entrenar.ejecutar()
  _, opciones = contexto_entrenar.modelo.fit_args
  assert opciones['class_weight'] == {0: 1.0, 1: 1.0}
  assert opciones['callbacks'] == contexto_entrenar.callbacks
  assert opciones['epochs'] == datos_modelo.EPOCHS


def test_entrenar_evalua_test(contexto_entrenar):
  contexto_entrenar.ejecutar()
  argumentos, opciones = contexto_entrenar.modelo.evaluate_args
  assert argumentos[0] is contexto_entrenar.prueba
  assert opciones['verbose'] == 0


def test_entrenar_guarda_si_falta(contexto_entrenar):
  contexto_entrenar.ejecutar()
  assert contexto_entrenar.modelo.guardado == str(contexto_entrenar.ruta_modelo)


def test_entrenar_no_guarda_si_existe(contexto_entrenar):
  contexto_entrenar.ruta_modelo.write_text('modelo')
  contexto_entrenar.ejecutar()
  assert contexto_entrenar.modelo.guardado is None


def test_entrenar_zip_filename_legacy(contexto_entrenar):
  contexto_entrenar.ejecutar(zip_filename='/tmp/legacy.zip')
  assert contexto_entrenar.rutas[0]['zip_path'] == '/tmp/legacy.zip'


def test_main_llama_entrenar(monkeypatch):
  llamadas = []
  monkeypatch.setattr(modulo_entrenar, 'entrenar', lambda: llamadas.append(True))
  modulo_entrenar.main()
  assert llamadas == [True]
