import os

import numpy as np
import pytest

import datos_modelo
from helpers import FakeBase, FakeZip, registro_capas


def test_base_dir_apunta_al_proyecto():
  assert os.path.isdir(datos_modelo.BASE_DIR)
  assert os.path.isfile(os.path.join(datos_modelo.BASE_DIR, 'datos_modelo.py'))


def test_img_size_224():
  assert datos_modelo.IMG_SIZE == (224, 224)
  assert datos_modelo.IMG_SHAPE == (224, 224, 3)


def test_class_names_display():
  assert datos_modelo.CLASS_NAMES == ['NORMAL', 'NEUMONÍA']


def test_dataset_class_names_alfabetico():
  assert datos_modelo.DATASET_CLASS_NAMES == ['NORMAL', 'PNEUMONIA']


def test_resolver_ruta_zip_explicita(monkeypatch):
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: ruta == '/tmp/dataset.zip')
  assert datos_modelo.resolver_ruta_zip('/tmp/dataset.zip') == '/tmp/dataset.zip'


def test_resolver_ruta_zip_desde_env(monkeypatch):
  monkeypatch.setenv('DATASET_ZIP', '/tmp/env.zip')
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: ruta == '/tmp/env.zip')
  assert datos_modelo.resolver_ruta_zip() == '/tmp/env.zip'


def test_resolver_ruta_zip_candidatos(monkeypatch):
  monkeypatch.delenv('DATASET_ZIP', raising=False)
  candidato = datos_modelo.ZIP_CANDIDATES[0]
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: ruta == candidato)
  assert datos_modelo.resolver_ruta_zip() == candidato


def test_resolver_ruta_zip_ignora_vacios(monkeypatch):
  monkeypatch.delenv('DATASET_ZIP', raising=False)
  vistos = []
  def existe(ruta):
    vistos.append(ruta)
    return ruta == datos_modelo.ZIP_CANDIDATES[-1]
  monkeypatch.setattr(datos_modelo.os.path, 'exists', existe)
  assert datos_modelo.resolver_ruta_zip() == datos_modelo.ZIP_CANDIDATES[-1]
  assert None not in vistos


def test_resolver_ruta_zip_sin_archivo_lanza_error(monkeypatch):
  monkeypatch.delenv('DATASET_ZIP', raising=False)
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: False)
  with pytest.raises(FileNotFoundError):
    datos_modelo.resolver_ruta_zip()


def test_preparar_dataset_extrae_zip(monkeypatch, tmp_path):
  creados = []
  class Zip(FakeZip):
    def __init__(self, ruta, modo):
      super().__init__(ruta, modo)
      creados.append(self)
  monkeypatch.setattr(datos_modelo.zipfile, 'ZipFile', Zip)
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: ruta == '/tmp/origen.zip')
  monkeypatch.setattr(datos_modelo.os, 'walk', lambda destino: [(destino, ['train', 'test'], [])])
  train, test = datos_modelo.preparar_dataset('/tmp/origen.zip', str(tmp_path / 'destino'))
  assert creados[0].extractall_llamadas == [str(tmp_path / 'destino')]
  assert train == os.path.join(str(tmp_path / 'destino'), 'train')
  assert test == os.path.join(str(tmp_path / 'destino'), 'test')


def test_preparar_dataset_no_extrae_si_ya_existe(monkeypatch, tmp_path):
  creados = []
  monkeypatch.setattr(datos_modelo.zipfile, 'ZipFile', lambda r, m: creados.append((r, m)))
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: True)
  monkeypatch.setattr(datos_modelo.os, 'walk', lambda destino: [('/raiz', ['train', 'test'], [])])
  datos_modelo.preparar_dataset('/tmp/origen.zip', str(tmp_path))
  assert creados == []


def test_preparar_dataset_usa_directorio_personalizado(monkeypatch, tmp_path):
  destino = tmp_path / 'otro'
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: ruta in (str(destino), '/tmp/origen.zip'))
  monkeypatch.setattr(datos_modelo.os, 'walk', lambda r: [(r, ['train', 'test'], [])])
  train, _ = datos_modelo.preparar_dataset('/tmp/origen.zip', str(destino))
  assert train == os.path.join(str(destino), 'train')


def test_preparar_dataset_error_sin_carpetas(monkeypatch, tmp_path):
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: True)
  monkeypatch.setattr(datos_modelo.os, 'walk', lambda destino: [(destino, ['otra'], [])])
  with pytest.raises(FileNotFoundError, match='train y test'):
    datos_modelo.preparar_dataset('/tmp/origen.zip', str(tmp_path))


def test_preparar_dataset_toma_primer_match(monkeypatch, tmp_path):
  rutas = [('/primero', ['train', 'test'], []), ('/segundo', ['train', 'test'], [])]
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: True)
  monkeypatch.setattr(datos_modelo.os, 'walk', lambda destino: rutas)
  train, test = datos_modelo.preparar_dataset('/tmp/origen.zip', str(tmp_path))
  assert train.endswith(os.path.join('primero', 'train'))
  assert test.endswith(os.path.join('primero', 'test'))


def test_preparar_dataset_pasa_zip_explicito(monkeypatch, tmp_path):
  vistos = []
  monkeypatch.setattr(datos_modelo, 'resolver_ruta_zip', lambda zip_path=None: vistos.append(zip_path) or '/tmp/usado.zip')
  monkeypatch.setattr(datos_modelo.os.path, 'exists', lambda ruta: True)
  monkeypatch.setattr(datos_modelo.os, 'walk', lambda r: [(r, ['train', 'test'], [])])
  datos_modelo.preparar_dataset(zip_path='/tmp/pedido.zip', extract_dir=str(tmp_path))
  assert vistos == ['/tmp/pedido.zip']


def test_preprocesar_lote_delega_en_funcion():
  recibido = []
  def funcion(imagenes):
    recibido.append(imagenes)
    return imagenes * 2
  resultado = datos_modelo.preprocesar_lote(np.ones((1, 2, 2, 3)), funcion=funcion)
  assert np.array_equal(resultado, np.ones((1, 2, 2, 3)) * 2)
  assert len(recibido) == 1


def test_preprocesar_lote_recibe_arreglo():
  arreglo = np.arange(24, dtype='float32').reshape(2, 3, 4)
  resultado = datos_modelo.preprocesar_lote(arreglo, funcion=lambda x: x)
  assert resultado is arreglo


def test_construir_modelo_congela_base():
  espacio, registro = registro_capas()
  base = FakeBase()
  datos_modelo.construir_modelo(base_factory=lambda: base, namespace=espacio)
  assert all(layer.trainable is False for layer in base.layers)


def test_construir_modelo_nombres_de_capas():
  espacio, registro = registro_capas()
  datos_modelo.construir_modelo(base_factory=FakeBase, namespace=espacio)
  assert registro['GAP'][0][1]['name'] == 'gap'
  assert registro['Dense'][0][1]['name'] == 'fc_1'
  assert registro['Dropout'][0][1]['name'] == 'dropout'
  assert registro['Dense'][1][1]['name'] == 'predictions'


def test_construir_modelo_compila_optimizer():
  espacio, registro = registro_capas()
  modelo = datos_modelo.construir_modelo(base_factory=FakeBase, namespace=espacio)
  assert modelo.compile_kwargs['loss'] == 'categorical_crossentropy'
  assert modelo.compile_kwargs['metrics'] == ['accuracy']
  assert isinstance(modelo.compile_kwargs['optimizer'], espacio['Adam'])


def test_construir_modelo_learning_rate_personalizado():
  espacio, registro = registro_capas()
  datos_modelo.construir_modelo(
    learning_rate=0.001, base_factory=FakeBase, namespace=espacio
  )
  assert registro['Adam'] == [0.001]


def test_construir_modelo_usa_base_factory():
  espacio, registro = registro_capas()
  base = FakeBase()
  datos_modelo.construir_modelo(base_factory=lambda: base, namespace=espacio)
  modelo = registro['modelos'][0]
  assert modelo.inputs == 'entrada_base'
  assert modelo.outputs == 'salida_base'


def test_construir_modelo_numero_de_clases_salida():
  espacio, registro = registro_capas()
  datos_modelo.construir_modelo(base_factory=FakeBase, namespace=espacio)
  assert registro['Dense'][1][0][0] == len(datos_modelo.CLASS_NAMES)
  assert registro['Dense'][1][1]['activation'] == 'softmax'


def test_main_prepara_y_construye(monkeypatch):
  llamadas = []
  monkeypatch.setattr(datos_modelo, 'preparar_dataset', lambda: llamadas.append('preparar') or ('/t', '/v'))
  monkeypatch.setattr(datos_modelo, 'construir_modelo', lambda: llamadas.append('construir'))
  datos_modelo.main()
  assert llamadas == ['preparar', 'construir']
