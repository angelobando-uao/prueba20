from types import SimpleNamespace

import numpy as np
import pytest
import keras.models

import modulo4_interfaz_web as modulo
from helpers import FakeCV, FakeModeloPrediccion


@pytest.fixture
def contexto_diagnostico():
  modelo = FakeModeloPrediccion([0.2, 0.8])
  mapa = np.ones((10, 20, 3)) * 0.3
  ruta_pdf = '/tmp/informe.pdf'
  llamadas_mapa = []
  llamadas_reporte = []

  def generar_mapa(**kwargs):
    llamadas_mapa.append(kwargs)
    return mapa

  def generar_reporte(**kwargs):
    llamadas_reporte.append(kwargs)
    return ruta_pdf

  imagen = np.ones((30, 40, 3), dtype=np.uint8)

  def ejecutar(**kwargs):
    parametros = dict(
      imagen_entrada=imagen,
      paciente_nombre='Ana',
      paciente_id='1',
      model=modelo,
      generador_mapa=generar_mapa,
      generador_reporte=generar_reporte,
      preprocesar=lambda x: x,
    )
    parametros.update(kwargs)
    return modulo.diagnosticar_radiografia(**parametros)

  return SimpleNamespace(
    modelo=modelo,
    mapa=mapa,
    ruta_pdf=ruta_pdf,
    llamadas_mapa=llamadas_mapa,
    llamadas_reporte=llamadas_reporte,
    imagen=imagen,
    ejecutar=ejecutar,
  )


def test_sin_imagen_devuelve_cuatro_valores(contexto_diagnostico):
  assert len(contexto_diagnostico.ejecutar(imagen_entrada=None)) == 4


def test_sin_imagen_mensaje(contexto_diagnostico):
  tarjeta, probabilidades, mapa, pdf = contexto_diagnostico.ejecutar(imagen_entrada=None)
  assert 'cargue una radiografía' in tarjeta
  assert (probabilidades, mapa, pdf) == (None, None, None)


def test_sin_imagen_no_llama_modelo(contexto_diagnostico, monkeypatch):
  def fallar(*args, **kwargs):
    raise AssertionError('no se debe cargar el modelo')
  monkeypatch.setattr(modulo, 'get_model', fallar)
  contexto_diagnostico.ejecutar(imagen_entrada=None)


def test_preparar_imagen_gris_llama_cvtcolor():
  cv = FakeCV()
  imagen = np.ones((10, 20), dtype=np.uint8)
  resultado = modulo.preparar_imagen(imagen, cv=cv)
  assert [llamada[2] for llamada in cv.llamadas] == [FakeCV.COLOR_GRAY2RGB]
  assert resultado.shape == (10, 20, 3)


def test_preparar_imagen_rgba_llama_cvtcolor():
  cv = FakeCV()
  imagen = np.ones((10, 20, 4), dtype=np.uint8)
  resultado = modulo.preparar_imagen(imagen, cv=cv)
  assert [llamada[2] for llamada in cv.llamadas] == [FakeCV.COLOR_RGBA2RGB]
  assert resultado.shape == (10, 20, 3)


def test_preparar_imagen_rgb_devuelve_copia():
  imagen = np.ones((10, 20, 3))
  resultado = modulo.preparar_imagen(imagen)
  assert resultado is not imagen
  assert np.array_equal(resultado, imagen)


def test_preparar_imagen_rgb_no_modifica_original():
  imagen = np.ones((10, 20, 3))
  imagen[0, 0, 0] = 5
  resultado = modulo.preparar_imagen(imagen)
  resultado[0, 0, 0] = 9
  assert imagen[0, 0, 0] == 5


def test_diagnostico_redimensiona(contexto_diagnostico, monkeypatch):
  cv = FakeCV()
  monkeypatch.setattr(modulo, 'cv2', cv)
  contexto_diagnostico.ejecutar()
  tamaños = [llamada[2] for llamada in cv.llamadas if llamada[0] == 'resize']
  assert tamaños == [(224, 224)]


def test_diagnostico_preprocesa_antes_del_batch(contexto_diagnostico):
  llamados = []
  def preprocesar(imagen):
    llamados.append(imagen.shape)
    return np.zeros_like(imagen)
  contexto_diagnostico.ejecutar(preprocesar=preprocesar)
  assert llamados == [(224, 224, 3)]
  assert np.all(contexto_diagnostico.modelo.predicciones[0][0] == 0)


def test_diagnostico_batch_shape(contexto_diagnostico):
  contexto_diagnostico.ejecutar()
  imagenes, verbose = contexto_diagnostico.modelo.predicciones[0]
  assert imagenes.shape == (1, 224, 224, 3)
  assert verbose == 0


def test_diagnostico_probabilidades_orden(contexto_diagnostico):
  _, probabilidades, _, _ = contexto_diagnostico.ejecutar()
  assert probabilidades == {'NORMAL': 0.2, 'NEUMONÍA': 0.8}


def test_diagnostico_positivo(contexto_diagnostico):
  tarjeta, _, _, _ = contexto_diagnostico.ejecutar()
  assert 'POSITIVO PARA NEUMONÍA' in tarjeta


def test_diagnostico_negativo(contexto_diagnostico):
  contexto_diagnostico.modelo.probabilidades = [0.9, 0.1]
  tarjeta, _, _, _ = contexto_diagnostico.ejecutar()
  assert 'RADIOGRAFÍA NORMAL' in tarjeta


def test_diagnostico_empate_es_neumonia(contexto_diagnostico):
  contexto_diagnostico.modelo.probabilidades = [0.5, 0.5]
  tarjeta, _, _, _ = contexto_diagnostico.ejecutar()
  assert 'POSITIVO PARA NEUMONÍA' in tarjeta


def test_html_positivo_contiene_clase_css(contexto_diagnostico):
  tarjeta, _, _, _ = contexto_diagnostico.ejecutar()
  assert 'tarjeta-resultado-positivo' in tarjeta


def test_html_negativo_contiene_clase_css(contexto_diagnostico):
  contexto_diagnostico.modelo.probabilidades = [0.9, 0.1]
  tarjeta, _, _, _ = contexto_diagnostico.ejecutar()
  assert 'tarjeta-resultado-negativo' in tarjeta


def test_llama_gradcam_con_alpha(contexto_diagnostico):
  contexto_diagnostico.ejecutar()
  assert contexto_diagnostico.llamadas_mapa[0]['alpha'] == 0.45


def test_llama_gradcam_con_capa(contexto_diagnostico):
  contexto_diagnostico.ejecutar()
  assert contexto_diagnostico.llamadas_mapa[0]['last_conv_layer_name'] == 'block5_conv3'


def test_llama_gradcam_con_modelo(contexto_diagnostico):
  contexto_diagnostico.ejecutar()
  assert contexto_diagnostico.llamadas_mapa[0]['model'] is contexto_diagnostico.modelo


def test_reporte_recibe_parametros(contexto_diagnostico):
  contexto_diagnostico.ejecutar()
  reporte = contexto_diagnostico.llamadas_reporte[0]
  assert reporte['paciente_nombre'] == 'Ana'
  assert reporte['paciente_id'] == '1'
  assert reporte['diagnostico_principal'] == 'NEUMONÍA'
  assert reporte['confianza_normal'] == 0.2
  assert reporte['confianza_neumonia'] == 0.8


def test_devuelve_mapa_y_ruta_pdf(contexto_diagnostico):
  _, _, mapa, ruta = contexto_diagnostico.ejecutar()
  assert mapa is contexto_diagnostico.mapa
  assert ruta == contexto_diagnostico.ruta_pdf


def test_usa_modelo_inyectado(contexto_diagnostico, monkeypatch):
  def fallar(*args, **kwargs):
    raise AssertionError('no se debe cargar el modelo')
  monkeypatch.setattr(modulo, 'get_model', fallar)
  contexto_diagnostico.ejecutar()


def test_get_model_falla_sin_archivo(monkeypatch, tmp_path):
  monkeypatch.setattr(modulo, '_model_cache', {})
  monkeypatch.setattr(modulo.os.path, 'exists', lambda ruta: False)
  with pytest.raises(FileNotFoundError, match='modelo'):
    modulo.get_model(str(tmp_path / 'ausente.keras'))


def test_get_model_cachea_y_recarga(monkeypatch):
  cargados = []
  monkeypatch.setattr(modulo, '_model_cache', {})
  monkeypatch.setattr(modulo.os.path, 'exists', lambda ruta: True)
  def cargar(ruta):
    cargados.append(ruta)
    return SimpleNamespace(ruta=ruta)
  monkeypatch.setattr(keras.models, 'load_model', cargar)
  primero = modulo.get_model('/tmp/modelo.keras')
  segundo = modulo.get_model('/tmp/modelo.keras')
  tercero = modulo.get_model('/tmp/modelo.keras', recargar=True)
  assert primero is segundo
  assert tercero is not primero
  assert cargados == ['/tmp/modelo.keras', '/tmp/modelo.keras']
