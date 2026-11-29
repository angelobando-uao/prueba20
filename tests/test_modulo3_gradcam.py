from types import SimpleNamespace

import numpy as np
import pytest

import modulo3_gradcam as modulo
from helpers import FakeCV, fake_tf


def modelo_falso():
  return SimpleNamespace(
    inputs=['entrada'],
    output='salida',
    get_layer=lambda nombre: SimpleNamespace(output=f'conv:{nombre}'),
  )


def test_construir_grad_model_registra_entradas_salidas():
  tf = fake_tf()
  grad_model = modulo.construir_grad_model(modelo_falso(), 'capa', tf=tf)
  assert grad_model.inputs == ['entrada']
  assert grad_model.outputs == ['conv:capa', 'salida']
  assert tf.modelos == [grad_model]


def test_construir_grad_model_nombre_default():
  tf = fake_tf()
  grad_model = modulo.construir_grad_model(modelo_falso(), tf=tf)
  assert grad_model.outputs[0] == 'conv:block5_conv3'


def test_construir_grad_model_nombre_personalizado():
  tf = fake_tf()
  grad_model = modulo.construir_grad_model(modelo_falso(), 'block4_conv3', tf=tf)
  assert grad_model.outputs[0] == 'conv:block4_conv3'


def test_construir_grad_model_recibe_imagen():
  tf = fake_tf()
  grad_model = modulo.construir_grad_model(modelo_falso(), tf=tf)
  imagen = np.ones((1, 224, 224, 3))
  grad_model(imagen)
  assert len(grad_model.entradas) == 1
  assert grad_model.entradas[0].shape == imagen.shape


def test_calcular_heatmap_usa_argmax_prediccion():
  tf = fake_tf(predicciones=[[0.8, 0.2]])
  vistos = []
  argmax_original = tf.argmax
  def argmax(x):
    vistos.append(np.asarray(x))
    return argmax_original(x)
  tf.argmax = argmax
  grad_model = modulo.construir_grad_model(modelo_falso(), tf=tf)
  modulo.calcular_heatmap(grad_model, np.ones((1, 2, 2, 3)), tf=tf)
  assert np.array_equal(vistos[0], np.array([0.8, 0.2]))


def test_calcular_heatmap_calcula_gradientes():
  tf = fake_tf()
  cinta = tf.GradientTape()
  tf.GradientTape = lambda: cinta
  grad_model = modulo.construir_grad_model(modelo_falso(), tf=tf)
  modulo.calcular_heatmap(grad_model, np.ones((1, 2, 2, 3)), tf=tf)
  assert len(cinta.gradient_llamadas) == 1


def test_calcular_heatmap_forma_2d():
  tf = fake_tf()
  grad_model = modulo.construir_grad_model(modelo_falso(), tf=tf)
  heatmap = modulo.calcular_heatmap(grad_model, np.ones((1, 2, 2, 3)), tf=tf)
  assert heatmap.shape == (2, 2)


def test_calcular_heatmap_rango_0_a_1():
  tf = fake_tf(conv=np.array([[[[1.0]], [[2.0]]], [[[3.0]], [[4.0]]]]))
  grad_model = modulo.construir_grad_model(modelo_falso(), tf=tf)
  heatmap = modulo.calcular_heatmap(grad_model, np.ones((1, 2, 2, 3)), tf=tf)
  assert heatmap.min() >= 0
  assert heatmap.max() <= 1


def test_calcular_heatmap_descarta_negativos():
  tf = fake_tf(conv=-np.ones((1, 2, 2, 1)))
  grad_model = modulo.construir_grad_model(modelo_falso(), tf=tf)
  heatmap = modulo.calcular_heatmap(grad_model, np.ones((1, 2, 2, 3)), tf=tf)
  assert np.all(heatmap == 0)


def test_calcular_heatmap_sin_division_cero():
  tf = fake_tf(conv=np.zeros((1, 2, 2, 1)))
  grad_model = modulo.construir_grad_model(modelo_falso(), tf=tf)
  heatmap = modulo.calcular_heatmap(grad_model, np.ones((1, 2, 2, 3)), tf=tf)
  assert np.all(np.isfinite(heatmap))


def test_superponer_mapa_rechaza_alpha_negativo():
  with pytest.raises(ValueError, match='alpha'):
    modulo.superponer_mapa(np.ones((2, 2)), np.ones((2, 2, 3)), alpha=-0.1)


def test_superponer_mapa_rechaza_alpha_mayor_a_uno():
  with pytest.raises(ValueError, match='alpha'):
    modulo.superponer_mapa(np.ones((2, 2)), np.ones((2, 2, 3)), alpha=1.2)


def test_superponer_mapa_acepta_alpha_cero():
  cv = FakeCV()
  modulo.superponer_mapa(np.ones((2, 2)), np.ones((10, 20, 3)), alpha=0, cv=cv)
  _, _, wa, _, _, _ = [llamada for llamada in cv.llamadas if llamada[0] == 'addWeighted'][0]
  assert wa == 1.0


def test_superponer_mapa_acepta_alpha_uno():
  cv = FakeCV()
  modulo.superponer_mapa(np.ones((2, 2)), np.ones((10, 20, 3)), alpha=1, cv=cv)
  _, _, wa, _, _, _ = [llamada for llamada in cv.llamadas if llamada[0] == 'addWeighted'][0]
  assert wa == 0.0


def test_superponer_mapa_redimensiona_a_la_imagen():
  cv = FakeCV()
  modulo.superponer_mapa(np.ones((2, 2)), np.ones((10, 20, 3)), cv=cv)
  _, _, tamaño = [llamada for llamada in cv.llamadas if llamada[0] == 'resize'][0]
  assert tamaño == (20, 10)


def test_superponer_mapa_usa_colormap_jet():
  cv = FakeCV()
  modulo.superponer_mapa(np.ones((2, 2)), np.ones((10, 20, 3)), cv=cv)
  _, _, mapa = [llamada for llamada in cv.llamadas if llamada[0] == 'applyColorMap'][0]
  assert mapa == FakeCV.COLORMAP_JET


def test_superponer_mapa_convierte_bgr_a_rgb():
  cv = FakeCV()
  modulo.superponer_mapa(np.ones((2, 2)), np.ones((10, 20, 3)), cv=cv)
  _, _, código = [llamada for llamada in cv.llamadas if llamada[0] == 'cvtColor'][0]
  assert código == FakeCV.COLOR_BGR2RGB


def test_superponer_mapa_suma_ponderada():
  cv = FakeCV()
  modulo.superponer_mapa(np.ones((2, 2)), np.ones((10, 20, 3)), alpha=0.45, cv=cv)
  _, _, wa, _, wb, gamma = [llamada for llamada in cv.llamadas if llamada[0] == 'addWeighted'][0]
  assert (wa, wb, gamma) == (0.55, 0.45, 0)


def test_superponer_mapa_devuelve_resultado():
  cv = FakeCV()
  resultado = modulo.superponer_mapa(np.ones((2, 2)), np.ones((10, 20, 3)), cv=cv)
  assert resultado.shape == (10, 20, 3)


def test_generar_mapa_calor_integra_helpers(monkeypatch):
  orden = []
  monkeypatch.setattr(modulo, 'construir_grad_model', lambda *a, **k: orden.append('modelo') or 'gm')
  monkeypatch.setattr(modulo, 'calcular_heatmap', lambda *a, **k: orden.append('heatmap') or np.ones((2, 2)))
  monkeypatch.setattr(modulo, 'superponer_mapa', lambda *a, **k: orden.append('superponer') or 'resultado')
  resultado = modulo.generar_mapa_calor(modelo_falso(), np.ones((1, 2, 2, 3)), np.ones((10, 20, 3)))
  assert orden == ['modelo', 'heatmap', 'superponer']
  assert resultado == 'resultado'


def test_generar_mapa_calor_pasa_nombre_capa(monkeypatch):
  capturado = []
  monkeypatch.setattr(modulo, 'construir_grad_model', lambda modelo, nombre, tf=None: capturado.append(nombre) or 'gm')
  monkeypatch.setattr(modulo, 'calcular_heatmap', lambda *a, **k: np.ones((2, 2)))
  monkeypatch.setattr(modulo, 'superponer_mapa', lambda *a, **k: 'resultado')
  modulo.generar_mapa_calor(modelo_falso(), np.ones((1, 2, 2, 3)), np.ones((10, 20, 3)), last_conv_layer_name='block4_conv3')
  assert capturado == ['block4_conv3']


def test_generar_mapa_calor_pasa_alpha(monkeypatch):
  capturado = []
  monkeypatch.setattr(modulo, 'construir_grad_model', lambda *a, **k: 'gm')
  monkeypatch.setattr(modulo, 'calcular_heatmap', lambda *a, **k: np.ones((2, 2)))
  def superponer(*args, **kwargs):
    capturado.append(kwargs['alpha'])
    return 'resultado'
  monkeypatch.setattr(modulo, 'superponer_mapa', superponer)
  modulo.generar_mapa_calor(modelo_falso(), np.ones((1, 2, 2, 3)), np.ones((10, 20, 3)), alpha=0.7)
  assert capturado == [0.7]


def test_generar_mapa_calor_usa_modelo_inyectado(monkeypatch):
  capturado = []
  modelo = modelo_falso()
  def construir(modelo_recibido, nombre, tf=None):
    capturado.append(modelo_recibido)
    return 'gm'
  monkeypatch.setattr(modulo, 'construir_grad_model', construir)
  monkeypatch.setattr(modulo, 'calcular_heatmap', lambda *a, **k: np.ones((2, 2)))
  monkeypatch.setattr(modulo, 'superponer_mapa', lambda *a, **k: 'resultado')
  modulo.generar_mapa_calor(modelo, np.ones((1, 2, 2, 3)), np.ones((10, 20, 3)))
  assert capturado == [modelo]


def test_generar_mapa_calor_end_to_end():
  tf = fake_tf()
  cv = FakeCV()
  resultado = modulo.generar_mapa_calor(
    modelo_falso(),
    np.ones((1, 2, 2, 3)),
    np.ones((10, 20, 3)),
    tf_module=tf,
    cv_module=cv,
  )
  assert resultado.shape == (10, 20, 3)
  assert len([llamada for llamada in cv.llamadas if llamada[0] == 'imwrite']) == 0
  assert any(llamada[0] == 'addWeighted' for llamada in cv.llamadas)
