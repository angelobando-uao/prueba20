from types import SimpleNamespace

import numpy as np
import pytest

import modulo4_interfaz_web as modulo
from helpers import FakeCV, FakeFecha, FakePDF


@pytest.fixture
def contexto_pdf(tmp_path):
  pdf = FakePDF()
  cv = FakeCV()

  def generar(**kwargs):
    parametros = dict(
      paciente_nombre='Juan Pérez',
      paciente_id='1061789452',
      diagnostico_principal='NORMAL',
      confianza_normal=0.7,
      confianza_neumonia=0.3,
      img_original_rgb=np.ones((10, 10, 3)),
      img_gradcam_rgb=np.ones((10, 10, 3)) * 0.5,
      fpdf_cls=lambda **opciones: pdf,
      cv=cv,
      ahora=FakeFecha(),
      temp_dir=str(tmp_path),
    )
    parametros.update(kwargs)
    ruta = modulo.generar_reporte_pdf(**parametros)
    return SimpleNamespace(ruta=ruta, pdf=pdf, cv=cv, directorio=str(tmp_path))

  return generar


def test_texto_seguro_none():
  assert modulo.texto_seguro(None) == ''


def test_texto_seguro_vacio():
  assert modulo.texto_seguro('') == ''


def test_texto_seguro_con_espacios():
  assert modulo.texto_seguro('  Juan  ') == '  Juan  '


def test_texto_seguro_caracter_latin1():
  assert modulo.texto_seguro('José') == 'José'


def test_texto_seguro_caracter_fuera_latin1():
  assert modulo.texto_seguro('😀') == '?'


def test_pdf_nombre_por_defecto(contexto_pdf):
  resultado = contexto_pdf(paciente_nombre=None)
  assert 'Paciente: No registrado' in resultado.pdf.textos()


def test_pdf_id_por_defecto(contexto_pdf):
  resultado = contexto_pdf(paciente_id='   ')
  assert 'Documento / ID: N/A' in resultado.pdf.textos()


def test_pdf_nombre_con_espacios(contexto_pdf):
  resultado = contexto_pdf(paciente_nombre='  Ana López  ')
  assert 'Paciente: Ana López' in resultado.pdf.textos()


def test_pdf_id_con_espacios(contexto_pdf):
  resultado = contexto_pdf(paciente_id='  12345  ')
  assert 'Documento / ID: 12345' in resultado.pdf.textos()


def test_pdf_fecha_formateada(contexto_pdf):
  resultado = contexto_pdf()
  assert any('01/02/2024 03:04:05' in texto for texto in resultado.pdf.textos())


def test_pdf_timestamp_unico_microsegundos(contexto_pdf):
  resultado = contexto_pdf()
  assert resultado.ruta.endswith('Informe_Radiologico_20240201_030405_000123.pdf')


def test_pdf_guarda_dos_imagenes(contexto_pdf):
  resultado = contexto_pdf()
  escrituras = [llamada for llamada in resultado.cv.llamadas if llamada[0] == 'imwrite']
  assert len(escrituras) == 2


def test_pdf_convierte_rgb_a_bgr(contexto_pdf):
  resultado = contexto_pdf()
  conversiones = [llamada for llamada in resultado.cv.llamadas if llamada[0] == 'cvtColor']
  assert [llamada[2] for llamada in conversiones] == [
    FakeCV.COLOR_RGB2BGR,
    FakeCV.COLOR_RGB2BGR,
  ]


def test_pdf_rutas_en_directorio_temporal(contexto_pdf):
  resultado = contexto_pdf()
  rutas = [llamada[1] for llamada in resultado.cv.llamadas if llamada[0] == 'imwrite']
  assert todas(rutas + [resultado.ruta], resultado.directorio)


def todas(rutas, directorio):
  return all(ruta.startswith(directorio) for ruta in rutas)


def test_pdf_encabezado(contexto_pdf):
  resultado = contexto_pdf()
  assert 'INFORME DE APOYO DIAGNOSTICO RADIOLOGICO' in resultado.pdf.textos()


def test_pdf_dictamen_neumonia(contexto_pdf):
  resultado = contexto_pdf(diagnostico_principal='NEUMONÍA')
  textos = resultado.pdf.textos()
  assert 'HALLAZGO COMPATIBLE CON NEUMONIA (Opacidad pulmonar detectada)' in textos
  assert 'SIN HALLAZGOS DE NEUMONIA (Patron pulmonar normal)' not in textos


def test_pdf_dictamen_normal(contexto_pdf):
  resultado = contexto_pdf(diagnostico_principal='NORMAL')
  textos = resultado.pdf.textos()
  assert 'SIN HALLAZGOS DE NEUMONIA (Patron pulmonar normal)' in textos
  assert 'HALLAZGO COMPATIBLE CON NEUMONIA (Opacidad pulmonar detectada)' not in textos


def test_pdf_probabilidad_normal(contexto_pdf):
  resultado = contexto_pdf()
  assert 'Probabilidad de Estado NORMAL: 70.00%' in resultado.pdf.textos()


def test_pdf_probabilidad_neumonia(contexto_pdf):
  resultado = contexto_pdf()
  assert 'Probabilidad de NEUMONIA: 30.00%' in resultado.pdf.textos()


def test_pdf_inserta_imagenes(contexto_pdf):
  resultado = contexto_pdf()
  imagenes = [llamada[2] for llamada in resultado.pdf.llamadas if llamada[0] == 'image']
  assert len(imagenes) == 2
  assert imagenes[0]['x'] == 15
  assert imagenes[1]['x'] == 110


def test_pdf_nota_legal(contexto_pdf):
  resultado = contexto_pdf()
  assert any('NOTA CLINICA' in texto for texto in resultado.pdf.textos())


def test_pdf_linea_firma(contexto_pdf):
  resultado = contexto_pdf()
  assert 'Firma / Sello Profesional Medico' in resultado.pdf.textos()


def test_pdf_llama_output(contexto_pdf):
  resultado = contexto_pdf()
  assert ('output', (resultado.ruta,), {}) in resultado.pdf.llamadas


def test_pdf_no_carga_modelo(contexto_pdf, monkeypatch):
  def fallar(*args, **kwargs):
    raise AssertionError('no se debe cargar el modelo')
  monkeypatch.setattr(modulo, 'get_model', fallar)
  resultado = contexto_pdf()
  assert resultado.ruta.endswith('.pdf')
