from datetime import datetime
import os
import tempfile

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '1')

import cv2
import gradio as gr
import numpy as np
from fpdf import FPDF

from datos_modelo import (
  CLASS_NAMES,
  IMG_SIZE,
  LAST_CONV_LAYER,
  MODEL_PATH,
  preprocesar_lote,
)
from modulo3_gradcam import generar_mapa_calor

_model_cache = {}

CSS_PERSONALIZADO = """
.header-clinico {
    background: linear-gradient(135deg, #0F4C81 0%, #008080 100%);
    color: white;
    padding: 22px 28px;
    border-radius: 12px;
    margin-bottom: 16px;
    box-shadow: 0 4px 12px rgba(15, 76, 129, 0.15);
}
.header-clinico h1 {
    margin: 0 0 6px 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: #FFFFFF !important;
}
.header-clinico p {
    margin: 0;
    font-size: 0.95rem;
    color: #E0F2F1 !important;
}
.tarjeta-resultado-positivo {
    background-color: #FEF2F2;
    border-left: 6px solid #DC2626;
    border-radius: 8px;
    padding: 16px;
    color: #7F1D1D;
}
.tarjeta-resultado-negativo {
    background-color: #ECFDF5;
    border-left: 6px solid #059669;
    border-radius: 8px;
    padding: 16px;
    color: #064E3B;
}
.disclaimer-medico {
    font-size: 0.82rem;
    color: #475569;
    background-color: #E2E8F0;
    padding: 10px 14px;
    border-radius: 8px;
    margin-top: 12px;
}
"""


def get_model(model_path=None, recargar=False):
  """Carga el modelo de forma lazy y reutiliza la instancia en memoria."""
  ruta = model_path or MODEL_PATH
  if recargar or _model_cache.get('ruta') != ruta:
    if not os.path.exists(ruta):
      raise FileNotFoundError(
        f"No se encontró el modelo en '{ruta}'.\n"
        'Ejecuta primero make train para entrenarlo y guardarlo.'
      )
    from keras.models import load_model
    _model_cache.clear()
    _model_cache['ruta'] = ruta
    _model_cache['modelo'] = load_model(ruta)
  return _model_cache['modelo']


def texto_seguro(texto):
  """Convierte texto a latin-1 para las fuentes básicas de FPDF."""
  if not texto:
    return ''
  return str(texto).encode('latin-1', 'replace').decode('latin-1')


def generar_reporte_pdf(
  paciente_nombre,
  paciente_id,
  diagnostico_principal,
  confianza_normal,
  confianza_neumonia,
  img_original_rgb,
  img_gradcam_rgb,
  fpdf_cls=None,
  cv=None,
  ahora=None,
  temp_dir=None,
):
  """Genera un informe clínico en PDF listo para descarga e impresión."""
  cv = cv or cv2
  ahora = ahora or datetime.now()
  fecha_actual = ahora.strftime('%d/%m/%Y %H:%M:%S')
  timestamp_str = ahora.strftime('%Y%m%d_%H%M%S_%f')
  directorio = temp_dir or tempfile.gettempdir()
  nombre_mostrar = texto_seguro(
    paciente_nombre.strip() if paciente_nombre and paciente_nombre.strip() else 'No registrado'
  )
  id_mostrar = texto_seguro(
    paciente_id.strip() if paciente_id and paciente_id.strip() else 'N/A'
  )

  ruta_rx_temp = os.path.join(directorio, f'rx_orig_{timestamp_str}.png')
  ruta_cam_temp = os.path.join(directorio, f'rx_cam_{timestamp_str}.png')
  ruta_pdf_salida = os.path.join(
    directorio, f'Informe_Radiologico_{timestamp_str}.pdf'
  )

  cv.imwrite(ruta_rx_temp, cv.cvtColor(img_original_rgb, cv.COLOR_RGB2BGR))
  cv.imwrite(ruta_cam_temp, cv.cvtColor(img_gradcam_rgb, cv.COLOR_RGB2BGR))

  pdf = (fpdf_cls or FPDF)(orientation='P', unit='mm', format='A4')
  pdf.add_page()
  pdf.set_auto_page_break(auto=True, margin=15)

  pdf.set_fill_color(15, 76, 129)
  pdf.rect(0, 0, 210, 32, 'F')
  pdf.set_text_color(255, 255, 255)
  pdf.set_font('Helvetica', 'B', 16)
  pdf.set_xy(15, 8)
  pdf.cell(0, 8, 'INFORME DE APOYO DIAGNOSTICO RADIOLOGICO', ln=True)
  pdf.set_font('Helvetica', '', 10)
  pdf.set_x(15)
  pdf.cell(
    0,
    6,
    'Sistema de Vision Artificial - Deteccion de Neumonia Toraxica (VGG16 +'
    ' Grad-CAM)',
    ln=True,
  )

  pdf.set_text_color(30, 41, 59)
  pdf.set_xy(15, 38)
  pdf.set_fill_color(241, 245, 249)
  pdf.set_draw_color(203, 213, 225)
  pdf.rect(15, 38, 180, 22, 'DF')

  pdf.set_font('Helvetica', 'B', 10)
  pdf.set_xy(18, 41)
  pdf.cell(90, 6, f'Paciente: {nombre_mostrar}', ln=False)
  pdf.cell(85, 6, f'Fecha y Hora: {fecha_actual}', ln=True)
  pdf.set_x(18)
  pdf.cell(90, 6, f'Documento / ID: {id_mostrar}', ln=False)
  pdf.cell(85, 6, 'Estudio: Radiografia de Torax (AP/PA)', ln=True)

  pdf.set_xy(15, 66)
  pdf.set_font('Helvetica', 'B', 12)
  pdf.set_text_color(15, 76, 129)
  pdf.cell(0, 8, '1. RESULTADO DEL ANALISIS AUTOMATIZADO', ln=True)

  es_neumonia = diagnostico_principal == CLASS_NAMES[1]
  if es_neumonia:
    pdf.set_fill_color(254, 226, 226)
    pdf.set_text_color(153, 27, 27)
    texto_dictamen = (
      'HALLAZGO COMPATIBLE CON NEUMONIA (Opacidad pulmonar detectada)'
    )
  else:
    pdf.set_fill_color(209, 250, 229)
    pdf.set_text_color(6, 95, 70)
    texto_dictamen = 'SIN HALLAZGOS DE NEUMONIA (Patron pulmonar normal)'

  pdf.set_font('Helvetica', 'B', 11)
  pdf.rect(15, 75, 180, 12, 'F')
  pdf.set_xy(18, 78)
  pdf.cell(0, 6, texto_dictamen, ln=True)

  pdf.set_text_color(30, 41, 59)
  pdf.set_font('Helvetica', '', 10)
  pdf.set_xy(15, 91)
  pdf.cell(
    90,
    7,
    f'Probabilidad de Estado NORMAL: {confianza_normal * 100:.2f}%',
    border=1,
  )
  pdf.cell(
    90,
    7,
    f'Probabilidad de NEUMONIA: {confianza_neumonia * 100:.2f}%',
    border=1,
    ln=True,
  )

  pdf.set_xy(15, 105)
  pdf.set_font('Helvetica', 'B', 12)
  pdf.set_text_color(15, 76, 129)
  pdf.cell(0, 8, '2. ANALISIS VISUAL Y EXPLICABILIDAD (MAPA DE CALOR)', ln=True)

  pdf.set_font('Helvetica', 'B', 9)
  pdf.set_text_color(71, 85, 105)
  pdf.set_xy(15, 114)
  pdf.cell(85, 6, 'Radiografia Original Ingresada', align='C')
  pdf.set_xy(110, 114)
  pdf.cell(85, 6, 'Mapa de Calor Grad-CAM (Zonas de Atencion)', align='C')

  pdf.image(ruta_rx_temp, x=15, y=121, w=85, h=85)
  pdf.image(ruta_cam_temp, x=110, y=121, w=85, h=85)

  pdf.set_xy(15, 212)
  pdf.set_font('Helvetica', 'B', 10)
  pdf.set_text_color(15, 76, 129)
  pdf.cell(0, 6, 'Interpretacion del Mapa de Calor:', ln=True)
  pdf.set_font('Helvetica', '', 9)
  pdf.set_text_color(51, 65, 85)
  pdf.multi_cell(
    180,
    5,
    'Las areas resaltadas en tonalidades calidas (rojo/amarillo) indican las'
    ' regiones anatomicas con mayor peso en la decision de la red neuronal'
    ' convolucional. Las tonalidades frias (azul) representan zonas sin'
    ' relevancia patologica significativa para la clasificacion.',
  )

  pdf.set_xy(15, 242)
  pdf.set_font('Helvetica', 'I', 8)
  pdf.set_text_color(100, 116, 139)
  pdf.multi_cell(
    180,
    4,
    'NOTA CLINICA: Este reporte es generado por un sistema de inteligencia'
    ' artificial como herramienta de tamizaje y apoyo diagnostico. No'
    ' sustituye el criterio, la lectura ni el diagnostico definitivo emitido'
    ' por un medico radiologo o especialista.',
  )

  pdf.set_xy(15, 268)
  pdf.set_draw_color(100, 116, 139)
  pdf.line(15, 268, 95, 268)
  pdf.set_font('Helvetica', '', 9)
  pdf.cell(80, 5, 'Firma / Sello Profesional Medico', align='C')

  pdf.output(ruta_pdf_salida)
  return ruta_pdf_salida


def preparar_imagen(imagen_entrada, cv=None):
  """Normaliza escala de grises, RGBA o RGB a RGB."""
  cv = cv or cv2
  if len(imagen_entrada.shape) == 2:
    return cv.cvtColor(imagen_entrada, cv.COLOR_GRAY2RGB)
  if imagen_entrada.shape[2] == 4:
    return cv.cvtColor(imagen_entrada, cv.COLOR_RGBA2RGB)
  return imagen_entrada.copy()


def diagnosticar_radiografia(
  imagen_entrada,
  paciente_nombre,
  paciente_id,
  model=None,
  generador_mapa=None,
  generador_reporte=None,
  preprocesar=None,
):
  """Clasifica la radiografía, genera Grad-CAM y el informe PDF."""
  if imagen_entrada is None:
    return (
      "<div class='disclaimer-medico'>Por favor, cargue una radiografía en"
      ' formato PNG, JPG o JPEG antes de analizar.</div>',
      None,
      None,
      None,
    )

  original_rgb = preparar_imagen(imagen_entrada)
  img_resized = cv2.resize(original_rgb, IMG_SIZE)
  preprocesar = preprocesar or preprocesar_lote
  img_batch = np.expand_dims(preprocesar(img_resized), axis=0)

  modelo = model or get_model()
  preds = modelo.predict(img_batch, verbose=0)[0]
  prob_normal = float(preds[0])
  prob_neumonia = float(preds[1])
  probabilidades = {
    CLASS_NAMES[0]: prob_normal,
    CLASS_NAMES[1]: prob_neumonia,
  }

  if prob_neumonia >= prob_normal:
    diagnostico_final = CLASS_NAMES[1]
    tarjeta_html = f"""
        <div class="tarjeta-resultado-positivo">
            <h3 style="margin:0 0 6px 0; color:#991B1B;">⚠️ POSITIVO PARA NEUMONÍA ({prob_neumonia*100:.1f}% de confianza)</h3>
            <p style="margin:0; font-size:0.92rem;">Se detectan patrones de opacidad compatibles con proceso neumónico. Revise las zonas iluminadas en rojo/amarillo en el mapa de calor Grad-CAM.</p>
        </div>
        """
  else:
    diagnostico_final = CLASS_NAMES[0]
    tarjeta_html = f"""
        <div class="tarjeta-resultado-negativo">
            <h3 style="margin:0 0 6px 0; color:#065F46;">✅ RADIOGRAFÍA NORMAL ({prob_normal*100:.1f}% de confianza)</h3>
            <p style="margin:0; font-size:0.92rem;">No se identifican patrones radiológicos significativos asociados a neumonía.</p>
        </div>
        """

  generar = generador_mapa or generar_mapa_calor
  mapa_calor = generar(
    model=modelo,
    img_array=img_batch,
    original_img=original_rgb,
    last_conv_layer_name=LAST_CONV_LAYER,
    alpha=0.45,
  )

  reporte = generador_reporte or generar_reporte_pdf
  ruta_pdf = reporte(
    paciente_nombre=paciente_nombre,
    paciente_id=paciente_id,
    diagnostico_principal=diagnostico_final,
    confianza_normal=prob_normal,
    confianza_neumonia=prob_neumonia,
    img_original_rgb=original_rgb,
    img_gradcam_rgb=mapa_calor,
  )
  return tarjeta_html, probabilidades, mapa_calor, ruta_pdf


def construir_app():
  """Construye la interfaz Gradio sin cargar el modelo hasta la inferencia."""
  tema = gr.themes.Soft(
    primary_hue=gr.themes.colors.sky,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont('Inter'), 'Arial', 'sans-serif'],
  ).set(
    body_background_fill='#F4F8FB',
    block_background_fill='#FFFFFF',
    block_border_color='#D6E4F0',
    block_title_text_color='#0F4C81',
    button_primary_background_fill='#0F4C81',
    button_primary_background_fill_hover='#0A355C',
    button_primary_text_color='#FFFFFF',
  )

  with gr.Blocks(
    theme=tema,
    css=CSS_PERSONALIZADO,
    title='Sistema Clínico - Detección de Neumonía',
  ) as app:
    gr.HTML("""
      <div class="header-clinico">
          <h1>🩺 Sistema de Apoyo Diagnóstico: Detección de Neumonía Torácica</h1>
          <p>Análisis radiológico asistido por Deep Learning (VGG16) y explicabilidad visual mediante mapas de calor Grad-CAM</p>
      </div>
      """)

    with gr.Row():
      with gr.Column(scale=5):
        gr.Markdown('### 1. Datos del Paciente e Imagen Radiográfica')
        with gr.Row():
          input_nombre = gr.Textbox(
            label='Nombre Completo del Paciente (Opcional)',
            placeholder='Ej. Juan Pérez',
          )
          input_id = gr.Textbox(
            label='Documento / Historia Clínica', placeholder='Ej. 1061789452'
          )

        entrada_rx = gr.Image(
          label='Cargar Radiografía de Tórax (Soporta PNG, JPG, JPEG)',
          type='numpy',
          height=360,
          sources=['upload', 'clipboard'],
        )

        with gr.Row():
          boton_limpiar = gr.ClearButton(
            value='Limpiar Consulta', variant='secondary'
          )
          boton_analizar = gr.Button('🔬 Analizar y Generar Informe PDF', variant='primary')

      with gr.Column(scale=6):
        gr.Markdown('### 2. Resultado Clínico y Explicabilidad Visual')
        salida_tarjeta = gr.HTML(
          value=(
            "<div class='disclaimer-medico'>En espera de imagen"
            ' radiográfica para iniciar el análisis.</div>'
          )
        )

        with gr.Row():
          salida_diagnostico = gr.Label(
            num_top_classes=2, label='Distribución de Probabilidad'
          )
          salida_pdf = gr.File(
            label='📄 Informe Médico en PDF (Listo para Imprimir)',
            interactive=False,
          )

        salida_calor = gr.Image(
          label='Mapa de Calor Grad-CAM (Áreas de Activación Pulmonar)',
          height=340,
        )

    gr.HTML("""
      <div class="disclaimer-medico">
          <strong>Aviso Médico:</strong> Esta herramienta utiliza inteligencia artificial con fines académicos y de apoyo al tamizaje clínico. Todo resultado debe ser validado por un profesional de la salud.
      </div>
      """)

    boton_analizar.click(
      fn=diagnosticar_radiografia,
      inputs=[entrada_rx, input_nombre, input_id],
      outputs=[salida_tarjeta, salida_diagnostico, salida_calor, salida_pdf],
    )

    boton_limpiar.add([
      input_nombre,
      input_id,
      entrada_rx,
      salida_tarjeta,
      salida_diagnostico,
      salida_calor,
      salida_pdf,
    ])
  return app


def main():
  construir_app().launch(
    server_name='127.0.0.1', server_port=7860, inbrowser=True
  )


if __name__ == '__main__':
  main()
