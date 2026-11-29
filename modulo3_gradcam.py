import cv2
import numpy as np

from datos_modelo import LAST_CONV_LAYER


def construir_grad_model(model, last_conv_layer_name=LAST_CONV_LAYER, tf=None):
  """Construye el modelo auxiliar que expone convolución y predicción."""
  if tf is None:
    import tensorflow as tf
  return tf.keras.models.Model(
    inputs=getattr(model, 'input', model.inputs),
    outputs=[
      model.get_layer(last_conv_layer_name).output,
      model.output,
    ],
  )


def calcular_heatmap(grad_model, img_array, tf=None):
  """Calcula el mapa de calor normalizado usando GradientTape."""
  if tf is None:
    import tensorflow as tf
  with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(img_array)
    pred_index = tf.argmax(predictions[0])
    class_channel = predictions[:, pred_index]

  grads = tape.gradient(class_channel, conv_outputs)
  pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
  conv_outputs = conv_outputs[0]
  heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
  heatmap = tf.squeeze(heatmap)
  heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
  return heatmap.numpy()


def superponer_mapa(heatmap, original_img, alpha=0.45, cv=None, np_module=None):
  """Redimensiona, colorea y superpone el mapa sobre la radiografía."""
  if not 0 <= alpha <= 1:
    raise ValueError('alpha debe estar entre 0 y 1')
  cv = cv or cv2
  np_module = np_module or np
  heatmap_resized = cv.resize(
    heatmap, (original_img.shape[1], original_img.shape[0])
  )
  heatmap_uint8 = np_module.uint8(255 * heatmap_resized)
  heatmap_colored = cv.applyColorMap(heatmap_uint8, cv.COLORMAP_JET)
  heatmap_colored = cv.cvtColor(heatmap_colored, cv.COLOR_BGR2RGB)
  return cv.addWeighted(original_img, 1 - alpha, heatmap_colored, alpha, 0)


def generar_mapa_calor(
  model,
  img_array,
  original_img,
  last_conv_layer_name=LAST_CONV_LAYER,
  alpha=0.45,
  tf_module=None,
  cv_module=None,
):
  """Genera y superpone el mapa de calor Grad-CAM sobre la radiografía."""
  grad_model = construir_grad_model(model, last_conv_layer_name, tf=tf_module)
  heatmap = calcular_heatmap(grad_model, img_array, tf=tf_module)
  return superponer_mapa(heatmap, original_img, alpha=alpha, cv=cv_module)
