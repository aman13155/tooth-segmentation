# Run this in your Kaggle notebook (same environment you trained in).
import tensorflow as tf
G = tf.keras.models.load_model('/kaggle/working/final_tooth_mask_generation.h5', compile=False)
converter = tf.lite.TFLiteConverter.from_keras_model(G)
open('/kaggle/working/tooth_model.tflite', 'wb').write(converter.convert())
print('saved tooth_model.tflite')
