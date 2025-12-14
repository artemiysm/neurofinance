import tensorflow as tf
from tensorflow import keras  

model = keras.models.load_model("lstm_stock_model.keras")
model.summary()