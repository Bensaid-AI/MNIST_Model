import numpy as np 
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd 
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import load_model



model = load_model("my_model.h5")
img = Image.open("test_image.png").convert("L")  # L = grayscale

# resize to 28x28
img = img.resize((28, 28))

# convert to numpy array
img_array = np.array(img)

# invert colors if needed (MNIST = white digit on black background)
img_array = 255 - img_array

# normalize
img_array = img_array / 255.0

# reshape (IMPORTANT)
img_array = img_array.reshape(1, 28, 28)

# predict
prediction = model.predict(img_array)

# get result
digit = np.argmax(prediction)

# show image
plt.imshow(img_array[0], cmap='gray')
plt.title(f"Predicted: {digit}")
plt.axis('off')
plt.show()

print("Prediction:", digit)
