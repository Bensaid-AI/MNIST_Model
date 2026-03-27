import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd 
import tensorflow as tf
from tensorflow import keras
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppresses INFO and WARNING messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
print(f"Train: {x_train.shape}, Labels: {y_train.shape}")
print(f"Test: {x_test.shape}, Labels: {y_test.shape}")

plt.figure(figsize=(10, 5))
# print(x_train[1])
# for i in range(10):
#     plt.subplot(2, 5, i + 1)
#     plt.imshow(x_train[i], cmap="gray")
#     plt.title(f"Label: {y_train[i]}")
#     plt.axis("off")

# plt.show()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train1 = x_train.reshape(-1, 28 * 28) #(60000, 28, 28)
x_test1 = x_test.reshape(-1, 28 * 28)

# print(f"Nouvelle dimension des images: {x_train1.shape}")

# print(x_train1[1])

model = keras.Sequential([
 keras.layers.Flatten(input_shape=(28, 28)),   # Transforme automatiquement l’image en 784 pixels
 keras.layers.Dense(128, activation='relu'),
 keras.layers.Dense(10, activation='softmax')
])
model.summary()
y_train, y_test= keras.utils.to_categorical(y_train, 10), keras.utils.to_categorical(y_test, 10)
y_train, y_test

print(f"Train: {x_train.shape}, Labels: {y_train.shape}")
print(f"Test: {x_test.shape}, Labels: {y_test.shape}")

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# history for the model 
history = model.fit(x_train, y_train, epochs=5)

model.save("my_model.h5")

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print("Accuracy:", test_acc)
print("Loss:", test_loss)

# at this parte we see the loss and accuracy graphes 
train_loss = history.history['loss']
train_acc = history.history['accuracy']

plt.figure(figsize=(12, 5))


plt.subplot(1, 2, 1)
plt.plot(train_loss, label='Loss Entraînement')
plt.xlabel('Épochs')
plt.ylabel('Loss')
plt.title('Évolution de la Loss')
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(train_acc, label='Accuracy Entraînement')
plt.xlabel('Épochs')
plt.ylabel('Accuracy')
plt.title('Évolution de Accuracy')
plt.legend()
plt.show()

# the model here predict 6 new images
predictions = model.predict(x_test[:6])
pred_labels = np.argmax(predictions, axis=1) 
# Affichage des prédictions dans une grille 3x2
plt.figure(figsize=(8, 10))
for i in range(6):
    plt.subplot(3, 2, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
    plt.title(f"Pred: {pred_labels[i]}\nTrue: {y_test[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()



