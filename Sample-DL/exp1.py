import tensorflow as tf
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

# Load and normalize data
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Create binary labels: 1 if digit is 3 or 9, else 0
y_train_binary = np.isin(y_train, [3, 9]).astype(np.float32)
y_test_binary = np.isin(y_test, [3, 9]).astype(np.float32)

# Build the model
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile model with correct spelling
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train the model
model.fit(x_train, y_train_binary, epochs=5,
          validation_data=(x_test, y_test_binary))

# Predict a sample
index = 0
sample = x_test[index]
pred = model.predict(sample.reshape(1, 28, 28))
pred_class = int(pred[0][0] > 0.5)
print("Actual digit:", y_test[index])
print("Predicted:", "3 or 9" if pred_class else "not 3 or 9")

# Display the image
plt.imshow(sample, cmap='gray')
plt.title(f"Predicted: {'3 or 9' if pred_class else 'not 3 or 9'}")
plt.axis('off')
plt.show()
