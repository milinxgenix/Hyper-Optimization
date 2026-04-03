import numpy as np
from tensorflow import keras
from model import create_model

# Load once globally
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_train = x_train.reshape(-1, 784)

def evaluate_model(params):

    lr, neurons, dropout = params
    model = create_model(lr, neurons, dropout)

    history = model.fit(
        x_train, y_train,
        epochs=2,
        batch_size=128,
        validation_split=0.2,
        verbose=0
    )

    return (history.history['val_accuracy'][-1],)

