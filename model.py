import tensorflow as tf

def create_model(lr, neurons, dropout):
    """
    Creates and compiles a feedforward neural network model.

    Parameters:
        lr (float): Learning rate
        neurons (int): Number of neurons in hidden layer
        dropout (float): Dropout rate

    Returns:
        tf.keras.Model: Compiled Keras model
    """

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(
            units=int(neurons),
            activation='relu',
            input_shape=(784,)
        ),
        tf.keras.layers.Dropout(rate=dropout),
        tf.keras.layers.Dense(
            units=10,
            activation='softmax'
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
