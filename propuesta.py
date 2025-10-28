import numpy as np
import tensorflow as tf
from tensorflow import keras

# --- CARGAR LOS DATOS  ---

vocab_size = 10000
(train_data, train_labels), (test_data, test_labels) = keras.datasets.imdb.load_data(num_words=vocab_size, index_from=3)

max_length = 256

train_data = keras.preprocessing.sequence.pad_sequences(train_data,
                                                        value=0,
                                                        padding='post', 
                                                        maxlen=max_length)

test_data = keras.preprocessing.sequence.pad_sequences(test_data,
                                                       value=0,
                                                       padding='post',
                                                       maxlen=max_length)

# --- Arquitectura) ---

embedding_dim = 16

modelo = keras.Sequential([

    keras.layers.Embedding(vocab_size, embedding_dim, input_length=max_length),
    
    keras.layers.GlobalAveragePooling1D(),
    
    keras.layers.Dense(16, activation='relu'),
    
    keras.layers.Dense(1, activation='sigmoid')
])

# --- COMPILAR EL MODELO ---
modelo.compile(
    optimizer='adam',                # Optimizador estándar
    loss='binary_crossentropy',      
    metrics=['accuracy']             
)

# Imprime un resumen de la arquitectura
modelo.summary()

# --- ENTRENAMIENTO ---
print("\n--- Comenzando Entrenamiento ---")

historial = modelo.fit(
    train_data,
    train_labels,
    epochs=30,
    batch_size=512,
    validation_data=(test_data, test_labels),
    verbose=1
)
print("--- Modelo Entrenado ---")

# ---PRUEBAS ---
print("\n--- Evaluando Modelo ---")
loss, accuracy = modelo.evaluate(test_data, test_labels)
print(f"Precisión (Accuracy) en datos de prueba: {accuracy * 100:.2f}%")