# ================================
# AUTOENCODER FULL IMPLEMENTATION
# ================================

# ---------- IMPORTS ----------
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks
from sklearn.manifold import TSNE

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# ---------- LOAD DATA ----------
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Raw Train Shape:", x_train.shape)

# Normalize
x_train = x_train.astype('float32') / 255.0
x_test  = x_test.astype('float32') / 255.0

# Flatten
x_train = x_train.reshape(len(x_train), -1)
x_test  = x_test.reshape(len(x_test), -1)

print("Processed Train Shape:", x_train.shape)

# ---------- BUILD MODEL ----------
encoder_input = keras.Input(shape=(784,), name='encoder_input')

# Encoder
x = layers.Dense(128, activation='relu')(encoder_input)
x = layers.Dense(64, activation='relu')(x)
bottleneck = layers.Dense(32, activation='relu', name='bottleneck')(x)

# Decoder
x = layers.Dense(64, activation='relu')(bottleneck)
x = layers.Dense(128, activation='relu')(x)
decoder_output = layers.Dense(784, activation='sigmoid')(x)

# Model
autoencoder = Model(inputs=encoder_input, outputs=decoder_output)
autoencoder.summary()

# ---------- COMPILE ----------
autoencoder.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['mae']
)

# ---------- CALLBACKS ----------
early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3
)

checkpoint = callbacks.ModelCheckpoint(
    'best_model.keras',
    monitor='val_loss',
    save_best_only=True
)

# ---------- TRAIN ----------
history = autoencoder.fit(
    x_train, x_train,
    epochs=30,
    batch_size=256,
    validation_data=(x_test, x_test),
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1
)

# ---------- RECONSTRUCTION ----------
reconstructed = autoencoder.predict(x_test)

# ---------- ENCODER MODEL ----------
encoder_model = Model(
    inputs=autoencoder.input,
    outputs=autoencoder.get_layer('bottleneck').output
)

# ---------- PLOT RECONSTRUCTION ----------
def plot_reconstruction(originals, reconstructions, n=10):
    plt.figure(figsize=(10, 4))
    for i in range(n):
        # Original
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(originals[i].reshape(28, 28), cmap='gray')
        plt.axis('off')

        # Reconstructed
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(reconstructions[i].reshape(28, 28), cmap='gray')
        plt.axis('off')

    plt.show()

plot_reconstruction(x_test, reconstructed)

# ---------- LOSS CURVE ----------
def plot_loss(history):
    plt.figure(figsize=(8,5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training vs Validation Loss')
    plt.show()

plot_loss(history)

# ---------- LATENT SPACE (t-SNE) ----------
latent_vectors = encoder_model.predict(x_test[:2000])

tsne = TSNE(n_components=2, random_state=42)
latent_2d = tsne.fit_transform(latent_vectors)

plt.figure(figsize=(8,6))
plt.scatter(latent_2d[:,0], latent_2d[:,1], c=y_test[:2000], cmap='tab10', s=5)
plt.colorbar()
plt.title("t-SNE Latent Space")
plt.show()

# ---------- RECONSTRUCTION ERROR ----------
errors = np.mean(np.square(x_test - reconstructed), axis=1)

print("Mean Reconstruction Error:", errors.mean())
print("Max Reconstruction Error:", errors.max())