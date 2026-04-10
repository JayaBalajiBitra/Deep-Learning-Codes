# Import required libraries
import numpy as np
import keras
import keras.backend as K
from keras.layers import Dense, Activation, LeakyReLU
from keras.models import Sequential
from keras.optimizers import Adam
import matplotlib.pyplot as plt

# Load MNIST dataset (handwritten digits)
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

# -----------------------------------------------------------
# Visualization of sample training images
# -----------------------------------------------------------
plt.figure(figsize=(5, 4))
for i in range(20):
    plt.subplot(4, 5, i + 1)
    plt.imshow(X_train[i], cmap='gray')   # display grayscale image
    plt.xticks([])
    plt.yticks([])
plt.tight_layout()
plt.show()

# Display shape of a single sample image
sample = X_train[17]
plt.figure(figsize=(3, 2))
plt.title(sample.shape)   # expected shape: (28, 28)
plt.imshow(sample, cmap='gray')
plt.show()

# -----------------------------------------------------------
# Function to generate latent space samples
# -----------------------------------------------------------
def make_latent_samples(n_samples, sample_size):
    """
    Generates random samples from a normal distribution.
    
    Parameters:
        n_samples (int): Number of samples
        sample_size (int): Dimension of latent vector
    
    Returns:
        numpy.ndarray: Random latent vectors
    """
    return np.random.normal(loc=0, scale=1, size=(n_samples, sample_size))

# -----------------------------------------------------------
# Function to control trainability of model layers
# -----------------------------------------------------------
def make_trainable(model, trainable):
    """
    Sets the trainable property for all layers in a model.
    
    Parameters:
        model: Keras model
        trainable (bool): Trainable flag
    """
    for layer in model.layers:
        layer.trainable = trainable

# -----------------------------------------------------------
# GAN model creation function
# -----------------------------------------------------------
def make_simple_GAN(sample_size, 
                    g_hidden_size, 
                    d_hidden_size, 
                    leaky_alpha, 
                    g_learning_rate,
                    d_learning_rate):
    """
    Constructs Generator, Discriminator, and GAN models.
    """
    K.clear_session()
    
    # Generator model
    generator = Sequential([
        Dense(g_hidden_size, input_shape=(sample_size,)),
        LeakyReLU(alpha=leaky_alpha),
        Dense(784),
        Activation('tanh')  # output scaled between [-1, 1]
    ], name='generator')    

    # Discriminator model
    discriminator = Sequential([
        Dense(d_hidden_size, input_shape=(784,)),
        LeakyReLU(alpha=leaky_alpha),
        Dense(1),
        Activation('sigmoid')  # binary classification
    ], name='discriminator')    
    
    # Combined GAN model
    gan = Sequential([
        generator,
        discriminator
    ])
    
    # Compile discriminator
    discriminator.compile(
        optimizer=Adam(learning_rate=d_learning_rate),
        loss='binary_crossentropy'
    )
    
    # Freeze discriminator while training GAN
    make_trainable(discriminator, False)
    
    # Compile GAN
    gan.compile(
        optimizer=Adam(learning_rate=g_learning_rate),
        loss='binary_crossentropy'
    )
    
    return gan, generator, discriminator

# -----------------------------------------------------------
# Data preprocessing
# -----------------------------------------------------------
def preprocess(x):
    """
    Reshapes and normalizes image data to range [-1, 1].
    """
    x = x.reshape(-1, 784)     # flatten 28x28 images
    x = np.float32(x)
    x = (x / 255.0 - 0.5) * 2  # normalization
    return np.clip(x, -1, 1)

# Convert training and test data
X_train_real = preprocess(X_train)
X_test_real  = preprocess(X_test)

# -----------------------------------------------------------
# Reverse preprocessing for visualization
# -----------------------------------------------------------
def deprocess(x):
    """
    Converts normalized data back to image format.
    """
    x = (x / 2 + 1) * 255
    x = np.clip(x, 0, 255)
    x = np.uint8(x)
    return x.reshape(28, 28)

# -----------------------------------------------------------
# Label generation for GAN training
# -----------------------------------------------------------
def make_labels(size):
    """
    Creates labels for real and fake samples.
    """
    return np.ones((size, 1)), np.zeros((size, 1))

# -----------------------------------------------------------
# Hyperparameters
# -----------------------------------------------------------
sample_size     = 100
g_hidden_size   = 128
d_hidden_size   = 128
leaky_alpha     = 0.01
g_learning_rate = 0.0001
d_learning_rate = 0.001
epochs          = 100
batch_size      = 64
eval_size       = 16
smooth          = 0.1  # label smoothing

# Training labels
y_train_real, y_train_fake = make_labels(batch_size)
y_eval_real,  y_eval_fake  = make_labels(eval_size)

# Create models
gan, generator, discriminator = make_simple_GAN(
    sample_size, 
    g_hidden_size, 
    d_hidden_size, 
    leaky_alpha, 
    g_learning_rate,
    d_learning_rate
)

# -----------------------------------------------------------
# GAN Training Loop
# -----------------------------------------------------------
losses = []

for e in range(epochs):
    for i in range(len(X_train_real) // batch_size):
        
        # Select real images
        X_batch_real = X_train_real[i * batch_size:(i + 1) * batch_size]
        
        # Generate fake images
        latent_samples = make_latent_samples(batch_size, sample_size)
        X_batch_fake = generator.predict_on_batch(latent_samples)
        
        # Train discriminator
        make_trainable(discriminator, True)
        discriminator.train_on_batch(X_batch_real, y_train_real * (1 - smooth))
        discriminator.train_on_batch(X_batch_fake, y_train_fake)

        # Train generator via GAN (discriminator frozen)
        make_trainable(discriminator, False)
        gan.train_on_batch(latent_samples, y_train_real)
    
    # -------------------------------------------------------
    # Evaluation after each epoch
    # -------------------------------------------------------
    X_eval_real = X_test_real[np.random.choice(len(X_test_real), eval_size, replace=False)]
    
    latent_samples = make_latent_samples(eval_size, sample_size)
    X_eval_fake = generator.predict_on_batch(latent_samples)

    d_loss  = discriminator.test_on_batch(X_eval_real, y_eval_real)
    d_loss += discriminator.test_on_batch(X_eval_fake, y_eval_fake)
    g_loss  = gan.test_on_batch(latent_samples, y_eval_real)
    
    losses.append((d_loss, g_loss))
    
    print("Epoch: {:>3}/{} | D Loss: {:>6.4f} | G Loss: {:>6.4f}".format(
        e + 1, epochs, d_loss, g_loss))

# -----------------------------------------------------------
# Plot training losses
# -----------------------------------------------------------
losses = np.array(losses)

plt.figure()
plt.plot(losses.T[0], label='Discriminator')
plt.plot(losses.T[1], label='Generator')
plt.title("Training Losses")
plt.legend()
plt.show()

# -----------------------------------------------------------
# Generate new digit samples
# -----------------------------------------------------------
latent_samples = make_latent_samples(20, sample_size)
generated_digits = generator.predict(latent_samples)

plt.figure(figsize=(10, 8))
for i in range(20):
    img = deprocess(generated_digits[i])
    plt.subplot(4, 5, i + 1)
    plt.imshow(img, cmap='gray')
    plt.xticks([])
    plt.yticks([])
plt.tight_layout()
plt.show()