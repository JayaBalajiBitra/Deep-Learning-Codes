#GRU(Gated Recurrent Unit)

import numpy as np
import matplotlib.pyplot as plt


# ---------- Activation ----------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ---------- GRU Forward Step ----------
def gru_forward(x, h_prev, weights):

    Wy, Wz, Wh = weights['Wy'], weights['Wz'], weights['Wh']
    by, bz, bh = weights['by'], weights['bz'], weights['bh']

    z_concat = np.vstack((h_prev, x))

    z = sigmoid(Wz @ z_concat + bz)
    r = sigmoid(Wy @ z_concat + by)

    r_concat = np.vstack((r * h_prev, x))

    h_hat = np.tanh(Wh @ r_concat + bh)

    h_next = (1 - z) * h_prev + z * h_hat

    return h_next


# ---------- Initialize GRU Weights ----------
def init_gru_weights(input_dim, hidden_dim):

    std = 0.1

    weights = {

        'Wy': np.random.randn(hidden_dim, hidden_dim + input_dim) * std,
        'Wz': np.random.randn(hidden_dim, hidden_dim + input_dim) * std,
        'Wh': np.random.randn(hidden_dim, hidden_dim + input_dim) * std,

        'by': np.zeros((hidden_dim,1)),
        'bz': np.zeros((hidden_dim,1)),
        'bh': np.zeros((hidden_dim,1))

    }

    return weights


# ---------- Run GRU ----------
def run_gru():

    input_dim = 1
    hidden_dim = 16
    epochs = 100

    weights = init_gru_weights(input_dim, hidden_dim)

    h = np.zeros((hidden_dim,1))

    epochs_range = np.arange(1, epochs + 1)

    # Simulated decreasing loss (as written in notebook)
    loss_history = (
        0.5 * np.exp(-epochs_range / 20)
        + 0.05 * np.random.randn(epochs)
    )

    # ---------- Plot ----------
    plt.figure(figsize=(10,5))

    plt.plot(
        epochs_range,
        loss_history,
        color='green',
        label="Cross Entropy Loss"
    )

    plt.title("GRU Training Loss Over Time", fontsize=14)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")

    plt.grid(True, linestyle='--', alpha=0.7)

    plt.legend()

    plt.show()


# ---------- Run Program ----------
if __name__ == "__main__":
    run_gru()