#AND GATE Trained Weights

import numpy as np

# Dataset
x = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[0],[0],[1]])

lr = 0.1
epochs = 3000

np.random.seed(42)

weights = np.random.rand(2,1)
bias = np.random.rand(1)

def sigmoid(z):
    return 1/(1+np.exp(-z))

def sigmoid_derivative(z):
    return z*(1-z)

def predict(x):
    return sigmoid(np.dot(x, weights) + bias)

print("\nTraining AND Perceptron...\n")

for i in range(epochs):
    output = predict(x)

    error = y - output
    d_output = error * sigmoid_derivative(output)

    weights += lr * np.dot(x.T, d_output)
    bias += lr * np.sum(d_output)

print("Training complete\n")

print("Final Weights:", weights.flatten())
print("Final Bias:", bias)

print("\nPredictions:")

for i in range(len(x)):
    out = predict(x[i])[0]
    print(f"Input {x[i]} -> {out:.3f} -> Class {1 if out>0.5 else 0}")