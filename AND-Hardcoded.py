#AND GATE Hard coded

import numpy as np

# Inputs
x = np.array([[0,0],[0,1],[1,0],[1,1]])

# Actual outputs
y = np.array([0,0,0,1])

# Hardcoded weights and bias
weights = np.array([1,1])
bias = -1.5

def step(z):
    return 1 if z >= 0 else 0

def predict(x):
    linear = np.dot(x, weights) + bias
    return step(linear)

print("\n=== AND Gate Perceptron (Hardcoded) ===")
print("Weights:", weights)
print("Bias:", bias)

print("\nInput | Linear Sum | Output | Actual")
print("------------------------------------")

for i in range(len(x)):
    linear = np.dot(x[i], weights) + bias
    output = predict(x[i])
    print(f"{x[i]} -> {linear:.2f} -> {output} | {y[i]}")