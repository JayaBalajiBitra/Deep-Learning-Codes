#OR GATE Hard coded

import numpy as np

x = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,1,1,1])

weights = np.array([1,1])
bias = -0.5

def step(z):
    return 1 if z >= 0 else 0

def predict(x):
    linear = np.dot(x, weights) + bias
    return step(linear)

print("\n=== OR Gate Perceptron (Hardcoded) ===")
print("Weights:", weights)
print("Bias:", bias)

print("\nInput | Linear Sum | Output | Actual")
print("------------------------------------")

for i in range(len(x)):
    linear = np.dot(x[i], weights) + bias
    output = predict(x[i])
    print(f"{x[i]} -> {linear:.2f} -> {output} | {y[i]}")