#BATCH Gradient Descent

import numpy as np

X = np.array([1,2,3,4])
y = np.array([2,4,6,8])

w = 0.0
lr = 0.01

for _ in range(1000):
    grad = np.mean((w * X - y) * X)
    w = w - lr * grad

pred = w * X

error = np.mean((w * X - y) ** 2)

acc = (1 - error / np.var(y)) * 100

print("Batch GD")
print("Weight:", w)
print("Error:", error)
print("Accuracy:", acc)