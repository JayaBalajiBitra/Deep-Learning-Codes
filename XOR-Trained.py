#XOR GATE Trained Weights

import numpy as np

# Dataset
x = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])

y = np.array([[0],
              [1],
              [1],
              [0]])

lr = 0.1
np.random.seed(1)

# Weights initialization
w1 = np.random.rand(2,2)
w2 = np.random.rand(2,1)

b1 = np.random.rand(2)
b2 = np.random.rand(1)

def sigmoid(z):
    return 1/(1+np.exp(-z))

def sigmoid_derivative(z):
    return z*(1-z)

# Training
for i in range(5000):

    # Forward propagation
    h = sigmoid(np.dot(x,w1)+b1)
    o = sigmoid(np.dot(h,w2)+b2)

    # Error
    error = y - o

    d2 = error * sigmoid_derivative(o)
    d1 = np.dot(d2,w2.T) * sigmoid_derivative(h)

    # Weight updates
    w2 += lr*np.dot(h.T,d2)
    b2 += lr*np.sum(d2,axis=0)

    w1 += lr*np.dot(x.T,d1)
    b1 += lr*np.sum(d1,axis=0)

print("Training Complete\n")

def XOR_predict(a,b):
    h = sigmoid(np.dot([a,b],w1)+b1)
    o = sigmoid(np.dot(h,w2)+b2)
    return 1 if o>0.5 else 0

print("Predictions:")

for i in x:
    print(f"Input {i} -> Output = {XOR_predict(i[0],i[1])}")