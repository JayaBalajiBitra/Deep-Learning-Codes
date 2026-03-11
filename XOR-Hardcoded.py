#XOR GATE Hard coded

import numpy as np

def step(x):
    return 1 if x >= 0 else 0

def XOR(x1, x2):

    # Hidden layer
    h1 = step(1*x1 + 1*x2 - 1.5)   # AND neuron
    h2 = step(1*x1 + 1*x2 - 0.5)   # OR neuron

    # Output layer
    output = step(1*h2 + (-1)*h1 - 0.5)

    return output


print("XOR Gate using Hardcoded Weights")

inputs = [(0,0),(0,1),(1,0),(1,1)]

for i in inputs:
    print(f"Input {i} -> Output = {XOR(i[0],i[1])}")