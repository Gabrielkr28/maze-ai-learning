"""Simple neural network (multilayer perceptron). Its weights are the car's 'DNA' (genome)."""
import numpy as np


def genome_size(layers):
    return sum(layers[i] * layers[i + 1] + layers[i + 1] for i in range(len(layers) - 1))


def random_genome(layers, rng):
    parts = []
    for i in range(len(layers) - 1):
        n_in, n_out = layers[i], layers[i + 1]
        parts.append(rng.normal(0, 1 / np.sqrt(n_in), n_in * n_out))  # weights
        parts.append(np.zeros(n_out))                                 # biases
    return np.concatenate(parts)


class NeuralNetwork:
    def __init__(self, layers, genome):
        self.layers = layers
        self.genome = genome
        self.weights = []
        i = 0
        for a, b in zip(layers[:-1], layers[1:]):
            W = genome[i:i + a * b].reshape(a, b)
            i += a * b
            bias = genome[i:i + b]
            i += b
            self.weights.append((W, bias))

    def forward(self, x):
        for W, b in self.weights[:-1]:
            x = np.tanh(x @ W + b)
        W, b = self.weights[-1]
        return x @ W + b
