"""Rede neural simples (perceptron multicamadas). Os pesos são o 'DNA' (genoma) do carrinho."""
import numpy as np


def tamanho_genoma(camadas):
    return sum(camadas[i] * camadas[i + 1] + camadas[i + 1] for i in range(len(camadas) - 1))


def genoma_aleatorio(camadas, rng):
    partes = []
    for i in range(len(camadas) - 1):
        n_in, n_out = camadas[i], camadas[i + 1]
        partes.append(rng.normal(0, 1 / np.sqrt(n_in), n_in * n_out))  # pesos
        partes.append(np.zeros(n_out))                                  # bias
    return np.concatenate(partes)


class RedeNeural:
    def __init__(self, camadas, genoma):
        self.camadas = camadas
        self.genoma = genoma
        self.pesos = []
        i = 0
        for a, b in zip(camadas[:-1], camadas[1:]):
            W = genoma[i:i + a * b].reshape(a, b)
            i += a * b
            bias = genoma[i:i + b]
            i += b
            self.pesos.append((W, bias))

    def ativar(self, x):
        for W, b in self.pesos[:-1]:
            x = np.tanh(x @ W + b)
        W, b = self.pesos[-1]
        return x @ W + b
