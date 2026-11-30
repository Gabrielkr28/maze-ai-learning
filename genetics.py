"""Genetic algorithm: select the best, cross them over and mutate to build the next generation."""
import numpy as np

import config as C


def _tournament(genomes, fitness, rng):
    idx = rng.choice(len(genomes), C.TOURNAMENT, replace=False)
    return genomes[idx[np.argmax(fitness[idx])]]


def next_generation(genomes, fitness, rng):
    fitness = np.asarray(fitness)
    order = np.argsort(-fitness)
    new = [genomes[i].copy() for i in order[:C.ELITE]]  # elite passes unchanged
    n = len(genomes[0])
    while len(new) < C.POPULATION:
        p1 = _tournament(genomes, fitness, rng)
        if rng.random() < C.CROSSOVER_RATE:
            p2 = _tournament(genomes, fitness, rng)
            child = np.where(rng.random(n) < 0.5, p1, p2)
        else:
            child = p1.copy()
        mut = rng.random(n) < C.MUTATION_RATE
        child[mut] += rng.normal(0, C.MUTATION_STRENGTH, mut.sum())
        new.append(child)
    return new
