from dataclasses import dataclass

import numpy as np

from svm import repara_alfa


@dataclass
class EvolParams:
    no_chrom: int
    crossover_prob: float
    mutation_prob: float
    no_generations: int
    sigma: float = 0.2
    d: float = 0.25


@dataclass
class Chromosome:
    values: np.ndarray
    fitness: float = float("inf")


def generate_individual(l, C, rng):
    return rng.uniform(0, C, l)


def precompute_R(X, y):
    K = X @ X.T
    Y = np.outer(y, y)

    return K * Y


def fitness(a, R):
    # opusul dualei
    return float(-np.sum(a) + 0.5 * (a @ R @ a))


def init_pop(params, y, C, rng):
    pop = []

    for _ in range(params.no_chrom):
        valori = generate_individual(len(y), C, rng)
        valori = repara_alfa(valori, y, C, rng=rng)
        pop.append(Chromosome(valori))

    return pop


def calculate_pop_fitness(pop, R):
    for cromozom in pop:
        cromozom.fitness = fitness(cromozom.values, R)

    return pop


def most_adapted_individual(pop):
    return min(pop, key=lambda c: c.fitness)


def selection_competition(pop, rng, k=2):
    k = min(k, len(pop))
    indici = rng.choice(len(pop), size=k, replace=False)

    return min((pop[i] for i in indici), key=lambda c: c.fitness)


def crossover_arithmetic(p1, p2, crossover_prob, rng, d=0.25):
    if rng.random() >= crossover_prob:
        return Chromosome(p1.values.copy()), Chromosome(p2.values.copy())

    a = rng.uniform(-d, 1 + d)

    c1 = a * p1.values + (1 - a) * p2.values
    c2 = (1 - a) * p1.values + a * p2.values

    return Chromosome(c1), Chromosome(c2)


def mutation_gaussian(c, prob, C, sigma, rng):
    masca = rng.random(c.values.shape) < prob
    if np.any(masca):
        c.values[masca] += rng.normal(0, sigma * C, size=int(masca.sum()))
    return c


def evolutionary_algorithm(X, y, C, params, seed=42, verbose=True, etape=None):
    if params.no_chrom < 2 or params.no_generations < 1:
        raise ValueError("Populatia trebuie sa aiba minim 2 indivizi si minim 1 generatie")

    if not (0 <= params.crossover_prob <= 1 and 0 <= params.mutation_prob <= 1):
        raise ValueError("Probabilitatile trebuie sa fie in [0, 1]")
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C trebuie sa fie pozitiv si finit")

    if not np.isfinite(params.d) or params.d < 0 or not np.isfinite(params.sigma) or params.sigma < 0:
        raise ValueError("d si sigma trebuie sa fie finite si nenegative")

    rng = np.random.default_rng(seed)

    R = precompute_R(X, y)

    # populatia initiala
    pop = init_pop(params, y, C, rng)
    pop = calculate_pop_fitness(pop, R)
    cel_mai_bun = most_adapted_individual(pop)
    istoric = [cel_mai_bun.fitness]
    if etape is not None and 0 in etape:
        etape[0] = cel_mai_bun.values.copy()

    for generatie in range(1, params.no_generations + 1):
        # elitism
        pop_new = [Chromosome(cel_mai_bun.values.copy(), cel_mai_bun.fitness)]

        while len(pop_new) < params.no_chrom:
            # selectia
            p1 = selection_competition(pop, rng)
            p2 = selection_competition(pop, rng)

            # incrucisarea
            c1, c2 = crossover_arithmetic(p1, p2, params.crossover_prob, rng, params.d)

            for copil in (c1, c2):
                if len(pop_new) >= params.no_chrom:
                    break

                # mutatia
                mutation_gaussian(copil, params.mutation_prob, C, params.sigma, rng)
                # repararea
                copil.values = repara_alfa(copil.values, y, C, rng=rng)
                pop_new.append(copil)

        pop = calculate_pop_fitness(pop_new, R)
        cel_mai_bun = most_adapted_individual(pop)
        istoric.append(cel_mai_bun.fitness)
        if etape is not None and generatie in etape:
            etape[generatie] = cel_mai_bun.values.copy()

        if verbose and (generatie == 1 or generatie % 20 == 0 or generatie == params.no_generations):
            print(f"Generatia {generatie}: fitness minim = {cel_mai_bun.fitness:.6f}")

    return cel_mai_bun, np.array(istoric)
