
from dataclasses import dataclass

import numpy as np

from svm import repara_alfa


@dataclass
class EvolParams:
    no_chrom: int
    crossover_prob: float
    mutation_prob: float
    no_generations: int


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
    # Functie de MINIMIZARE
    return float(
        -np.sum(a) + 0.5 * (a @ R @ a)
    )


def init_pop(params, y, C, rng):
    l = len(y)
    pop = []

    for _ in range(params.no_chrom):
        valori = generate_individual(l, C, rng)

        valori = repara_alfa(
            valori, y, C, rng=rng
        )

        pop.append(Chromosome(valori))

    # Adaugam un cromozom fezabil cu valori mici
    start = np.full(l, min(0.01, C))

    pop[0] = Chromosome(
        repara_alfa(start, y, C, rng=rng)
    )

    return pop


def calculate_pop_fitness(pop, R):
    for cromozom in pop:
        cromozom.fitness = fitness(
            cromozom.values, R
        )

    return pop


def most_adapted_individual(pop):
    return min(
        pop,
        key=lambda c: c.fitness
    )


def selection_competition(pop, rng, k=2):
    # Alegem k participanti diferiti
    k = min(k, len(pop))

    indici = rng.choice(
        len(pop),
        size=k,
        replace=False
    )

    return min(
        (pop[i] for i in indici),
        key=lambda c: c.fitness
    )


def crossover_arithmetic(
    p1, p2, crossover_prob, rng
):
    if rng.random() > crossover_prob:
        # Copii independente de parinti
        return (
            Chromosome(p1.values.copy()),
            Chromosome(p2.values.copy())
        )

    a = rng.random()

    c1 = (
        a * p1.values +
        (1 - a) * p2.values
    )

    c2 = (
        (1 - a) * p1.values +
        a * p2.values
    )

    return Chromosome(c1), Chromosome(c2)


def mutation_reset(c, mutation_prob, C, rng):
    for i in range(len(c.values)):
        if rng.random() < mutation_prob:
            c.values[i] = rng.uniform(0, C)

    return c


def evolutionary_algorithm(
    X, y, C, params, seed=42, verbose=True
):
    if params.no_chrom < 2 or params.no_generations < 1:
        raise ValueError(
            "Populatia trebuie sa aiba minim 2 indivizi "
            "si minim 1 generatie"
        )

    if not (
        0 <= params.crossover_prob <= 1
        and 0 <= params.mutation_prob <= 1
    ):
        raise ValueError(
            "Probabilitatile trebuie sa fie in [0, 1]"
        )
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C trebuie sa fie pozitiv si finit")
    rng = np.random.default_rng(seed)

    R = precompute_R(X, y)

    pop = init_pop(params, y, C, rng)
    pop = calculate_pop_fitness(pop, R)

    # Fitness-ul populatiei initiale
    istoric = [
        most_adapted_individual(pop).fitness
    ]

    for generatie in range(
        1, params.no_generations + 1
    ):
        elite = most_adapted_individual(pop)

        # Pastram o copie a celui mai bun individ
        pop_new = [
            Chromosome(
                elite.values.copy(),
                elite.fitness
            )
        ]

        # Generam copii pana completam populatia
        while len(pop_new) < params.no_chrom:

            p1 = selection_competition(pop, rng)
            p2 = selection_competition(pop, rng)

            c1, c2 = crossover_arithmetic(
                p1,
                p2,
                params.crossover_prob,
                rng
            )

            for copil in (c1, c2):
                if len(pop_new) >= params.no_chrom:
                    break

                copil = mutation_reset(
                    copil,
                    params.mutation_prob,
                    C,
                    rng
                )

                # Repararea multiplicatorilor
                copil.values = repara_alfa(
                    copil.values,
                    y,
                    C,
                    rng=rng
                )

                pop_new.append(copil)

        # Evaluam noua generatie
        pop = calculate_pop_fitness(pop_new, R)

        cel_mai_bun = most_adapted_individual(pop)

        istoric.append(cel_mai_bun.fitness)

        if verbose and (
            generatie == 1
            or generatie % 20 == 0
            or generatie == params.no_generations
        ):
            print(
                f"Generatia {generatie}: "
                f"fitness minim = {cel_mai_bun.fitness:.6f}"
            )

    solutie = most_adapted_individual(pop)

    return solutie, np.array(istoric)
