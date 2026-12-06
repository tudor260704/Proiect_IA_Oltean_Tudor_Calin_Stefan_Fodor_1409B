import numpy as np
import pytest

from evol import (
    Chromosome,
    EvolParams,
    calculate_pop_fitness,
    crossover_arithmetic,
    evolutionary_algorithm,
    fitness,
    generate_individual,
    init_pop,
    most_adapted_individual,
    mutation_reset,
    precompute_R,
    selection_competition,
)


# teste pentru calculul matematic
def test_precompute_R():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([1.0, -1.0])

    # K = [[5, 11], [11, 25]], Y = [[1, -1], [-1, 1]]
    expected_R = np.array([[5.0, -11.0], [-11.0, 25.0]])
    R = precompute_R(X, y)

    np.testing.assert_allclose(R, expected_R, rtol=1e-7)


def test_fitness_calculation():
    a = np.array([0.5, 0.5])
    R = np.array([[2.0, -1.0], [-1.0, 2.0]])

    # -sum(a) + 0.5 * (a^T * R * a) = -1.0 + 0.5 * (0.5*0.5 + 0.5*0.5) = -1.0 + 0.25 = -0.75
    val = fitness(a, R)
    assert np.isclose(val, -0.75)


#Teste pentru generare, initializare si selectie
def test_generate_individual_bounds():
    rng = np.random.default_rng(123)
    C = 2.5
    ind = generate_individual(l=50, C=C, rng=rng)

    assert len(ind) == 50
    assert np.all(ind >= 0.0) and np.all(ind <= C)


def test_init_pop_feasibility():
    rng = np.random.default_rng(42)
    params = EvolParams(no_chrom=10, crossover_prob=0.8, mutation_prob=0.1, no_generations=5)
    y = np.array([1, 1, -1, -1])
    C = 1.5

    pop = init_pop(params, y, C, rng)

    assert len(pop) == 10
    for chrom in pop:
        assert len(chrom.values) == len(y)
        #verificare constrangere svm 0 <= alpha_i <= C si sum(alpha_i * y_i) == 0
        assert np.all(chrom.values >= -1e-7) and np.all(chrom.values <= C + 1e-7)
        assert np.isclose(np.dot(chrom.values, y), 0.0, atol=1e-6)


def test_most_adapted_individual():
    pop = [
        Chromosome(np.array([1.0]), fitness=5.0),
        Chromosome(np.array([2.0]), fitness=-12.3),
        Chromosome(np.array([3.0]), fitness=0.1),
    ]
    best = most_adapted_individual(pop)
    assert best.fitness == -12.3
    np.testing.assert_array_equal(best.values, np.array([2.0]))


def test_selection_competition_returns_valid_member():
    rng = np.random.default_rng(10)
    pop = [Chromosome(np.array([float(i)]), fitness=float(i)) for i in range(5)]
    selected = selection_competition(pop, rng, k=3)
    assert selected in pop


# teste pentru operatorii genetici (Crossover si Mutatie)
def test_crossover_arithmetic_preserves_convex_combination():
    rng = np.random.default_rng(7)
    p1 = Chromosome(np.array([0.0, 2.0, 4.0]))
    p2 = Chromosome(np.array([2.0, 4.0, 6.0]))

    # Probabilitate 1.0 -> se face sigur incrucisare
    c1, c2 = crossover_arithmetic(p1, p2, crossover_prob=1.0, rng=rng)

    # Suma copiilor trebuie sa fie egala cu suma parintilor: a*p1 + (1-a)*p2 + (1-a)*p1 + a*p2 = p1 + p2
    np.testing.assert_allclose(c1.values + c2.values, p1.values + p2.values)
    # Valorile trebuie sa fie intre p1 si p2
    assert np.all(c1.values >= p1.values) and np.all(c1.values <= p2.values)


def test_crossover_no_op_returns_copies():
    rng = np.random.default_rng(7)
    p1 = Chromosome(np.array([1.0, 2.0]))
    p2 = Chromosome(np.array([3.0, 4.0]))

    # Probabilitate 0.0 -> nu se face incrucisare, dar trebuie sa returneze copii independente
    c1, c2 = crossover_arithmetic(p1, p2, crossover_prob=0.0, rng=rng)
    c1.values[0] = 999.0

    assert p1.values[0] == 1.0  # Parintele nu a fost modificat


def test_mutation_reset_bounds():
    rng = np.random.default_rng(99)
    C = 3.0
    c = Chromosome(np.zeros(20))

    # Probabilitate 1.0 -> toate genele sufera mutatie
    mutated = mutation_reset(c, mutation_prob=1.0, C=C, rng=rng)

    assert np.all(mutated.values >= 0.0) and np.all(mutated.values <= C)
    assert not np.all(mutated.values == 0.0)


# teste de integrare, validare si convergenta
def test_evolutionary_algorithm_invalid_params():
    X = np.array([[1.0, 1.0], [-1.0, -1.0]])
    y = np.array([1, -1])

    with pytest.raises(ValueError):
        evolutionary_algorithm(X, y, C=1.0, params=EvolParams(1, 0.8, 0.1, 10), verbose=False)

    with pytest.raises(ValueError):
        evolutionary_algorithm(X, y, C=1.0, params=EvolParams(10, 1.5, 0.1, 10), verbose=False)


def test_evolutionary_algorithm_elitism_and_convergence():
    # Set de date simplu, liniar separabil (2 puncte opuse)
    X = np.array([[1.0, 0.0], [-1.0, 0.0]])
    y = np.array([1, -1])
    C = 1.0

    # Pentru X = [[1,0], [-1,0]] si y = [1, -1]:
    # R = [[1, 1], [1, 1]]. Cu a1 = a2 = a, fitness = -2a + 0.5*(4a^2) = 2a^2 - 2a.
    # Minimul teoretic este la a1 = a2 = 0.5, unde fitness = -0.5.
    params = EvolParams(no_chrom=30, crossover_prob=0.8, mutation_prob=0.2, no_generations=80)
    solutie, istoric = evolutionary_algorithm(X, y, C, params, seed=42, verbose=False)

    # 1. Verificam lungimea istoricului (generatia 0 + 80 generatii)
    assert len(istoric) == 81

    # 2. Verificam elitismul: fitness-ul minim nu trebuie sa creasca niciodata
    assert np.all(np.diff(istoric) <= 1e-12)

    # 3. Verificam constrangerile solutiei finale
    assert np.all(solutie.values >= -1e-7) and np.all(solutie.values <= C + 1e-7)
    assert np.isclose(np.dot(solutie.values, y), 0.0, atol=1e-6)

    # 4. Verificam apropierea de optimul teoretic (-0.5)
    assert np.isclose(solutie.fitness, -0.5, atol=1e-2)
    np.testing.assert_allclose(solutie.values, np.array([0.5, 0.5]), atol=1e-1)