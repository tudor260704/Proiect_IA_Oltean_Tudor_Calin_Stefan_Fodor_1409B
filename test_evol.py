import numpy as np
import pytest
import evol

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
from svm import svm_cu_dual_fitness


# Date comune pentru testele de integrare.
@pytest.fixture
def date_simple():
    X = np.array([[1.0, 0.0], [-1.0, 0.0]])
    y = np.array([1, -1])
    return X, y


def verifica_fezabilitate(a, y, C):
    assert a.shape == y.shape
    assert np.all(np.isfinite(a))
    assert np.all(a >= -1e-8)
    assert np.all(a <= C + 1e-8)
    assert abs(np.dot(a, y)) < 1e-8


# 1. Teste pentru calculele matematice.
def test_precompute_R():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([1, -1])
    expected = np.array([[5.0, -11.0], [-11.0, 25.0]])
    np.testing.assert_allclose(precompute_R(X, y), expected)


def test_fitness_calculation():
    a = np.array([0.5, 0.5])
    R = np.array([[2.0, -1.0], [-1.0, 2.0]])
    assert fitness(a, R) == pytest.approx(-0.75)


def test_fitness_equivalence_svm(date_simple):
    X, y = date_simple
    a = np.array([0.3, 0.3])
    # evol minimizeaza; svm maximizeaza aceeasi functie cu semn opus.
    assert fitness(a, precompute_R(X, y)) == pytest.approx(
        -svm_cu_dual_fitness(a, X, y)
    )


def test_calculate_pop_fitness():
    R = np.array([[2.0, -1.0], [-1.0, 2.0]])
    pop = [Chromosome(np.array([a, a])) for a in (0.0, 0.5, 1.0)]
    result = calculate_pop_fitness(pop, R)
    np.testing.assert_allclose([c.fitness for c in result], [0.0, -0.75, -1.0])


# 2. Generare, initializare si selectie.
@pytest.mark.parametrize("C", [0.005, 1.0, 2.5])
def test_generate_individual_bounds(C):
    ind = generate_individual(l=50, C=C, rng=np.random.default_rng(123))
    assert ind.shape == (50,)
    assert np.all(np.isfinite(ind))
    assert np.all((ind >= 0.0) & (ind <= C))


@pytest.mark.parametrize("C", [0.005, 1.5])
@pytest.mark.parametrize("y", [np.array([1, 1, -1, -1]), np.array([1, 1, 1, -1])])
def test_init_pop_feasibility(C, y):
    params = EvolParams(10, 0.8, 0.1, 5)
    pop = init_pop(params, y, C, np.random.default_rng(42))
    assert len(pop) == params.no_chrom
    for chrom in pop:
        verifica_fezabilitate(chrom.values, y, C)
    assert not np.shares_memory(pop[0].values, pop[1].values)


def test_most_adapted_individual():
    pop = [Chromosome(np.array([float(i)]), f) for i, f in enumerate([5.0, -12.3, 0.1])]
    assert most_adapted_individual(pop) is pop[1]


@pytest.mark.parametrize("k", [1, 3, 5, 10])
def test_selection_competition(k):
    pop = [Chromosome(np.array([float(i)]), float(i)) for i in range(5)]
    rng = np.random.default_rng(10)
    rng_test = np.random.default_rng(10)
    indices = rng_test.choice(len(pop), size=min(k, len(pop)), replace=False)
    expected = min((pop[i] for i in indices), key=lambda c: c.fitness)
    assert selection_competition(pop, rng, k=k) is expected


# 3. Operatori genetici.
def test_crossover_arithmetic_preserves_convex_combination():
    p1 = Chromosome(np.array([0.0, 2.0, 4.0]))
    p2 = Chromosome(np.array([2.0, 4.0, 6.0]))
    v1, v2 = p1.values.copy(), p2.values.copy()
    rng_test = np.random.default_rng(7)
    rng_test.random()  # Decizia de incrucisare.
    a = rng_test.random()
    c1, c2 = crossover_arithmetic(p1, p2, 1.0, np.random.default_rng(7))
    np.testing.assert_allclose(c1.values, a * v1 + (1 - a) * v2)
    np.testing.assert_allclose(c2.values, (1 - a) * v1 + a * v2)
    np.testing.assert_allclose(c1.values + c2.values, v1 + v2)
    for c in (c1, c2):
        assert np.all(c.values >= np.minimum(v1, v2) - 1e-12)
        assert np.all(c.values <= np.maximum(v1, v2) + 1e-12)
    np.testing.assert_array_equal(p1.values, v1)
    np.testing.assert_array_equal(p2.values, v2)


def test_crossover_preserves_feasibility():
    y = np.array([1, 1, -1, -1])
    p1 = Chromosome(np.array([0.1, 0.4, 0.2, 0.3]))
    p2 = Chromosome(np.array([0.9, 0.1, 0.6, 0.4]))
    c1, c2 = crossover_arithmetic(p1, p2, 1.0, np.random.default_rng(7))
    verifica_fezabilitate(c1.values, y, 1.0)
    verifica_fezabilitate(c2.values, y, 1.0)


def test_crossover_no_op_returns_copies():
    p1 = Chromosome(np.array([1.0, 2.0]))
    p2 = Chromosome(np.array([3.0, 4.0]))
    c1, c2 = crossover_arithmetic(p1, p2, 0.0, np.random.default_rng(7))
    np.testing.assert_array_equal(c1.values, p1.values)
    np.testing.assert_array_equal(c2.values, p2.values)
    c1.values[0] = 999.0
    c2.values[0] = 888.0
    np.testing.assert_array_equal(p1.values, [1.0, 2.0])
    np.testing.assert_array_equal(p2.values, [3.0, 4.0])


@pytest.mark.parametrize("prob", [0.0, 0.4, 1.0])
def test_mutation_reset(prob):
    C = 3.0
    original = np.full(20, 1.5)
    expected = original.copy()
    rng_test = np.random.default_rng(99)
    for i in range(len(expected)):
        if rng_test.random() < prob:
            expected[i] = rng_test.uniform(0, C)
    c = Chromosome(original.copy())
    mutated = mutation_reset(c, prob, C, np.random.default_rng(99))
    np.testing.assert_array_equal(mutated.values, expected)
    assert np.all((mutated.values >= 0) & (mutated.values <= C))
    if prob == 0:
        np.testing.assert_array_equal(mutated.values, original)
    elif prob == 1:
        assert np.all(mutated.values != original)


# 4. Validarea parametrilor.
@pytest.mark.parametrize("params", [
    EvolParams(0, 0.8, 0.1, 10),
    EvolParams(1, 0.8, 0.1, 10),
    EvolParams(10, -0.1, 0.1, 10),
    EvolParams(10, 1.5, 0.1, 10),
    EvolParams(10, 0.8, -0.1, 10),
    EvolParams(10, 0.8, 1.1, 10),
    EvolParams(10, 0.8, 0.1, 0),
    EvolParams(10, 0.8, 0.1, -5),
])
def test_evolutionary_algorithm_invalid_params(date_simple, params):
    X, y = date_simple
    with pytest.raises(ValueError):
        evolutionary_algorithm(X, y, 1.0, params, verbose=False)


@pytest.mark.parametrize("C", [0.0, -1.0, np.inf, np.nan])
def test_evolutionary_algorithm_invalid_C(date_simple, C):
    X, y = date_simple
    with pytest.raises(ValueError):
        evolutionary_algorithm(X, y, C, EvolParams(10, 0.8, 0.1, 5), verbose=False)


# 5. Integrare, elitism si convergenta.
def test_evolutionary_algorithm_elitism_and_convergence(date_simple):
    X, y = date_simple
    params = EvolParams(30, 0.8, 0.2, 80)
    solutie, istoric = evolutionary_algorithm(X, y, 1.0, params, seed=42, verbose=False)
    assert len(istoric) == params.no_generations + 1
    assert np.all(np.isfinite(istoric))
    assert np.all(np.diff(istoric) <= 1e-12)
    verifica_fezabilitate(solutie.values, y, 1.0)
    assert solutie.fitness == pytest.approx(istoric[-1])
    assert solutie.fitness == pytest.approx(fitness(solutie.values, precompute_R(X, y)))
    # Pentru a1 = a2 = a: F(a) = 2*a**2 - 2*a, optim la a = 0.5.
    assert solutie.fitness == pytest.approx(-0.5, abs=1e-2)
    np.testing.assert_allclose(solutie.values, [0.5, 0.5], atol=0.1, rtol=0)


def test_evolutionary_algorithm_reproducibility(date_simple):
    X, y = date_simple
    params = EvolParams(20, 0.9, 0.1, 20)
    s1, h1 = evolutionary_algorithm(X, y, 1.0, params, seed=42, verbose=False)
    s2, h2 = evolutionary_algorithm(X, y, 1.0, params, seed=42, verbose=False)
    np.testing.assert_array_equal(s1.values, s2.values)
    np.testing.assert_array_equal(h1, h2)
    assert s1.fitness == s2.fitness


@pytest.mark.parametrize("P", [2, 10, 11])
def test_population_size_every_generation(date_simple, monkeypatch, P):
    X, y = date_simple
    params = EvolParams(P, 0.9, 0.1, 10)
    dimensiuni = []
    original = evol.calculate_pop_fitness

    def verifica_populatia(pop, R):
        dimensiuni.append(len(pop))
        for c in pop:
            verifica_fezabilitate(c.values, y, 1.0)
        return original(pop, R)

    monkeypatch.setattr(evol, "calculate_pop_fitness", verifica_populatia)
    solutie, istoric = evolutionary_algorithm(X, y, 1.0, params, seed=42, verbose=False)
    assert dimensiuni == [P] * (params.no_generations + 1)
    assert len(istoric) == params.no_generations + 1
    verifica_fezabilitate(solutie.values, y, 1.0)


def test_evolutionary_algorithm_minimal_configuration(date_simple):
    X, y = date_simple
    params = EvolParams(2, 0.0, 0.0, 1)
    solutie, istoric = evolutionary_algorithm(X, y, 1.0, params, seed=42, verbose=False)
    assert len(istoric) == 2
    assert istoric[1] <= istoric[0] + 1e-12
    verifica_fezabilitate(solutie.values, y, 1.0)


def test_afisare_progres(date_simple, capsys):
    X, y = date_simple
    params = EvolParams(4, 0.9, 0.01, 21)
    _, istoric = evolutionary_algorithm(X, y, 1, params, seed=42, verbose=True)
    linii = capsys.readouterr().out.splitlines()
    assert linii == [f"Generatia {g}: fitness minim = {istoric[g]:.6f}" for g in (1, 20, 21)]
