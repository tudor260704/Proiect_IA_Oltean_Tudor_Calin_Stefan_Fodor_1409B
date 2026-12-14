import numpy as np
from evol import EvolParams, evolutionary_algorithm, init_pop
from iris_data import pregateste_date_iris
from svm import verifica_constrangeri


def test_initializare_si_evolutie():
    X, _, y, _ = pregateste_date_iris()
    params = EvolParams(21, 0.9, 0.02, 20)
    pop = init_pop(params, y, 1, np.random.default_rng(42))
    assert all(verifica_constrangeri(c.values, y, 1) for c in pop)
    assert not np.allclose(pop[0].values, 0.01)
    solutie, h = evolutionary_algorithm(X, y, 1, params, verbose=False)
    _, repetat = evolutionary_algorithm(X, y, 1, params, verbose=False)
    np.testing.assert_array_equal(h, repetat)
    assert len(h) == 21 and np.all(np.diff(h) <= 0)
    assert verifica_constrangeri(solutie.values, y, 1)


def test_reparare_ordonata():
    from svm import repara_alfa
    a = np.array([0.8, 0.1, 0.2, 0.85])
    y = np.array([1, 1, 1, -1])
    rezultat = repara_alfa(a, y, 1, rng=np.random.default_rng(42))
    np.testing.assert_allclose(rezultat, [0.8, 0, 0.05, 0.85])
    np.testing.assert_array_equal(a, [0.8, 0.1, 0.2, 0.85])
    assert verifica_constrangeri(rezultat, y, 1)


def test_reparare_ambele_clase():
    from svm import repara_alfa
    rng = np.random.default_rng(10)
    for n in (10, 25, 80):
        for C in (0.25, 1, 5):
            for _ in range(10):
                a = rng.uniform(-C, 2*C, n)
                y = rng.choice([-1, 1], n)
                rezultat = repara_alfa(a, y, C, rng)
                assert verifica_constrangeri(rezultat, y, C)


def test_ordine_si_elitism():
    X, _, y, _ = pregateste_date_iris()
    params = EvolParams(20, 0.9, 0.02, 25, d=0.25)
    a, h = evolutionary_algorithm(X, y, 1, params, verbose=False)
    _, h2 = evolutionary_algorithm(X, y, 1, params, verbose=False)
    assert verifica_constrangeri(a.values, y, 1)
    assert h[-1] < h[0] and np.all(np.diff(h) <= 0)
    np.testing.assert_array_equal(h, h2)


def test_coeficient_comun():
    from evol import Chromosome, crossover_arithmetic
    p = Chromosome(np.array([0.1, 0.4, 0.8]))
    q = Chromosome(np.array([0.6, 0.9, 0.3]))
    rng = np.random.default_rng(42)
    for d in (0.0, 0.25):
        for _ in range(100):
            u, v = crossover_arithmetic(p, q, 1, rng, d)
            a = (u.values - q.values) / (p.values - q.values)
            np.testing.assert_allclose(a, a[0])
            assert -d <= a[0] <= 1 + d
            np.testing.assert_allclose(u.values + v.values, p.values + q.values)


def test_fara_incrucisare():
    from evol import Chromosome, crossover_arithmetic
    p = Chromosome(np.array([0.2, 0.4]))
    q = Chromosome(np.array([0.6, 0.8]))
    u, v = crossover_arithmetic(p, q, 0, np.random.default_rng(1))
    np.testing.assert_array_equal(u.values, p.values)
    np.testing.assert_array_equal(v.values, q.values)
    assert not np.shares_memory(u.values, p.values)
    assert not np.shares_memory(v.values, q.values)


def test_optim_cunoscut():
    from evol import fitness, precompute_R
    X = np.array([[-1., 0.], [1., 0.]])
    y = np.array([-1, 1])
    R = precompute_R(X, y)
    assert np.isclose(fitness(np.array([0.5, 0.5]), R), -0.5)
