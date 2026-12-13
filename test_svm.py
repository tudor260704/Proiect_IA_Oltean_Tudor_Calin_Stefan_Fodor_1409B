import numpy as np
import pytest

from iris_data import pregateste_date_iris
from evol import EvolParams, evolutionary_algorithm, fitness, precompute_R
from svm import calculeaza_w, calculeaza_b, prezice_svm, repara_alfa, verifica_constrangeri
from svm import verifica_kkt, svm_cu_dual_fitness


@pytest.fixture
def exemplu():
    X = np.array([[-1., 0.], [1., 0.]])
    y = np.array([-1, 1])
    alfa = np.array([0.5, 0.5])
    return X, y, alfa


def test_calcul_w(exemplu):
    X, y, alfa = exemplu
    assert np.allclose(calculeaza_w(alfa, X, y), [1, 0])


def test_calcul_b(exemplu):
    X, y, alfa = exemplu
    X[:, 0] += 2
    w = calculeaza_w(alfa, X, y)
    assert calculeaza_b(alfa, X, y, w, 1) == pytest.approx(-2)


def test_b_fara_multiplicatori_liberi(exemplu):
    X, y, alfa = exemplu
    X[:, 0] += 2
    alfa[:] = 0.25
    w = calculeaza_w(alfa, X, y)
    b = calculeaza_b(alfa, X, y, w, 0.25)
    assert b == pytest.approx(-1)
    assert verifica_kkt(alfa, X, y, w, b, 0.25)["nr_incalcari"] == 0


def test_predictii(exemplu):
    X, y, _ = exemplu
    assert np.array_equal(prezice_svm(X, np.array([1., 0.]), 0), y)


def test_scor_zero():
    assert prezice_svm(np.array([[0., 0.]]), np.array([1., 0.]), 0)[0] == 1


@pytest.mark.parametrize("b, incalcari", [(0, 0), (0.2, 2)])
def test_kkt(exemplu, b, incalcari):
    X, y, alfa = exemplu
    erori = verifica_kkt(alfa, X, y, np.array([1., 0.]), b, 1)
    assert erori["nr_incalcari"] == incalcari
    assert erori["eroare_medie"] == pytest.approx(abs(b))


@pytest.mark.parametrize("valori", [[0.2, 0.5, 0.3, 0.8], [0.2, 0.8, 0.3, 0.3]])
def test_reparare(valori):
    alfa = np.array(valori)
    y = np.array([-1, -1, 1, 1])
    reparat = repara_alfa(alfa, y, 1, rng=np.random.default_rng(42))
    assert verifica_constrangeri(reparat, y, 1)
    assert np.array_equal(alfa, valori)


@pytest.mark.parametrize("valori", [[0.1, 0.8], [-1, -1], [2, 2], [np.nan, 0], [1]])
def test_constrangeri_invalide(valori):
    assert not verifica_constrangeri(valori, [-1, 1], 1)


def test_fitness_iris():
    X, _, y, _ = pregateste_date_iris()
    rng = np.random.default_rng(5)
    alfa = repara_alfa(rng.random(len(y)), y, 1, rng)
    assert verifica_constrangeri(alfa, y, 1)
    assert np.isclose(fitness(alfa, precompute_R(X, y)), -svm_cu_dual_fitness(alfa, X, y))


@pytest.mark.parametrize("C", [0, -1, np.inf, np.nan])
def test_C_invalid(exemplu, C):
    X, y, _ = exemplu
    with pytest.raises(ValueError, match="pozitiv si finit"):
        evolutionary_algorithm(X, y, C, EvolParams(10, 0.9, 0.01, 5))


def test_elitism_si_reproductibilitate():
    X, _, y, _ = pregateste_date_iris()
    params = EvolParams(20, 0.9, 0.01, 10)
    solutie, istoric = evolutionary_algorithm(X, y, 1, params, seed=42, verbose=False)
    _, repetare = evolutionary_algorithm(X, y, 1, params, seed=42, verbose=False)
    assert len(istoric) == 11
    assert np.all(np.diff(istoric) <= 1e-9)
    assert np.isclose(solutie.fitness, istoric[-1])
    assert np.allclose(istoric, repetare)
    assert verifica_constrangeri(solutie.values, y, 1)


def test_b_cu_o_singura_clasa():
    X = np.array([[1., 0.], [2., 0.]])
    y = np.array([1, 1])
    alfa = np.zeros(2)
    w = calculeaza_w(alfa, X, y)
    with pytest.raises(ValueError, match="ambele limite"):
        calculeaza_b(alfa, X, y, w, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
