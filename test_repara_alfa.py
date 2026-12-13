"""Teste automate pentru repararea multiplicatorilor SVM (proiect EP)."""

import numpy as np
import pytest

from svm import repara_alfa, verifica_constrangeri

EPS = 1e-8


def verifica_rezultat(reparat, y, C):
    """Verificam independent cele doua postconditii ale algoritmului."""
    assert reparat.shape == np.asarray(y).shape
    assert np.all(np.isfinite(reparat))
    assert np.all(reparat >= 0.0)
    assert np.all(reparat <= C)
    assert abs(float(np.dot(reparat, y))) < EPS
    assert verifica_constrangeri(reparat, y, C, eps=EPS)


# 1. Cazuri deterministe: rezultat cunoscut inainte de rulare.
@pytest.mark.parametrize("alfa,y,C,asteptat", [
    pytest.param([0.8, 0.3], [1, -1], 1.0, [0.3, 0.3], id="exces-pozitiv"),
    pytest.param([0.2, 0.9], [1, -1], 1.0, [0.2, 0.2], id="exces-negativ"),
    pytest.param([-0.5, 0.7], [1, -1], 1.0, [0.0, 0.0], id="sub-zero"),
    pytest.param([2.0, 0.4], [1, -1], 1.0, [0.4, 0.4], id="peste-C"),
    pytest.param([0.3, 0.3], [1, -1], 1.0, [0.3, 0.3], id="deja-fezabil"),
    pytest.param([0.0, 0.0], [1, -1], 1.0, [0.0, 0.0], id="vector-nul"),
    pytest.param([1.0, 1.0], [1, -1], 1.0, [1.0, 1.0], id="limita-C"),
    pytest.param([3.0, 2.0], [1, -1], 2.5, [2.0, 2.0], id="C-diferit-de-1"),
    pytest.param([0.4, 0.6, 0.8], [1, 1, 1], 1.0, [0., 0., 0.], id="doar-clasa-pozitiva"),
    pytest.param([0.4, 0.6, 0.8], [-1, -1, -1], 1.0, [0., 0., 0.], id="doar-clasa-negativa"),
    pytest.param([0.7], [1], 1.0, [0.0], id="o-singura-gena"),
])
def test_repara_alfa_rezultat_cunoscut(alfa, y, C, asteptat):
    reparat = repara_alfa(alfa, y, C, rng=np.random.default_rng(42))
    np.testing.assert_allclose(reparat, asteptat, rtol=0, atol=1e-12)
    verifica_rezultat(reparat, y, C)


# 2. Proprietati care trebuie pastrate indiferent de ordinea repararii.
@pytest.mark.parametrize("alfa,y", [
    ([0.2, 0.5, 0.3, 0.8], [-1, -1, 1, 1]),
    ([0.2, 0.8, 0.3, 0.3], [-1, -1, 1, 1]),
    ([1.0, 1.0, 1.0, 0.1], [1, 1, 1, -1]),
    ([-0.4, 1.7, 0.2, 0.1], [1, 1, -1, -1]),
])
def test_repara_alfa_proprietati(alfa, y):
    alfa = np.array(alfa, dtype=float)
    y = np.array(y)
    original = alfa.copy()
    y_original = y.copy()
    limitat = np.clip(alfa, 0.0, 1.0)
    suma = float(np.dot(limitat, y))

    reparat = repara_alfa(alfa, y, 1.0, rng=np.random.default_rng(42))
    verifica_rezultat(reparat, y, 1.0)
    # Dupa limitare, genele pot doar sa scada.
    assert np.all(reparat <= limitat)
    # Clasa fara exces nu trebuie modificata.
    clasa_exces = 1 if suma > 0 else -1
    np.testing.assert_array_equal(reparat[y != clasa_exces], limitat[y != clasa_exces])
    # Reducerea totala trebuie sa fie egala cu dezechilibrul initial.
    assert np.isclose(np.sum(limitat - reparat), abs(suma), rtol=0, atol=EPS)
    np.testing.assert_array_equal(alfa, original)
    np.testing.assert_array_equal(y, y_original)
    assert not np.shares_memory(reparat, alfa)


def test_repara_alfa_vector_fezabil_independent():
    alfa = np.array([0.5, 0.5])
    reparat = repara_alfa(alfa, [1, -1], 1.0)
    np.testing.assert_array_equal(reparat, alfa)
    reparat[0] = 0.0
    assert alfa[0] == 0.5


def test_repara_alfa_reproductibilitate():
    alfa = np.array([0.8, 0.7, 0.6, 0.2])
    y = np.array([1, 1, 1, -1])
    a = repara_alfa(alfa, y, 1.0, rng=np.random.default_rng(42))
    b = repara_alfa(alfa, y, 1.0, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
    verifica_rezultat(a, y, 1.0)


def test_repara_alfa_fara_rng():
    y = [1, 1, -1]
    reparat = repara_alfa([0.8, 0.7, 0.2], y, 1.0)
    verifica_rezultat(reparat, y, 1.0)


# 3. Toleranta numerica folosita de implementare.
@pytest.mark.parametrize("suma", [EPS / 2, EPS, 2 * EPS])
def test_repara_alfa_toleranta(suma):
    alfa = np.array([suma, 0.0])
    y = np.array([1, -1])
    reparat = repara_alfa(alfa, y, 1.0, rng=np.random.default_rng(42))
    verifica_rezultat(reparat, y, 1.0)
    if suma < EPS:
        np.testing.assert_array_equal(reparat, alfa)
    else:
        np.testing.assert_array_equal(reparat, [0.0, 0.0])


# 4. Date generate aleatoriu, cu seminte fixe pentru reproductibilitate.
@pytest.mark.parametrize("n", [2, 10, 80, 320])
@pytest.mark.parametrize("C", [0.1, 1.0, 2.5])
def test_repara_alfa_date_aleatorii(n, C):
    for seed in range(10):
        rng = np.random.default_rng(seed)
        alfa = rng.uniform(-C, 2 * C, size=n)
        y = rng.choice([-1, 1], size=n)
        original = alfa.copy()
        reparat = repara_alfa(alfa, y, C, rng=rng)
        verifica_rezultat(reparat, y, C)
        np.testing.assert_array_equal(alfa, original)
        # Un vector deja reparat nu mai trebuie schimbat.
        din_nou = repara_alfa(reparat, y, C, rng=rng)
        np.testing.assert_array_equal(din_nou, reparat)


# 5. Date invalide: functia trebuie sa ridice ValueError.
@pytest.mark.parametrize("alfa,y,C", [
    pytest.param([0.2, 0.3], [1], 1.0, id="lungimi-diferite"),
    pytest.param([[0.2, 0.3]], [1, -1], 1.0, id="alfa-matrice"),
    pytest.param([0.2, 0.3], [[1, -1]], 1.0, id="y-matrice"),
    pytest.param([0.2, 0.3], [0, 1], 1.0, id="clasa-zero"),
    pytest.param([0.2, 0.3], [1, 2], 1.0, id="clasa-doi"),
    pytest.param([0.2, 0.3], [1, np.nan], 1.0, id="clasa-nan"),
    pytest.param([0.2, 0.3], [1, -1], 0.0, id="C-zero"),
    pytest.param([0.2, 0.3], [1, -1], -1.0, id="C-negativ"),
    pytest.param([0.2, 0.3], [1, -1], np.nan, id="C-nan"),
    pytest.param([0.2, 0.3], [1, -1], np.inf, id="C-inf"),
    pytest.param([np.nan, 0.3], [1, -1], 1.0, id="alfa-nan"),
    pytest.param([np.inf, 0.3], [1, -1], 1.0, id="alfa-inf"),
    pytest.param([-np.inf, 0.3], [1, -1], 1.0, id="alfa-minus-inf"),
])
def test_repara_alfa_date_invalide(alfa, y, C):
    with pytest.raises(ValueError):
        repara_alfa(alfa, y, C, rng=np.random.default_rng(42))
