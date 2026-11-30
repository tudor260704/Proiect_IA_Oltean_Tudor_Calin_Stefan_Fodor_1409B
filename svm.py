
import numpy as np


def svm_cu_dual_fitness(alfa, X, y):
    termenul_liniar = np.sum(alfa)

    K = X @ X.T
    alfa_y = alfa * y

    termenul_patratic = 0.5 * (alfa_y @ K @ alfa_y)

    # Functie de MAXIMIZARE
    return float(termenul_liniar - termenul_patratic)


def verifica_constrangeri(alfa, y, C, eps=1e-8):
    alfa = np.asarray(alfa)
    y = np.asarray(y)

    return bool(
        alfa.ndim == 1
        and y.ndim == 1
        and len(alfa) == len(y)
        and np.all(np.isfinite(alfa))
        and np.all((alfa >= -eps) & (alfa <= C + eps))
        and abs(np.dot(alfa, y)) < eps
    )


def repara_alfa(alfa, y, C, rng=None):
    y = np.asarray(y)
    alfa = np.array(alfa, dtype=float, copy=True)

    if alfa.ndim != 1 or y.ndim != 1 or len(alfa) != len(y):
        raise ValueError(
            "alfa si y trebuie sa fie vectori de aceeasi lungime"
        )

    if not np.all(np.isin(y, [-1, 1])):
        raise ValueError("clasele trebuie sa fie -1 sau +1")

    if not np.isfinite(C) or C <= 0:
        raise ValueError("C trebuie sa fie pozitiv si finit")

    if not np.all(np.isfinite(alfa)):
        raise ValueError("alfa contine valori nefinite")

    # Respectam constrangerea 0 <= alfa_i <= C
    alfa = np.clip(alfa, 0, C)

    # Calculam suma alfa_i * y_i
    suma = float(np.dot(alfa, y))

    if abs(suma) < 1e-8:
        return alfa

    # Alegem clasa din care trebuie sa reducem
    clasa = 1 if suma > 0 else -1

    pozitii = np.flatnonzero(
        (y == clasa) & (alfa > 0)
    )

    if rng is None:
        rng = np.random.default_rng()

    pozitii = rng.permutation(pozitii)

    diferenta = abs(suma)

    for i in pozitii:
        reducere = min(alfa[i], diferenta)

        alfa[i] -= reducere
        diferenta -= reducere

        if diferenta < 1e-8:
            break

    return alfa


def calculeaza_w(alfa, X, y):
    alfa_y = alfa * y

    w = X.T @ alfa_y

    return w


def calculeaza_b(alfa, X, y, w, C):
    eps = 1e-6

    # Selectam multiplicatorii liberi
    masca = (alfa > eps) & (alfa < C - eps)

    if not np.any(masca):
        raise ValueError("Nu exista vectori suport liberi")

    valori_b = y[masca] - X[masca] @ w

    b = np.mean(valori_b)

    return float(b)


def prezice_svm(X, w, b):
    scoruri = X @ w + b

    predictii = np.where(scoruri >= 0, 1, -1)

    return predictii

def verifica_kkt(alfa, X, y, w, b, C):
    eps = 1e-6

    # Calculam marginea pentru fiecare exemplu
    margini = y * (X @ w + b)

    # Impartim multiplicatorii in trei categorii
    masca_zero = alfa <= eps
    masca_liberi = (alfa > eps) & (alfa < C - eps)
    masca_C = alfa >= C - eps

    # Pentru alfa = 0 trebuie sa avem margine >= 1
    erori_zero = np.maximum(0, 1 - margini[masca_zero])

    # Pentru 0 < alfa < C trebuie sa avem margine = 1
    erori_liberi = np.abs(margini[masca_liberi] - 1)

    # Pentru alfa = C trebuie sa avem margine <= 1
    erori_C = np.maximum(0, margini[masca_C] - 1)

    # Reunim erorile tuturor exemplelor
    toate_erorile = np.concatenate([
        erori_zero,
        erori_liberi,
        erori_C
    ])

    return {
        "eroare_medie": float(np.mean(toate_erorile)),
        "eroare_maxima": float(np.max(toate_erorile)),
        "nr_incalcari": int(np.sum(toate_erorile > 1e-3)),
        "nr_zero": int(np.sum(masca_zero)),
        "nr_liberi": int(np.sum(masca_liberi)),
        "nr_la_C": int(np.sum(masca_C))
    }

def verifica_kkt(alfa, X, y, w, b, C):
    eps = 1e-6

    # Calculam marginea functionala pentru fiecare exemplu
    margini = y * (X @ w + b)

    # Identificam cele trei categorii de multiplicatori
    masca_zero = alfa <= eps

    masca_liberi = (
        (alfa > eps) &
        (alfa < C - eps)
    )

    masca_C = alfa >= C - eps

    # Cazul 1: alfa = 0 -> margine >= 1
    erori_zero = np.maximum(
        0,
        1 - margini[masca_zero]
    )

    # Cazul 2: 0 < alfa < C -> margine = 1
    erori_liberi = np.abs(
        margini[masca_liberi] - 1
    )

    # Cazul 3: alfa = C -> margine <= 1
    erori_C = np.maximum(
        0,
        margini[masca_C] - 1
    )

    # Reunim erorile
    toate_erorile = np.concatenate([
        erori_zero,
        erori_liberi,
        erori_C
    ])

    return {
        "eroare_medie": float(np.mean(toate_erorile)),
        "eroare_maxima": float(np.max(toate_erorile)),
        "nr_incalcari": int(
            np.sum(toate_erorile > 1e-3)
        ),
        "nr_zero": int(np.sum(masca_zero)),
        "nr_liberi": int(np.sum(masca_liberi)),
        "nr_la_C": int(np.sum(masca_C))
    }


