import numpy as np


def svm_cu_dual_fitness(alfa, X, y):
    termenul_liniar = np.sum(alfa)

    K = X @ X.T
    alfa_y = alfa * y

    termenul_patratic = 0.5 * (alfa_y @ K @ alfa_y)

    # W(alfa) este suma multiplicatorilor minus jumatate din norma lui w la patrat.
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
        raise ValueError("alfa si y trebuie sa fie vectori de aceeasi lungime")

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

    pozitii = np.flatnonzero((y == clasa) & (alfa > 0))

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
    # Fiecare exemplu contribuie la w cu alfa_i * y_i * x_i.
    return X.T @ (alfa * y)


def calculeaza_b(alfa, X, y, w, C):
    eps = min(1e-6, C / 4)
    liberi = (alfa > eps) & (alfa < C - eps)
    valori = y - X @ w

    # Pentru un vector suport liber, y_i * (w @ x_i + b) = 1.
    if np.any(liberi):
        return float(np.mean(valori[liberi]))

    # La limitele 0 si C, conditiile KKT dau doar limite pentru b.
    zero = alfa <= eps
    la_C = alfa >= C - eps
    jos = (zero & (y == 1)) | (la_C & (y == -1))
    sus = (zero & (y == -1)) | (la_C & (y == 1))
    if not np.any(jos) or not np.any(sus):
        raise ValueError("Nu se pot determina ambele limite pentru b")

    # Daca limitele se contrazic, mijlocul minimizeaza abaterea maxima.
    return float((np.max(valori[jos]) + np.min(valori[sus])) / 2)


def prezice_svm(X, w, b):
    return np.where(X @ w + b >= 0, 1, -1)


def verifica_kkt(alfa, X, y, w, b, C):
    eps = min(1e-6, C / 4)

    # Calculam marginea functionala pentru fiecare exemplu
    margini = y * (X @ w + b)

    # Identificam cele trei categorii de multiplicatori
    masca_zero = alfa <= eps

    masca_liberi = ((alfa > eps) & (alfa < C - eps))

    masca_C = alfa >= C - eps

    # Cazul 1: alfa = 0 -> margine >= 1
    erori_zero = np.maximum(0, 1 - margini[masca_zero])

    # Cazul 2: 0 < alfa < C -> margine = 1
    erori_liberi = np.abs(margini[masca_liberi] - 1)

    # Cazul 3: alfa = C -> margine <= 1
    erori_C = np.maximum(0, margini[masca_C] - 1)

    # Reunim erorile
    toate_erorile = np.concatenate([erori_zero, erori_liberi, erori_C])

    return {
        "eroare_medie": float(np.mean(toate_erorile)),
        "eroare_maxima": float(np.max(toate_erorile)),
        "nr_incalcari": int(np.sum(toate_erorile > 1e-3)),
        "nr_zero": int(np.sum(masca_zero)),
        "nr_liberi": int(np.sum(masca_liberi)),
        "nr_la_C": int(np.sum(masca_C))
    }
