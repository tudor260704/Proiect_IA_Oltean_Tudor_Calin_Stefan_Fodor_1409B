import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from evol import EvolParams, evolutionary_algorithm
from svm import verifica_constrangeri


def genereaza_date(n):
    rng = np.random.default_rng(26)
    y = np.repeat([-1, 1], n // 2)
    rng.shuffle(y)
    X = rng.normal(size=(n, 2))
    X[:, 0] += 0.75 * y
    return X, y


def masoara_timp(X, y, P, G, seed):
    params = EvolParams(P, 0.9, 0.02, G)
    start = perf_counter()
    solutie, istoric = evolutionary_algorithm(X, y, 1, params, seed=seed, verbose=False)
    durata = perf_counter() - start
    assert verifica_constrangeri(solutie.values, y, 1)
    assert len(istoric) == G + 1 and np.all(np.isfinite(istoric))
    return durata


def salveaza_csv(destinatie, randuri):
    with destinatie.open("w", newline="", encoding="utf-8") as fisier:
        writer = csv.DictWriter(fisier, fieldnames=randuri[0].keys())
        writer.writeheader()
        writer.writerows(randuri)


def main():
    director = Path(__file__).with_name("rezultate")
    director.mkdir(exist_ok=True)
    serii = {
        "P": ([10, 25, 50, 100, 200], "Dimensiunea populatiei"),
        "G": ([10, 25, 50, 100, 200], "Numarul de generatii"),
        "n": ([20, 40, 80, 160, 320], "Numarul de exemple")
    }
    rulari, rezumat = [], []

    for serie, (valori, eticheta) in serii.items():
        grup = []
        for v in valori:
            # variaza un singur parametru
            P = v if serie == "P" else 50
            G = v if serie == "G" else 50
            n = v if serie == "n" else 80
            X, y = genereaza_date(n)
            durate = []
            for seed in range(42, 52):
                t = masoara_timp(X, y, P, G, seed)
                durate.append(t)
                rulari.append(dict(serie=serie, valoare=v, P=P, G=G, n=n, seed=seed, timp=t))
            rand = dict(serie=serie, valoare=v, minim=min(durate), mediana=np.median(durate),
                        medie=np.mean(durate), maxim=max(durate), abatere=np.std(durate, ddof=1))
            grup.append(rand)
            rezumat.append(rand)
            print(serie, v, "mediana:", rand["mediana"])
        # graficul min-max
        mediana = np.array([r["mediana"] for r in grup])
        jos = mediana - [r["minim"] for r in grup]
        sus = [r["maxim"] for r in grup] - mediana
        plt.figure(figsize=(8, 5))
        plt.errorbar(valori, mediana, yerr=[jos, sus], fmt="o-", capsize=4, label="Timp median (min-max)")
        plt.xlabel(eticheta)
        plt.ylabel("Timp de executie (s)")
        plt.title("Performanta in functie de " + eticheta.lower())
        plt.xticks(valori)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(director / f"performanta_{serie}.png", dpi=150)
        plt.close()

    salveaza_csv(director / "benchmark_rulari.csv", rulari)
    salveaza_csv(director / "benchmark_rezumat.csv", rezumat)


if __name__ == "__main__":
    main()
