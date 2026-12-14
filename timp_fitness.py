from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from benchmark import salveaza_csv
from evol import EvolParams, evolutionary_algorithm
from iris_data import pregateste_date_iris
from svm import verifica_constrangeri


def masoara(X, y, generatii, seed):
    params = EvolParams(100, 0.9, 0.02, generatii)
    start = perf_counter()
    solutie, istoric = evolutionary_algorithm(X, y, 1.0, params, seed=seed, verbose=False)
    timp = perf_counter() - start

    if not verifica_constrangeri(solutie.values, y, 1.0) or not np.isfinite(solutie.fitness):
        raise ValueError("Solutie invalida")
    if len(istoric) != generatii + 1 or solutie.fitness != istoric[-1]:
        raise ValueError("Istoric inconsistent")
    return dict(generatii=generatii, seed=seed, timp_s=timp, fitness=solutie.fitness)


def main():
    director = Path(__file__).with_name("rezultate")
    director.mkdir(exist_ok=True)
    X, _, y, _ = pregateste_date_iris()
    generatii = [100, 250, 500, 750, 1000]
    seminte = [42, 43, 44]
    rulari = []

    for seed in seminte:
        for g in generatii:
            r = masoara(X, y, g, seed)
            rulari.append(r)
            print(f"Seed {seed}, G={g}: {r['timp_s']:.3f} s, fitness {r['fitness']:.9f}")

    salveaza_csv(director / "timp_fitness_rulari.csv", rulari)
    rezumat = centralizeaza(rulari, generatii)
    salveaza_csv(director / "timp_fitness_rezumat.csv", rezumat)
    grafic(rezumat, director / "timp_fitness.png")
    print("Rezultate salvate in", director)


def centralizeaza(rulari, generatii):
    rezumat = []
    for g in generatii:
        grup = [r for r in rulari if r["generatii"] == g]
        timp = np.median([r["timp_s"] for r in grup])
        fitness = np.median([r["fitness"] for r in grup])
        rezumat.append(dict(generatii=g, timp_median_s=timp, fitness_median=fitness))
        print(f"G={g}: timp median {timp:.3f} s, fitness median {fitness:.9f}")
    return rezumat


def grafic(rezumat, destinatie):
    g = [r["generatii"] for r in rezumat]
    timpi = [r["timp_median_s"] for r in rezumat]
    fitness = [r["fitness_median"] for r in rezumat]

    fig, axe = plt.subplots(1, 2, figsize=(13, 5))
    fig.subplots_adjust(left=.06, right=.985, bottom=.19, top=.75, wspace=.20)
    fig.suptitle("Iris  •  Timp de antrenare și fitness în funcție de numărul de generații",
                 fontsize=17, weight="bold", color="#163552", y=.96)
    fig.text(.5, .82, "100 de indivizi   /   80 de exemple de antrenare   /   mediane pentru semințele 42, 43 și 44",
             ha="center", color="#455a70", fontsize=12)

    # timpul
    axe[0].bar(g, timpi, width=100, color="#16797a")
    axe[0].set_ylim(0, max(timpi) * 1.22)
    axe[0].set_title("Timp median (secunde)", loc="left", fontsize=13)
    # fitnessul
    axe[1].plot(g, fitness, "o-", color="#2a56a0", linewidth=2.5, markersize=7)
    axe[1].set_title("Fitness median (mai mic este mai bun)", loc="left", fontsize=13)
    axe[1].margins(y=.23)
    for ax in axe:
        ax.set_xlim(0, 1110)
        ax.set_xticks(g)
        ax.set_xlabel("Generații", labelpad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee5ec")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#c1ccd6")
        ax.tick_params(length=0, pad=6)
    for x, t, f in zip(g, timpi, fitness):
        axe[0].annotate(f"{t:.2f}".replace(".", ","), (x, t), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=11)
        axe[1].annotate(f"{f:.6f}".replace(".", ","), (x, f), xytext=(0, 10 if x != 250 else -18),
                        textcoords="offset points", ha="center", fontsize=10)
    fig.savefig(destinatie, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()