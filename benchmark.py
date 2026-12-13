"""Benchmark EP: masoara timpul algoritmului evolutiv din evol.py."""

import argparse
import csv
import platform
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from evol import EvolParams, evolutionary_algorithm
from svm import verifica_constrangeri

C = 1.0
N_BAZA = 80
P_BAZA = 50
G_BAZA = 50
D = 2
SEED_DATE = 26
SEED_ALGORITM = 42


def genereaza_date(n):
    """Date sintetice echilibrate, cu doua caracteristici si clase -1/+1."""
    rng = np.random.default_rng(SEED_DATE)
    y = np.repeat([-1, 1], n // 2)
    rng.shuffle(y)
    X = rng.normal(size=(n, D))
    X[:, 0] += 0.75 * y
    return X, y


def masoara_timp(X, y, populatie, generatii, seed):
    params = EvolParams(
        no_chrom=populatie,
        crossover_prob=0.9,
        mutation_prob=0.01,
        no_generations=generatii,
    )

    start = perf_counter()
    solutie, istoric = evolutionary_algorithm(
        X, y, C, params, seed=seed, verbose=False
    )
    durata = perf_counter() - start

    # Verificarile sunt efectuate in afara intervalului cronometrat.
    if not verifica_constrangeri(solutie.values, y, C):
        raise RuntimeError("Solutia obtinuta nu este fezabila.")
    if len(istoric) != generatii + 1:
        raise RuntimeError("Istoricul are o lungime incorecta.")
    if not np.all(np.isfinite(istoric)):
        raise RuntimeError("Fitness nevalid.")

    return durata, solutie.fitness


def salveaza_csv(cale, randuri):
    with cale.open("w", newline="", encoding="utf-8") as fisier:
        writer = csv.DictWriter(fisier, fieldnames=list(randuri[0]))
        writer.writeheader()
        writer.writerows(randuri)


def grafic(rezumat, experiment, eticheta, director):
    randuri = [r for r in rezumat if r["experiment"] == experiment]
    x = [r["valoare"] for r in randuri]
    y = [r["timp_median_s"] for r in randuri]

    # Intervalul min-max arata variatia masuratorilor, nu un interval de incredere.
    erori = [
        [r["timp_median_s"] - r["timp_min_s"] for r in randuri],
        [r["timp_max_s"] - r["timp_median_s"] for r in randuri],
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(x, y, yerr=erori, marker="o", capsize=4,
                label="Timp median (min-max)")
    ax.set_xlabel(eticheta)
    ax.set_ylabel("Timp de executie (s)")
    ax.set_title(f"Performanta in functie de {eticheta}")
    ax.set_xticks(x)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(director / f"timp_{experiment}.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetari", type=int, default=5)
    parser.add_argument("--director", type=Path,
                        default=Path(__file__).resolve().parent / "rezultate")
    args = parser.parse_args()
    if args.repetari < 1:
        parser.error("--repetari trebuie sa fie cel putin 1")
    director = args.director
    director.mkdir(parents=True, exist_ok=True)

    # Experiment, valoare variata, n, P, G
    configuratii = []
    for p in (10, 25, 50, 100, 200):
        configuratii.append(("populatie", p, N_BAZA, p, G_BAZA))
    for g in (10, 25, 50, 100, 200):
        configuratii.append(("generatii", g, N_BAZA, P_BAZA, g))
    for n in (20, 40, 80, 160, 320):
        configuratii.append(("date", n, n, P_BAZA, G_BAZA))

    date = {n: genereaza_date(n) for n in {c[2] for c in configuratii}}
    rezultate = []
    rezumat = []

    # Un singur fir BLAS pentru comparatii mai stabile intre dimensiuni.
    with threadpool_limits(limits=1, user_api="blas"):
        X, y = date[N_BAZA]
        masoara_timp(X, y, 10, 5, SEED_ALGORITM)  # incalzire, nesalvata

        for experiment, valoare, n, p, g in configuratii:
            X, y = date[n]
            timpi = []
            for i in range(args.repetari):
                seed = SEED_ALGORITM + i
                durata, fitness = masoara_timp(X, y, p, g, seed)
                timpi.append(durata)
                rezultate.append({
                    "experiment": experiment, "valoare": valoare,
                    "n": n, "d": D, "populatie": p, "generatii": g,
                    "repetare": i + 1, "seed": seed,
                    "timp_s": durata, "fitness": fitness,
                })

            rezumat.append({
                "experiment": experiment, "valoare": valoare,
                "n": n, "d": D, "populatie": p, "generatii": g,
                "repetari": args.repetari,
                "timp_mediu_s": mean(timpi),
                "timp_median_s": median(timpi),
                "timp_min_s": min(timpi), "timp_max_s": max(timpi),
                "deviatie_standard_s": stdev(timpi) if len(timpi) > 1 else "",
            })
            print(f"{experiment:10s} | n={n:3d} P={p:3d} G={g:3d} | "
                  f"mediu={mean(timpi):.6f} s | median={median(timpi):.6f} s",
                  flush=True)

    salveaza_csv(director / "benchmark_rulari.csv", rezultate)
    salveaza_csv(director / "benchmark_rezumat.csv", rezumat)
    for experiment, eticheta in (
        ("populatie", "dimensiunea populatiei (P)"),
        ("generatii", "numarul de generatii (G)"),
        ("date", "numarul de exemple (n)"),
    ):
        grafic(rezumat, experiment, eticheta, director)

    (director / "benchmark_mediu.txt").write_text(
        f"Sistem: {platform.platform()}\n"
        f"Procesor: {platform.processor() or 'nespecificat'}\n"
        f"Python: {platform.python_version()}\n"
        f"NumPy: {np.__version__}\n"
        f"BLAS: limitat la 1 fir\n"
        f"Repetari: {args.repetari}\n"
        f"C={C}, d={D}, crossover=0.9, mutatie=0.01\n"
        f"Seed date: {SEED_DATE}; seed algoritm initial: {SEED_ALGORITM}\n"
        "Date sintetice, echilibrate; timpul include intreaga optimizare.\n",
        encoding="utf-8",
    )
    print(f"\nRezultate salvate in: {director}")


if __name__ == "__main__":
    main()
