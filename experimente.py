
import csv
from pathlib import Path

import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from evol import EvolParams, evolutionary_algorithm

from svm import (
    calculeaza_w,
    calculeaza_b,
    prezice_svm
)


def pregateste_date_validare():
    iris = load_iris()

    X = iris.data[:, [2, 3]]
    y = iris.target

    # Pastram Versicolor si Virginica
    masca = np.isin(y, [1, 2])

    X = X[masca]
    y = np.where(y[masca] == 1, -1, 1)

    # Rezervam 20% pentru testul final
    X_train_full, _, y_train_full, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=26,
        stratify=y
    )

    # Din cele 80 de exemple, 60 pentru antrenare
    # si 20 pentru validare
    X_subtrain, X_val, y_subtrain, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.25,
        random_state=17,
        stratify=y_train_full
    )

    # Standardizam doar pe subtrain
    scaler = StandardScaler()

    X_subtrain = scaler.fit_transform(X_subtrain)
    X_val = scaler.transform(X_val)

    return X_subtrain, X_val, y_subtrain, y_val


def main():
    X_train, X_val, y_train, y_val = pregateste_date_validare()

    C = 1.0

    # Nume, populatie, generatii, probabilitate mutatie
    configuratii = [
        ("baza", 50, 100, 0.01),
        ("mai_multe_generatii", 50, 200, 0.01),
        ("populatie_mai_mare", 100, 100, 0.01),
        ("mutatie_mai_mare", 50, 100, 0.05)
    ]

    seminte = [42, 43, 44]

    rezultate = []

    for nume, pop, generatii, mutatie in configuratii:

        for seed in seminte:

            params = EvolParams(
                no_chrom=pop,
                crossover_prob=0.9,
                mutation_prob=mutatie,
                no_generations=generatii
            )

            solutie, istoric = evolutionary_algorithm(
                X_train,
                y_train,
                C,
                params,
                seed=seed,
                verbose=False
            )

            alfa = solutie.values

            # Construim clasificatorul
            w = calculeaza_w(
                alfa, X_train, y_train
            )

            try:
                b = calculeaza_b(
                    alfa, X_train, y_train, w, C
                )

                predictii = prezice_svm(
                    X_val, w, b
                )

                acc_val = float(
                    np.mean(predictii == y_val)
                )

            except ValueError:
                # Nu exista multiplicatori liberi
                acc_val = float("nan")

            rezultate.append({
                "configuratie": nume,
                "populatie": pop,
                "generatii": generatii,
                "mutatie": mutatie,
                "seed": seed,
                "fitness": solutie.fitness,
                "acuratete_validare": acc_val
            })

            print(
                f"{nume}, seed={seed}: "
                f"fitness={solutie.fitness:.4f}, "
                f"validare={acc_val:.2%}"
            )

    # Salvam rezultatele intr-un fisier CSV
    destinatie = (
        Path(__file__).resolve().parent /
        "rezultate_experimente.csv"
    )

    with destinatie.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as fisier:

        writer = csv.DictWriter(
            fisier,
            fieldnames=rezultate[0].keys()
        )

        writer.writeheader()
        writer.writerows(rezultate)

    print("\nREZUMAT EXPERIMENTE")

    for nume, *_ in configuratii:

        subset = [
            r for r in rezultate
            if r["configuratie"] == nume
        ]

        fitness_mediu = np.mean([
            r["fitness"] for r in subset
        ])

        acurateti_valide = [
            r["acuratete_validare"]
            for r in subset
            if np.isfinite(r["acuratete_validare"])
        ]

        if acurateti_valide:
            acc_medie = np.mean(acurateti_valide)
            text_acc = f"{acc_medie:.2%}"
        else:
            text_acc = "indisponibila"

        print(
            f"{nume}: "
            f"fitness mediu={fitness_mediu:.4f}, "
            f"validare medie={text_acc}"
        )

    print("\nDate salvate in:", destinatie)

    print(
        "Alegeti configuratia pe validare; "
        "apoi evaluati varianta aleasa pe TEST."
    )


if __name__ == "__main__":
    main()
