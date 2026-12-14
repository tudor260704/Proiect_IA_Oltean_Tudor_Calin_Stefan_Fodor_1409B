import csv
from pathlib import Path

import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from evol import EvolParams, evolutionary_algorithm

from svm import calculeaza_w, calculeaza_b, prezice_svm, verifica_kkt


def pregateste_date_validare(impartire=17):
    iris = load_iris()

    X = iris.data[:, [2, 3]]
    y = iris.target

    masca = np.isin(y, [1, 2])
    X = X[masca]
    y = np.where(y[masca] == 1, -1, 1)

    # 20 de exemple pentru test
    X_train_full, _, y_train_full, _ = train_test_split(X, y, test_size=0.2, random_state=26, stratify=y)

    # 60 antrenare, 20 validare
    split = train_test_split(X_train_full, y_train_full, test_size=0.25, random_state=impartire, stratify=y_train_full)
    X_subtrain, X_val, y_subtrain, y_val = split

    scaler = StandardScaler()
    X_subtrain = scaler.fit_transform(X_subtrain)
    X_val = scaler.transform(X_val)

    return X_subtrain, X_val, y_subtrain, y_val


def main():
    X_train, X_val, y_train, y_val = pregateste_date_validare()

    C = 1.0

    # nume, populatie, generatii, mutatie
    configuratii = [
        ("g100", 100, 100, 0.02),
        ("g500", 100, 500, 0.02),
        ("g1000", 100, 1000, 0.02)
    ]

    seminte = [42, 43, 44]
    rezultate = []

    for nume, pop, generatii, mutatie in configuratii:
        params = EvolParams(pop, 0.9, mutatie, generatii)
        for seed in seminte:
            solutie, _ = evolutionary_algorithm(X_train, y_train, C, params, seed=seed, verbose=False)
            alfa = solutie.values
            w = calculeaza_w(alfa, X_train, y_train)
            b = calculeaza_b(alfa, X_train, y_train, w, C)
            kkt = verifica_kkt(alfa, X_train, y_train, w, b, C)
            acc = np.mean(prezice_svm(X_val, w, b) == y_val)

            rezultate.append({
                "configuratie": nume, "populatie": pop, "generatii": generatii,
                "mutatie": mutatie, "seed": seed, "fitness": solutie.fitness,
                "acuratete_validare": acc, "eroare_medie_kkt": kkt["eroare_medie"],
                "nr_incalcari_kkt": kkt["nr_incalcari"]
            })
            print(f"{nume}, seed={seed}: fitness={solutie.fitness:.4f}, validare={acc:.2%}")

    destinatie = Path(__file__).with_name("rezultate_experimente.csv")
    with destinatie.open("w", newline="", encoding="utf-8") as fisier:
        writer = csv.DictWriter(fisier, fieldnames=rezultate[0].keys())
        writer.writeheader()
        writer.writerows(rezultate)

    print("\nREZUMAT EXPERIMENTE")
    for nume, *_ in configuratii:
        grup = [r for r in rezultate if r["configuratie"] == nume]
        fitness = np.mean([r["fitness"] for r in grup])
        acc = np.mean([r["acuratete_validare"] for r in grup])
        eroare = np.mean([r["eroare_medie_kkt"] for r in grup])
        print(f"{nume}: fitness={fitness:.4f}, validare={acc:.2%}, eroare medie KKT={eroare:.4f}")


if __name__ == "__main__":
    main()