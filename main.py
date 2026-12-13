from pathlib import Path

import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

from iris_data import pregateste_date_iris
from svm import verifica_constrangeri, calculeaza_w, calculeaza_b, prezice_svm, verifica_kkt
from evol import EvolParams, evolutionary_algorithm, fitness, precompute_R
from grafice import grafic_convergenta, grafic_frontiera


def main():
    X_train, X_test, y_train, y_test = pregateste_date_iris()

    C = 1.0
    params = EvolParams(no_chrom=100, crossover_prob=0.9, mutation_prob=0.01, no_generations=500)

    print(f"Populatie: {params.no_chrom}, generatii: {params.no_generations}, C: {C}")
    solutie, istoric = evolutionary_algorithm(X_train, y_train, C, params, seed=42)
    alfa = solutie.values

    valid = verifica_constrangeri(alfa, y_train, C)

    if not valid:
        raise RuntimeError("Multiplicatorii nu respecta constrangerile SVM!")

    w = calculeaza_w(alfa, X_train, y_train)
    b = calculeaza_b(alfa, X_train, y_train, w, C)

    predictii_train = prezice_svm(X_train, w, b)
    predictii_test = prezice_svm(X_test, w, b)

    acuratete_train = np.mean(predictii_train == y_train)
    acuratete_test = np.mean(predictii_test == y_test)

    kkt_evolutiv = verifica_kkt(alfa, X_train, y_train, w, b, C)

    # Folosim SVC ca reper pe aceleasi date de antrenare.
    svm_standard = SVC(kernel="linear", C=C)
    svm_standard.fit(X_train, y_train)

    predictii_standard_train = svm_standard.predict(X_train)
    predictii_standard_test = svm_standard.predict(X_test)

    alfa_standard = np.zeros(len(y_train))
    alfa_standard[svm_standard.support_] = np.abs(svm_standard.dual_coef_[0])

    R = precompute_R(X_train, y_train)
    fitness_standard = fitness(alfa_standard, R)
    fitness_zero = fitness(np.zeros(len(y_train)), R)

    w_standard = svm_standard.coef_[0]
    b_standard = float(svm_standard.intercept_[0])

    kkt_standard = verifica_kkt(alfa_standard, X_train, y_train, w_standard, b_standard, C)

    print("\n" + "=" * 50)
    print("REZULTATE SVM EVOLUTIV")
    print("=" * 50)
    print("Fitness minim:",solutie.fitness)
    print("Fitness vector zero:",fitness_zero)
    print("Multiplicatori valizi:",valid)
    print("Suma alfa_i * y_i:",np.dot(alfa, y_train))
    print("w:",w)
    print("b:",b)

    nr_suport = np.sum(alfa > 1e-6)
    nr_liberi = np.sum((alfa > 1e-6) & (alfa < C - 1e-6))
    print("Candidati vectori suport:",nr_suport)
    print("Multiplicatori liberi:",nr_liberi)
    print(f"Acuratete train: {acuratete_train * 100:.2f}%")
    print(f"Acuratete test: {acuratete_test * 100:.2f}%")
    print("Matrice confuzie antrenare:")
    print(confusion_matrix(y_train, predictii_train, labels=[-1, 1]))
    print("Matrice confuzie test:")
    print(confusion_matrix(y_test, predictii_test, labels=[-1, 1]))

    print("\n" + "=" * 50)
    print("VERIFICARE KKT - SVM EVOLUTIV")
    print("=" * 50)
    print(f"Eroare medie KKT: {kkt_evolutiv['eroare_medie']:.6f}")
    print(f"Eroare maxima KKT: {kkt_evolutiv['eroare_maxima']:.6f}")
    print("Numar incalcari KKT:",kkt_evolutiv["nr_incalcari"])
    print("Multiplicatori zero:",kkt_evolutiv["nr_zero"])
    print("Multiplicatori liberi:",kkt_evolutiv["nr_liberi"])
    print("Multiplicatori la C:",kkt_evolutiv["nr_la_C"])

    print("\n" + "=" * 50)
    print("COMPARATIE CU SVM STANDARD")
    print("=" * 50)
    print("Fitness evolutiv:",solutie.fitness)
    print("Fitness standard:",fitness_standard)
    print("Diferenta fitness:",solutie.fitness - fitness_standard)
    print("Vectori suport (sklearn):",len(svm_standard.support_))
    print(f"Acuratete train standard: {np.mean(predictii_standard_train == y_train) * 100:.2f}%")
    print(f"Acuratete test standard: {np.mean(predictii_standard_test == y_test) * 100:.2f}%")

    print("\n" + "=" * 50)
    print("COMPARATIE KKT")
    print("=" * 50)
    print(f"Eroare medie evolutiv: {kkt_evolutiv['eroare_medie']:.6f}")
    print(f"Eroare medie standard: {kkt_standard['eroare_medie']:.6f}")
    print(f"Eroare maxima evolutiv: {kkt_evolutiv['eroare_maxima']:.6f}")
    print(f"Eroare maxima standard: {kkt_standard['eroare_maxima']:.6f}")
    print("Incalcari KKT evolutiv:",kkt_evolutiv["nr_incalcari"])
    print("Incalcari KKT standard:",kkt_standard["nr_incalcari"])

    director = Path(__file__).resolve().parent
    grafic_convergenta(istoric, director / "convergenta.png", referinta=fitness_standard)
    grafic_frontiera(X_train, y_train, w, b, svm_standard, director / "frontiera_svm.png")

    print("\nGrafice salvate:")
    print("convergenta.png")
    print("frontiera_svm.png")


if __name__ == "__main__":
    main()
