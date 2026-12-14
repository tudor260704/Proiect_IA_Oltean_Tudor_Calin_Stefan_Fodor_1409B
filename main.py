from pathlib import Path

import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

from iris_data import pregateste_date_iris
from svm import verifica_constrangeri, calculeaza_w, calculeaza_b, prezice_svm, verifica_kkt
from evol import EvolParams, evolutionary_algorithm, fitness, precompute_R
from grafice import grafic_convergenta, grafic_frontiera, grafic_evolutie_frontiera


def titlu(text):
    print("\n" + "=" * 50)
    print(text)
    print("=" * 50)


def main():
    X_train, X_test, y_train, y_test = pregateste_date_iris()
    C = 1.0
    params = EvolParams(100, 0.9, 0.02, 1000)
    seed = 42
    print(f"Populatie: {params.no_chrom}, generatii: {params.no_generations}, C: {C}")
    etape = dict.fromkeys([0, 100, 200, 500, params.no_generations])

    # algoritmul evolutiv
    solutie, istoric = evolutionary_algorithm(X_train, y_train, C, params, seed=seed, etape=etape)
    print("Fitness initial:", istoric[0])
    alfa = solutie.values

    valid = verifica_constrangeri(alfa, y_train, C)

    if not valid:
        raise RuntimeError("Multiplicatorii nu respecta constrangerile SVM!")

    # modelul SVM
    w = calculeaza_w(alfa, X_train, y_train)
    b = calculeaza_b(alfa, X_train, y_train, w, C)

    predictii_train = prezice_svm(X_train, w, b)
    predictii_test = prezice_svm(X_test, w, b)

    acuratete_train = np.mean(predictii_train == y_train)
    acuratete_test = np.mean(predictii_test == y_test)

    kkt_evolutiv = verifica_kkt(alfa, X_train, y_train, w, b, C)

    # SVM de referinta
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

    titlu("REZULTATE SVM EVOLUTIV")
    print("Fitness minim:", solutie.fitness)
    print("Fitness vector zero:", fitness_zero)
    print("Multiplicatori valizi:", valid)
    print("Suma alfa_i * y_i:", np.dot(alfa, y_train))
    print("w:", w)
    print("b:", b)

    nr_suport = np.sum(alfa > 1e-6)
    print("Candidati vectori suport:", nr_suport)
    print(f"Acuratete train: {acuratete_train * 100:.2f}%")
    print(f"Acuratete test: {acuratete_test * 100:.2f}%")
    print("Matrice confuzie antrenare:")
    print(confusion_matrix(y_train, predictii_train, labels=[-1, 1]))
    print("Matrice confuzie test:")
    print(confusion_matrix(y_test, predictii_test, labels=[-1, 1]))

    titlu("VERIFICARE KKT - SVM EVOLUTIV")
    print(f"Eroare medie KKT: {kkt_evolutiv['eroare_medie']:.6f}")
    print(f"Eroare maxima KKT: {kkt_evolutiv['eroare_maxima']:.6f}")
    print("Numar incalcari KKT:", kkt_evolutiv["nr_incalcari"])
    print("Multiplicatori zero:", kkt_evolutiv["nr_zero"])
    print("Multiplicatori liberi:", kkt_evolutiv["nr_liberi"])
    print("Multiplicatori la C:", kkt_evolutiv["nr_la_C"])

    titlu("COMPARATIE CU SVM STANDARD")
    print("Fitness standard:", fitness_standard)
    print("Diferenta fitness:", solutie.fitness - fitness_standard)
    print("Vectori suport (sklearn):", len(svm_standard.support_))
    print(f"Acuratete train standard: {np.mean(predictii_standard_train == y_train) * 100:.2f}%")
    print(f"Acuratete test standard: {np.mean(predictii_standard_test == y_test) * 100:.2f}%")

    print("Incalcari KKT standard:", kkt_standard["nr_incalcari"])

    # salvarea rezultatelor
    director = Path(__file__).resolve().parent
    np.savetxt(director / "istoric.csv", np.column_stack((np.arange(len(istoric)), istoric)),
               fmt=["%d", "%.16g"], delimiter=",", header="generatie,fitness", comments="")
    grafic_convergenta(istoric, director / "convergenta.png", referinta=fitness_standard)
    grafic_frontiera(X_train, y_train, w, b, svm_standard, director / "frontiera_svm.png")

    grafic_evolutie_frontiera(X_train, y_train, etape, istoric, C, svm_standard, director / "evolutie_frontiera.png")

    print("\nGrafice salvate:")
    print("convergenta.png")
    print("frontiera_svm.png")
    print("evolutie_frontiera.png")


if __name__ == "__main__":
    main()
