
import numpy as np

from iris_data import pregateste_date_iris

from svm import (
    svm_cu_dual_fitness,
    verifica_constrangeri,
    repara_alfa,
    calculeaza_w,
    calculeaza_b,
    prezice_svm
)

from evol import (
    EvolParams,
    evolutionary_algorithm,
    fitness,
    precompute_R
)


def main():
    # 1. Test simplu pentru w, b si predictii
    X_mic = np.array([
        [-1.0, 0.0],
        [1.0, 0.0]
    ])

    y_mic = np.array([-1, 1])
    alfa_mic = np.array([0.5, 0.5])

    w = calculeaza_w(
        alfa_mic, X_mic, y_mic
    )

    b = calculeaza_b(
        alfa_mic, X_mic, y_mic, w, C=1
    )

    assert np.allclose(w, [1, 0])
    assert np.isclose(b, 0)

    assert np.array_equal(
        prezice_svm(X_mic, w, b),
        y_mic
    )

    # 2. Testam repararea multiplicatorilor
    y = np.array([-1, -1, 1, 1])

    alfa_1 = np.array([0.2, 0.5, 0.3, 0.8])
    alfa_2 = np.array([0.2, 0.8, 0.3, 0.3])

    for alfa in (alfa_1, alfa_2):
        original = alfa.copy()

        reparat = repara_alfa(
            alfa,
            y,
            1,
            rng=np.random.default_rng(42)
        )

        assert verifica_constrangeri(reparat, y, 1)

        # Vectorul original nu trebuie modificat
        assert np.array_equal(alfa, original)

    # 3. Testam pe cele 80 de flori Iris
    X_train, _, y_train, _ = pregateste_date_iris()

    alfa_80 = np.random.default_rng(5).uniform(
        0, 1, len(y_train)
    )

    alfa_80 = repara_alfa(
        alfa_80, y_train, 1
    )

    assert verifica_constrangeri(
        alfa_80, y_train, 1
    )

    # 4. Verificam echivalenta functiilor fitness
    R = precompute_R(X_train, y_train)

    fitness_svm = svm_cu_dual_fitness(
        alfa_80, X_train, y_train
    )

    fitness_evol = fitness(alfa_80, R)

    assert np.isclose(
        fitness_svm,
        -fitness_evol
    )

    # 5. Testam elitismul si reproducibilitatea
    params = EvolParams(
        no_chrom=20,
        crossover_prob=0.9,
        mutation_prob=0.01,
        no_generations=10
    )

    solutie, istoric = evolutionary_algorithm(
        X_train,
        y_train,
        1,
        params,
        seed=42,
        verbose=False
    )

    solutie2, istoric2 = evolutionary_algorithm(
        X_train,
        y_train,
        1,
        params,
        seed=42,
        verbose=False
    )

    # 10 generatii + populatia initiala
    assert len(istoric) == 11

    # Fitness-ul minim nu trebuie sa creasca
    assert np.all(np.diff(istoric) <= 1e-9)

    # Fitness-ul final coincide cu ultima valoare
    assert np.isclose(
        solutie.fitness,
        istoric[-1]
    )

    # Aceeasi seed produce acelasi istoric
    assert np.allclose(
        istoric,
        istoric2
    )

    assert verifica_constrangeri(
        solutie.values,
        y_train,
        1
    )

    print("Toate testele au trecut!")


if __name__ == "__main__":
    main()
