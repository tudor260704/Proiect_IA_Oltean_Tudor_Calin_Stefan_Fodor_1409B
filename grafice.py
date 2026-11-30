
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def grafic_convergenta(
    istoric,
    destinatie="convergenta.png",
    referinta=None
):
    plt.figure(figsize=(8, 4.5))

    plt.plot(
        range(len(istoric)),
        istoric,
        label="SVM evolutiv"
    )

    if referinta is not None:
        plt.axhline(
            referinta,
            linestyle="--",
            label="SVM standard (reper)"
        )

    plt.xlabel("Generatia (0 = populatia initiala)")
    plt.ylabel("Fitness dual (minimizare)")
    plt.title("Convergenta algoritmului evolutiv")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(destinatie, dpi=160)
    plt.close()


def grafic_frontiera(
    X,
    y,
    w,
    b,
    svm_standard,
    destinatie="frontiera_svm.png"
):
    plt.figure(figsize=(8, 5.5))

    clasa_minus = y == -1
    clasa_plus = y == 1

    plt.scatter(
        X[clasa_minus, 0],
        X[clasa_minus, 1],
        label="Versicolor (-1)",
        marker="o"
    )

    plt.scatter(
        X[clasa_plus, 0],
        X[clasa_plus, 1],
        label="Virginica (+1)",
        marker="x"
    )

    xmin = X[:, 0].min() - 0.5
    xmax = X[:, 0].max() + 0.5

    ymin = X[:, 1].min() - 0.5
    ymax = X[:, 1].max() + 0.5

    xs = np.linspace(xmin, xmax, 300)

    # Frontiera evolutiva:
    # w[0]*x + w[1]*y + b = 0

    if abs(w[1]) > 1e-12:
        ys = -(w[0] * xs + b) / w[1]

        plt.plot(
            xs,
            ys,
            label="Frontiera SVM evolutiv"
        )
    else:
        plt.axvline(
            -b / w[0],
            label="Frontiera SVM evolutiv"
        )

    # Frontiera SVM standard
    w_ref = svm_standard.coef_[0]
    b_ref = svm_standard.intercept_[0]

    if abs(w_ref[1]) > 1e-12:
        ys_ref = -(
            w_ref[0] * xs + b_ref
        ) / w_ref[1]

        plt.plot(
            xs,
            ys_ref,
            linestyle="--",
            label="Frontiera SVM standard"
        )
    else:
        plt.axvline(
            -b_ref / w_ref[0],
            linestyle="--",
            label="Frontiera SVM standard"
        )

    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)

    plt.xlabel("Lungimea petalei (standardizata)")
    plt.ylabel("Latimea petalei (standardizata)")
    plt.title("Frontiera de decizie: evolutiv vs. standard")

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(destinatie, dpi=160)
    plt.close()
