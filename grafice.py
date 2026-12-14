import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def grafic_convergenta(istoric, destinatie="convergenta.png", referinta=None):
    fig, axe = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    inceput = (len(istoric) - 1) // 10
    for ax, start in zip(axe, (0, inceput)):
        ax.plot(range(start, len(istoric)), istoric[start:], color="#105d81", label="SVM evolutiv")
        if referinta is not None:
            ax.axhline(referinta, color="#b45309", linestyle="--", label="SVC liniar")
        ax.set_xlabel("Generația")
        ax.grid(alpha=0.25)
        ax.ticklabel_format(axis="y", useOffset=False)
    axe[0].set_ylabel("Fitness dual (minimizare)")
    axe[0].set_title("Evoluția completă")
    axe[1].set_title(f"Detaliu de la generația {inceput}")
    axe[0].legend()
    fig.savefig(destinatie, dpi=160)
    plt.close(fig)


def dreapta(xs, w, b, eticheta, stil):
    if abs(w[1]) > 1e-12:
        ys = -(w[0] * xs + b) / w[1]
        plt.plot(xs, ys, linestyle=stil, label=eticheta)
    else:
        plt.axvline(-b / w[0], linestyle=stil, label=eticheta)


def grafic_frontiera(X, y, w, b, svm_standard, destinatie="frontiera_svm.png"):
    plt.figure(figsize=(8, 5.5))

    clasa_minus = y == -1
    clasa_plus = y == 1

    plt.scatter(X[clasa_minus, 0], X[clasa_minus, 1], label="Versicolor (-1)", marker="o")
    plt.scatter(X[clasa_plus, 0], X[clasa_plus, 1], label="Virginica (+1)", marker="x")

    xmin = X[:, 0].min() - 0.5
    xmax = X[:, 0].max() + 0.5

    ymin = X[:, 1].min() - 0.5
    ymax = X[:, 1].max() + 0.5

    xs = np.linspace(xmin, xmax, 300)

    # frontierele de decizie
    dreapta(xs, w, b, "Frontiera SVM evolutiv", "-")
    dreapta(xs, svm_standard.coef_[0], svm_standard.intercept_[0], "Frontiera SVM standard", "--")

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


def grafic_evolutie_frontiera(X, y, etape, istoric, C, svm_standard, destinatie):
    from svm import calculeaza_w, calculeaza_b, prezice_svm

    modele = []
    for generatie, alfa in sorted(etape.items()):
        if alfa is None:
            continue
        w = calculeaza_w(alfa, X, y)
        b = calculeaza_b(alfa, X, y, w, C)
        modele.append((f"Generația {generatie}", w, b, f"Fitness {istoric[generatie]:.6f}"))

    modele.append(("SVM standard", svm_standard.coef_[0], svm_standard.intercept_[0], "Reper"))
    fig, axe = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.105, top=.80, hspace=.45, wspace=.10)
    fig.suptitle("Evoluția frontierei de decizie pe datele de antrenare", fontsize=20, y=.98)
    fig.supxlabel("Lungimea petalei (standardizată)", y=.028)
    fig.supylabel("Lățimea petalei (standardizată)", x=.015)
    xmin, ymin = X.min(axis=0) - 0.35
    xmax, ymax = X.max(axis=0) + 0.35

    for ax, (titlu, w, b, detaliu) in zip(axe.flat, modele):
        corecte = np.sum(prezice_svm(X, w, b) == y)
        ax.set_title(titlu, loc="left", fontsize=14, weight="bold", pad=23)
        ax.text(0, 1.025, f"{detaliu}   •   {corecte}/{len(y)} corecte", transform=ax.transAxes, color="#435268")
        ax.scatter(*X[y == -1].T, color="#1675ac", s=29, label="Versicolor (−1)")
        ax.scatter(*X[y == 1].T, color="#d65a0e", marker="x", s=36, label="Virginica (+1)")
        if abs(w[1]) > 1e-12:
            xs = np.array([xmin, xmax])
            ax.plot(xs, -(w[0] * xs + b) / w[1], color="#173449", lw=2)
        elif abs(w[0]) > 1e-12:
            ax.axvline(-b / w[0], color="#173449", lw=2)
        else:
            ax.text(.5, .5, "Scor constant", transform=ax.transAxes, ha="center")
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax))
        ax.set_axisbelow(True)
        ax.grid(color="#e0e6ea")
        for margine in ax.spines.values():
            margine.set_color("#bac8d0")

    for ax in list(axe.flat)[len(modele):]:
        ax.set_visible(False)
    fig.legend(*axe[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .94),
               ncol=2, frameon=False, fontsize=11)
    fig.savefig(destinatie, dpi=160)
    plt.close(fig)