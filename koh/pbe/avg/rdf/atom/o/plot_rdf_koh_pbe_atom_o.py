from pathlib import Path
import csv

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "rdf_koh-pbe_atom_o.pdf"

SERIES = [
    (
        "O-O",
        BASE_DIR / "rdf_O_O_[O1r_O1o].csv",
        BASE_DIR / "rdf_O_O_[O1r_O1o]_stddev.csv",
        "#1f77b4",
    ),
    (
        "O-H",
        BASE_DIR / "rdf_O_H_[O1r_H1o].csv",
        BASE_DIR / "rdf_O_H_[O1r_H1o]_stddev.csv",
        "#d62728",
    ),
    (
        "O-K",
        BASE_DIR / "rdf_O_K_[O1r_K1o].csv",
        BASE_DIR / "rdf_O_K_[O1r_K1o]_stddev.csv",
        "#2ca02c",
    ),
]


def read_rdf_csv(path: Path) -> tuple[list[float], list[float]]:
    distances = []
    values = []

    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter=";")
        for row in reader:
            if not row or row[0].startswith("#"):
                continue

            distances.append(float(row[0]))
            values.append(float(row[1]))

    return distances, values


def main() -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.subplots_adjust(left=0.15, bottom=0.15)

    for label, mean_path, stddev_path, color in SERIES:
        x_mean, y_mean = read_rdf_csv(mean_path)
        x_std, y_std = read_rdf_csv(stddev_path)

        if x_mean != x_std:
            raise ValueError(f"Distance grids do not match for {label}.")

        lower = [max(mean - std, 0.0) for mean, std in zip(y_mean, y_std)]
        upper = [mean + std for mean, std in zip(y_mean, y_std)]

        ax.plot(x_mean, y_mean, label=label, color=color, linewidth=2)
        ax.fill_between(x_mean, lower, upper, color=color, alpha=0.22)

    ax.set_xlabel("Distance / pm")
    ax.set_ylabel("g(r)")
    ax.set_title("KOH PBE Atomic Oxygen RDFs")
    legend = ax.legend(frameon=True)
    legend.get_frame().set_linewidth(0.0)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.set_xlim([50,500])
    ax.set_ylim([0,4])

    fig.savefig(OUTPUT_FILE)
    plt.close(fig)

    print(f"Saved plot to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
