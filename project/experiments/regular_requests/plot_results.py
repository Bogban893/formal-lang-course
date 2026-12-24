import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MEASUREMENT_DIR = BASE_DIR / "measurement"
PLOTS_DIR = BASE_DIR / "plots"
GROUP_COLUMNS = ["graph", "regex", "seed", "sources", "algorithm"]


def load_data(name, folder=MEASUREMENT_DIR):
    path = Path(folder) / f"{name}.csv"
    df = pd.read_csv(path)
    required = GROUP_COLUMNS + ["repeat", "seconds"]
    if not set(required).issubset(df.columns) or df.empty:
        raise ValueError(
            "CSV должен содержать замеры и столбцы: " + ", ".join(required)
        )
    if df[required].isna().any().any():
        raise ValueError("В обязательных столбцах CSV есть пропущенные значения")
    for column in ("sources", "repeat", "seconds"):
        df[column] = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(df[column]).all() or (df[column] <= 0).any():
            raise ValueError(f"Столбец {column} должен содержать положительные числа")
    for column in ("sources", "repeat"):
        if (df[column] % 1 != 0).any():
            raise ValueError(f"Столбец {column} должен содержать целые числа")
    if df.duplicated(GROUP_COLUMNS + ["repeat"]).any():
        raise ValueError(
            "Повторяются номера замеров одной конфигурации. "
            "Храните разные запуски в отдельных CSV, чтобы не смешивать серии."
        )
    for column in ("backend", "threads", "prepared"):
        if column in df and df[column].nunique(dropna=False) != 1:
            raise ValueError(f"Не смешивайте разные {column} в одной серии")
    return df


def summarize(data):
    summary = (
        data.groupby(GROUP_COLUMNS)["seconds"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
    )
    summary["cv_percent"] = 100 * summary["std"] / summary["mean"]
    summary["status"] = np.where(
        summary["count"] < 2,
        "insufficient",
        np.where(summary["count"] <= 20, "pilot", "measured"),
    )
    summary["high_variability"] = summary["cv_percent"] > 10
    if "nodes" in data:
        summary = summary.merge(
            data[["graph", "nodes"]].drop_duplicates(),
            on="graph",
            validate="many_to_one",
        )
    return summary


def with_shared_full_sources(summary):
    result = summary.copy()
    result["full_sources_shared"] = False
    if "nodes" not in result:
        return result
    shared = []
    for _, group in result.groupby(["graph", "regex"]):
        full = group.loc[group["sources"] == group["nodes"]]
        full = full.sort_values("seed").drop_duplicates("algorithm")
        if full.empty:
            continue
        for seed in group["seed"].unique():
            existing = group.loc[
                (group["seed"] == seed) & (group["sources"] == group["nodes"]),
                "algorithm",
            ]
            missing = full.loc[~full["algorithm"].isin(existing)].copy()
            missing["seed"] = seed
            missing["full_sources_shared"] = True
            shared.append(missing)
    return pd.concat([result, *shared], ignore_index=True)


def save_figure(fig, stem):
    for extension in ("png", "pdf"):
        path = stem.with_suffix(f".{extension}")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        print(f"График сохранён: {path}")
    plt.close(fig)


def plot_data(data, folder=PLOTS_DIR, histograms=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    summary = summarize(data)
    summary.to_csv(folder / "summary.csv", index=False)

    groups = with_shared_full_sources(summary).groupby(["graph", "regex", "seed"])

    for number, ((graph, regex, seed), group) in enumerate(groups, start=1):
        fig, ax = plt.subplots(figsize=(9, 6))

        for index, (algorithm, part) in enumerate(group.groupby("algorithm")):
            part = part.sort_values("sources")
            color = f"C{index % 10}"
            ax.plot(
                part["sources"],
                part["mean"],
                marker=("o", "s", "^", "D", "v", "P")[index % 6],
                linestyle=("-", "--", "-.", ":")[index % 4],
                color=color,
                label=algorithm,
            )
            estimated = part.loc[part["count"] >= 2]
            ax.errorbar(
                estimated["sources"],
                estimated["mean"],
                yerr=estimated["std"],
                fmt="none",
                color=color,
                capsize=4,
            )
        sources = sorted(group["sources"].unique())
        ax.set_xscale("log", base=2)
        ax.set_xticks(
            sources,
            labels=[f"{s:,}".replace(",", " ") for s in sources],
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )

        ax.set_title(f"Граф {graph}, запрос «{regex}», seed={seed}", fontsize=14)
        ax.set_xlabel(
            "Количество стартовых вершин (логарифмическая шкала)", fontsize=12
        )
        ax.set_ylabel("Среднее время, с", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=11)

        low, high = group["count"].min(), group["count"].max()
        repeats = f"n={low}" if low == high else f"n={low}–{high}"
        notes = ["Среднее ± выборочное стандартное отклонение s; " + repeats]
        if group["full_sources_shared"].any():
            notes.append(
                "Точка S=V общая: использованы замеры полного множества при первом seed"
            )
        if {"backend", "threads", "prepared"}.issubset(data.columns):
            row = data.iloc[0]
            scope = "общая подготовка вне замера" if row["prepared"] else "полный вызов"
            notes.append(f"{row['backend']}, потоков: {row['threads']}; {scope}")
        if (group["count"] == 1).any():
            notes.append("Точки с n=1: разброс не оценён")
        if (group["count"] <= 20).any():
            notes.append("Пилотная серия: есть точки с n ≤ 20")
        if group["high_variability"].any():
            notes.append("Есть точки с CV > 10%; см. гистограммы")
        fig.text(0.5, 0.02, "\n".join(notes), ha="center", fontsize=10)
        fig.tight_layout(rect=(0, 0.05 + 0.035 * len(notes), 1, 1))
        save_figure(fig, folder / f"{graph}_{number}")

        raw_group = data.loc[
            (data["graph"] == graph) & (data["regex"] == regex) & (data["seed"] == seed)
        ]
        if histograms:
            plot_histograms(raw_group, folder, f"{graph}_{number}")
    return summary


def plot_histograms(data, folder, prefix):
    for sources, group in data.groupby("sources"):
        algorithms = list(group.groupby("algorithm"))
        columns = min(3, len(algorithms))
        rows = (len(algorithms) + columns - 1) // columns
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(5 * columns, 4.5 * rows),
            squeeze=False,
        )
        for index, (algorithm, part) in enumerate(algorithms):
            ax = axes.flat[index]
            times = part["seconds"]
            ax.hist(
                times,
                bins="auto",
                color=f"C{index % 10}",
                alpha=0.75,
                edgecolor="white",
            )
            ax.axvline(
                times.mean(),
                color=plt.rcParams["text.color"],
                linestyle="--",
                label="Среднее",
            )
            ax.set_title(f"{algorithm}, n={len(times)}", fontsize=13)
            ax.set_xlabel("Время, с", fontsize=12)
            ax.set_ylabel("Количество замеров", fontsize=12)
            ax.yaxis.get_major_locator().set_params(integer=True)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False)
        for ax in list(axes.flat)[len(algorithms) :]:
            ax.set_visible(False)
        row = group.iloc[0]
        fig.suptitle(
            f"{row['graph']}: {row['regex']}; стартов: {sources}; seed={row['seed']}",
            fontsize=14,
        )
        fig.tight_layout()
        save_figure(fig, folder / f"{prefix}_sources_{sources}_hist")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Анализ сохранённых замеров RPQ")
    parser.add_argument("name", nargs="?", default="pmd", help="Имя CSV без расширения")
    args = parser.parse_args()
    with plt.rc_context({"pdf.fonttype": 42}):
        summary = plot_data(load_data(args.name))
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
