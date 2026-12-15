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
    """Загрузить исходные замеры, сохранив их для анализа распределения."""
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
    """s — выборочное стандартное отклонение (ddof=1), не доверительный интервал."""
    summary = (
        data.groupby(GROUP_COLUMNS)["seconds"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["cv_percent"] = 100 * summary["std"] / summary["mean"]
    summary["status"] = np.where(
        summary["count"] < 2,
        "insufficient",
        np.where(summary["count"] <= 20, "pilot", "measured"),
    )
    summary["high_variability"] = summary["cv_percent"] > 10
    return summary


def save_figure(fig, stem):
    """Сохранять после добавления всех подписей; PDF сохраняет векторный текст."""
    for extension in ("png", "pdf"):
        path = stem.with_suffix(f".{extension}")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        print(f"График сохранён: {path}")
    plt.close(fig)


def plot_data(data, folder=PLOTS_DIR):
    """Построить сравнение средних и гистограммы по исходным замерам."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    summary = summarize(data)
    summary.to_csv(folder / "summary.csv", index=False)

    groups = summary.groupby(["graph", "regex", "seed"])

    for number, ((graph, regex, seed), group) in enumerate(groups, start=1):
        fig, ax = plt.subplots(figsize=(9, 6))
        repeat_labels = []

        for index, (algorithm, part) in enumerate(group.groupby("algorithm")):
            part = part.sort_values("sources")
            color = f"C{index % 10}"
            ax.plot(
                part["sources"],
                part["mean"],
                marker=("o", "s", "^", "D")[index % 4],
                linestyle=("-", "--", "-.", ":")[index % 4],
                color=color,
                label=algorithm,
            )
            # При единственном замере s не определено: не подменяем его нулём.
            estimated = part.loc[part["count"] >= 2]
            ax.errorbar(
                estimated["sources"],
                estimated["mean"],
                yerr=estimated["std"],
                fmt="none",
                color=color,
                capsize=4,
            )
            for _, row in part.loc[part["count"] == 1].iterrows():
                ax.annotate(
                    "n=1",
                    (row["sources"], row["mean"]),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                )
            low, high = part["count"].min(), part["count"].max()
            repeat_labels.append(
                f"{algorithm}: n={low}"
                if low == high
                else f"{algorithm}: n={low}–{high}"
            )

        sources = sorted(group["sources"].unique())
        ax.set_xscale("log", base=2)
        ax.set_xticks(sources, labels=[str(s) for s in sources])

        ax.set_title(f"Граф {graph}, запрос «{regex}», seed={seed}", fontsize=14)
        ax.set_xlabel(
            "Количество стартовых вершин (логарифмическая шкала)", fontsize=12
        )
        ax.set_ylabel("Среднее время, с", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=11)

        notes = [
            "Среднее ± выборочное стандартное отклонение s; "
            + "; ".join(repeat_labels),
        ]
        if {"backend", "threads", "prepared"}.issubset(data.columns):
            row = data.iloc[0]
            scope = "общая подготовка вне замера" if row["prepared"] else "полный вызов"
            notes.append(f"{row['backend']}, потоков: {row['threads']}; {scope}")
        if (group["count"] == 1).any():
            notes.append("Точки с n=1: разброс не оценён")
        if (group["count"] <= 20).any():
            notes.append("Предварительные серии: есть точки с числом повторов n ≤ 20")
        if group["high_variability"].any():
            notes.append("Есть точки с s / среднее > 10%: требуется анализ разброса")
        fig.text(0.5, 0.02, "\n".join(notes), ha="center", fontsize=10)
        fig.tight_layout(rect=(0, 0.05 + 0.035 * len(notes), 1, 1))
        save_figure(fig, folder / f"{graph}_{number}")

        raw_group = data.loc[
            (data["graph"] == graph) & (data["regex"] == regex) & (data["seed"] == seed)
        ]
        plot_histograms(raw_group, folder, f"{graph}_{number}")
    return summary


def plot_histograms(data, folder, prefix):
    """Не удаляем выбросы; показываем все времена каждой конфигурации."""
    for sources, group in data.groupby("sources"):
        algorithms = list(group.groupby("algorithm"))
        fig, axes = plt.subplots(
            1,
            len(algorithms),
            figsize=(5 * len(algorithms), 4.5),
            squeeze=False,
        )
        for index, (algorithm, part) in enumerate(algorithms):
            ax = axes[0, index]
            times = part["seconds"]
            ax.hist(
                times,
                bins="auto",
                color=f"C{index % 10}",
                alpha=0.75,
                edgecolor="white",
            )
            ax.axvline(times.mean(), color="black", linestyle="--", label="Среднее")
            ax.set_title(f"{algorithm}, n={len(times)}", fontsize=13)
            ax.set_xlabel("Время, с", fontsize=12)
            ax.set_ylabel("Количество замеров", fontsize=12)
            ax.yaxis.get_major_locator().set_params(integer=True)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False)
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
    # В PDF используем векторные TrueType-шрифты.
    with plt.rc_context({"pdf.fonttype": 42}):
        summary = plot_data(load_data(args.name))
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
