import shutil
import csv
from time import perf_counter
from pathlib import Path

from networkx import MultiDiGraph

from project.rpq import tensor_based_rpq
from project.ms_bfs_rpq import ms_bfs_based_rpq
import cfpq_data

GRAPHS_DIR = Path(__file__).resolve().parent / "data"
MEASUREMENT_DIR = Path(__file__).resolve().parent / "measurement"


def load_graph(name, folder=GRAPHS_DIR) -> MultiDiGraph:
    folder = Path(folder) / name
    path = folder / f"{name}.csv"

    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        downloaded = cfpq_data.download(name)
        shutil.copy(downloaded, path)

    return cfpq_data.graph_from_csv(path)


def write_measurement(
    name, graph, regex, sources, seed, algorithm, repeat, seconds, pairs
):
    MEASUREMENT_DIR.mkdir(parents=True, exist_ok=True)
    path = MEASUREMENT_DIR / f"{name}.csv"
    is_new = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if is_new:
            writer.writerow(
                [
                    "graph",
                    "nodes",
                    "edges",
                    "regex",
                    "sources",
                    "seed",
                    "algorithm",
                    "repeat",
                    "seconds",
                    "pairs",
                ]
            )

        writer.writerow(
            [
                name,
                graph.number_of_nodes(),
                graph.number_of_edges(),
                regex,
                len(sources),
                seed,
                algorithm,
                repeat,
                f"{seconds:.6f}",
                len(pairs),
            ]
        )


def measure(times, func, regex, graph, starts, finals=None, run=10):
    args = [regex, graph, starts]
    if finals is not None:
        args.append(finals)

    func(*args)
    for _ in range(run):
        started = perf_counter()
        result = func(*args)
        times.append(perf_counter() - started)

    return result


def all_pairs_with_filter(regex, graph, starts, finals):
    all_nodes = set(graph.nodes)
    all_pairs = tensor_based_rpq(regex, graph, all_nodes, finals)
    return {(u, v) for u, v in all_pairs if u in starts}


def print_times(name, times):
    print(name)
    for i, t in enumerate(times, start=1):
        print(f"Прогон №{i}: {t:.3f} с", end="\t")
    print(f"\nСреднее время: {sum(times) / len(times):.3f} с")


def main():
    name = "pmd"
    seed = 42
    regex = "assign alloc"
    counts = [1, 16, 128, 1024]

    graph = load_graph(name)
    finals = set(graph.nodes)

    algorithms = {
        "MS-BFS": ms_bfs_based_rpq,
        "Tensor": tensor_based_rpq,
    }

    for count in counts:
        starts = cfpq_data.generate_multiple_source(graph, count, seed=seed)
        results = {}

        for algorithm, func in algorithms.items():
            times = []
            results[algorithm] = measure(times, func, regex, graph, starts, finals, 5)

            for repeat, seconds in enumerate(times, start=1):
                write_measurement(
                    name,
                    graph,
                    regex,
                    starts,
                    seed,
                    algorithm,
                    repeat,
                    seconds,
                    results[algorithm],
                )

            print_times(algorithm, times)

        assert results["MS-BFS"] == results["Tensor"], (
            f"Ответы различаются при {count} стартах"
        )
        print(f"Стартов: {count}, найдено пар: {len(results['MS-BFS'])}\n")


if __name__ == "__main__":
    main()
