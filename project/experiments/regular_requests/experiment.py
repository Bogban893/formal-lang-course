import shutil
import csv
from time import perf_counter
from pathlib import Path

from networkx import MultiDiGraph

from project.rpq import tensor_based_rpq, prepare_graph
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
    name,
    graph,
    regex,
    sources,
    seed,
    algorithm,
    repeat,
    seconds,
    pairs,
    matrix_format="csr",
    front_format=None,
    output_dir=MEASUREMENT_DIR,
    backend="scipy",
    threads=1,
    prepared=False,
    preparation_seconds=0.0,
    edge_count=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}_formats.csv"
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
                    "matrix_format",
                    "front_format",
                    "repeat",
                    "seconds",
                    "pairs",
                    "backend",
                    "threads",
                    "prepared",
                    "preparation_seconds",
                ]
            )

        writer.writerow(
            [
                name,
                graph.number_of_nodes(),
                graph.number_of_edges() if edge_count is None else edge_count,
                regex,
                len(sources),
                seed,
                algorithm,
                matrix_format,
                front_format,
                repeat,
                f"{seconds:.6f}",
                len(pairs),
                backend,
                threads,
                prepared,
                f"{preparation_seconds:.6f}",
            ]
        )


def measure(times, func, regex, graph, starts, finals=None, run=10, **kwargs):
    args = [regex, graph, starts]
    if finals is not None:
        args.append(finals)

    func(*args, **kwargs)
    result = None
    for _ in range(run):
        result = None
        started = perf_counter()
        result = func(*args, **kwargs)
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


def run_experiment(
    graph_name,
    queries,
    source_counts,
    seeds=(42,),
    repeats=40,
    output_dir=MEASUREMENT_DIR,
    backend="scipy",
    threads=4,
    prepared=False,
):
    if backend not in ("scipy", "graphblas"):
        raise ValueError("backend должен быть 'scipy' или 'graphblas'")
    if threads < 1:
        raise ValueError("threads должно быть положительным")
    bfs, tensor = ms_bfs_based_rpq, tensor_based_rpq
    if backend == "graphblas":
        from project.graphblas_rpq import ms_bfs_based_rpq as bfs
        from project.graphblas_rpq import tensor_based_rpq as tensor

    path = Path(output_dir) / f"{graph_name}_formats.csv"
    if path.exists():
        raise FileExistsError(f"{path} уже существует. Выберите новый output_dir.")

    graph = load_graph(graph_name)
    edge_count = graph.number_of_edges()
    started = perf_counter()
    data = prepare_graph(graph) if prepared else graph
    preparation_seconds = perf_counter() - started if prepared else 0.0
    if prepared:
        print(f"Общая подготовка графа: {preparation_seconds:.3f} с", flush=True)
    finals = set()  # По соглашению пустое множество означает все вершины.
    prefix = f"GB{threads}/" if backend == "graphblas" else ""
    common = {"threads": threads} if backend == "graphblas" else {}
    variants = [
        (
            prefix + f"MS-BFS/{m}/{f}",
            bfs,
            {"matrix_format": m, "front_format": f, **common},
        )
        for m in ("csr", "csc")
        for f in ("csr", "csc")
    ] + [
        (prefix + f"Tensor/{m}", tensor, {"matrix_format": m, **common})
        for m in ("csr", "csc")
    ]

    for seed in seeds:
        for count in source_counts:
            starts = cfpq_data.generate_multiple_source(graph, count, seed=seed)
            for regex in queries:
                reference = None
                print(
                    f"Граф: {graph_name}; запрос: {regex}; стартов: {count}; seed: {seed}"
                )
                for algorithm, func, params in variants:
                    print(f"Замер: {algorithm}", flush=True)
                    times = []
                    result = measure(
                        times,
                        func,
                        regex,
                        data,
                        starts,
                        finals,
                        repeats,
                        **params,
                    )
                    if reference is None:
                        reference = result
                    if result != reference:
                        raise AssertionError(
                            f"Ответы различаются: {graph_name}, {regex}, "
                            f"{count} стартов, seed={seed}, {algorithm}"
                        )
                    for repeat, seconds in enumerate(times, start=1):
                        write_measurement(
                            graph_name,
                            graph,
                            regex,
                            starts,
                            seed,
                            algorithm,
                            repeat,
                            seconds,
                            result,
                            output_dir=output_dir,
                            matrix_format=params["matrix_format"],
                            front_format=params.get("front_format"),
                            backend=backend,
                            threads=threads if backend == "graphblas" else 1,
                            prepared=prepared,
                            preparation_seconds=preparation_seconds,
                            edge_count=edge_count,
                        )
                    print_times(algorithm, times)
                    del result
                print(f"Найдено пар: {len(reference)}\n")
    return path


def main():
    run_experiment(
        graph_name="pmd",
        queries=["assign alloc"],
        source_counts=[1, 16, 128, 1024],
        seeds=[42],
        repeats=5,
    )


if __name__ == "__main__":
    main()
