import shutil
from time import perf_counter
from pathlib import Path

from networkx import MultiDiGraph

from project.rpq import tensor_based_rpq
from project.ms_bfs_rpq import ms_bfs_based_rpq
import cfpq_data

GRAPHS_DIR = Path(__file__).resolve().parent / "data"

def load_graph(name, folder=GRAPHS_DIR) -> MultiDiGraph:
    folder = Path(folder) / name
    path = folder / f"{name}.csv"

    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        downloaded = cfpq_data.download(name)
        shutil.copy(downloaded, path)

    return cfpq_data.graph_from_csv(path)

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
        print(f"Прогон №{i}: {t:.3f} с", end='\t')
    print(f"\nСреднее время: {sum(times) / len(times):.3f} с")


def main():
    graph = load_graph("pmd")

    # start = cfpq_data.generate_multiple_source(graph, 128, seed=42)
    finals = set(graph.nodes)
    regex = "assign alloc"

    bfs_times = []
    tensor_times = []
    counts = [1, 16, 128, 1024]

    for i, count in enumerate(counts):
        starts = cfpq_data.generate_multiple_source(
            graph, count, seed=42
        )

        bfs_times.append([])
        tensor_times.append([])

        bfs_result = measure(bfs_times[i], ms_bfs_based_rpq, regex, graph, starts, finals, 5)

        tensor_result = measure(
            tensor_times[i], tensor_based_rpq, regex, graph, starts, finals, 5
        )

        assert tensor_result == bfs_result, (
            f"Ответы различаются при {count} стартах"
        )
        print(f"Стартов: {count}, найдено пар: {len(bfs_result)}")
        # print(f"\nКоличество стартов: {count}")
        print_times("MS-BFS", bfs_times[i])
        print_times("Tensor", tensor_times[i])

    print(f"Запрос: {regex}")
    print(f"Найдено пар: {len(bfs_result)}")

    # for i, count in enumerate(counts):
    #     print(f"\nКоличество стартов: {count}")
    #     print_times("MS-BFS", bfs_times[i])
    #     print_times("Все пары + отбор:", tensor_times[i])


if __name__ == "__main__":
    main()
