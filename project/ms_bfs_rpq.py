import numpy as np
from networkx import MultiDiGraph
from scipy.sparse import csc_matrix, csr_matrix, identity, kron, spmatrix

from project.automata import regex_to_dfa
from project.rpq import AdjacencyMatrixFA, _extract_pairs, _prepare_graph


def ms_bfs_based_rpq(
    regex: str,
    graph: MultiDiGraph,
    start_nodes: set[int],
    final_nodes: set[int],
    matrix_format: str = "csr",
    front_format: str = "csr",
) -> set[tuple[int, int]]:
    if matrix_format not in ("csr", "csc") or front_format not in ("csr", "csc"):
        raise ValueError("Формат должен быть 'csr' или 'csc'")

    regex_fa = AdjacencyMatrixFA(regex_to_dfa(regex), matrix_format=matrix_format)
    nodes, matrices, starts, finals = _prepare_graph(
        graph, start_nodes, final_nodes, regex_fa.matrices, matrix_format
    )
    if (
        not regex_fa.start_states
        or not regex_fa.final_states
        or not len(starts)
        or not finals.any()
    ):
        return set()

    regex_start = next(iter(regex_fa.start_states))
    n_regex = regex_fa.num_states
    n_graph = len(nodes)

    front_type = csr_matrix if front_format == "csr" else csc_matrix
    front = front_type(
        (
            np.ones(len(starts), dtype=bool),
            (np.arange(len(starts)) * n_regex + regex_start, starts),
        ),
        shape=(len(starts) * n_regex, n_graph),
    )
    visited = front

    steps: list[tuple[spmatrix, spmatrix]] = [
        (
            kron(
                identity(len(starts), dtype=bool, format=matrix_format),
                regex_fa.matrices[symbol].T,
                format=matrix_format,
            ).astype(bool),
            matrices[symbol],
        )
        for symbol in matrices
    ]

    while front.nnz > 0:
        new_front = front_type(front.shape, dtype=bool)
        for regex_step, graph_step in steps:
            new_front = new_front + regex_step @ (front @ graph_step)
        front = (new_front > visited).asformat(front_format)
        visited = (visited + front).asformat(front_format)

    final_rows = [
        i * n_regex + regex_final
        for i in range(len(starts))
        for regex_final in sorted(regex_fa.final_states)
    ]
    reached = visited[final_rows].tocoo()
    n_finals = len(regex_fa.final_states)
    selected = finals[reached.col]
    return _extract_pairs(
        nodes, starts, reached.row[selected], reached.col[selected], n_finals
    )
