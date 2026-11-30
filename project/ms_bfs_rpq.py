import numpy as np
from networkx import MultiDiGraph
from scipy.sparse import csr_matrix, identity, kron

from project.automata import graph_to_nfa, regex_to_dfa
from project.rpq import AdjacencyMatrixFA


def ms_bfs_based_rpq(
    regex: str, graph: MultiDiGraph, start_nodes: set[int], final_nodes: set[int]
) -> set[tuple[int, int]]:
    graph_fa = AdjacencyMatrixFA(graph_to_nfa(graph, start_nodes, final_nodes))
    regex_fa = AdjacencyMatrixFA(regex_to_dfa(regex))
    if (
        not regex_fa.start_states
        or not regex_fa.final_states
        or not graph_fa.start_states
    ):
        return set()

    starts = sorted(graph_fa.start_states)
    regex_start = next(iter(regex_fa.start_states))
    n_regex = regex_fa.num_states
    n_graph = graph_fa.num_states

    front = csr_matrix(
        (
            np.ones(len(starts), dtype=bool),
            (np.arange(len(starts)) * n_regex + regex_start, starts),
        ),
        shape=(len(starts) * n_regex, n_graph),
    )
    visited = front

    steps: list[tuple[csr_matrix, csr_matrix]] = [
        (
            kron(
                identity(len(starts), dtype=bool),
                regex_fa.matrices[symbol].T,
                format="csr",
            ).astype(bool),
            graph_fa.matrices[symbol],
        )
        for symbol in regex_fa.matrices.keys() & graph_fa.matrices.keys()
    ]

    while front.nnz > 0:
        new_front = csr_matrix(front.shape, dtype=bool)
        for regex_step, graph_step in steps:
            new_front = new_front + regex_step @ (front @ graph_step)
        front = new_front > visited
        visited = visited + front

    final_rows = [
        i * n_regex + regex_final
        for i in range(len(starts))
        for regex_final in sorted(regex_fa.final_states)
    ]
    final_columns = sorted(graph_fa.final_states)
    reached = visited[final_rows][:, final_columns].tocoo()
    n_finals = len(regex_fa.final_states)
    start_nodes_by_row = [graph_fa.index_to_state[i].value for i in starts]
    final_nodes_by_column = [graph_fa.index_to_state[i].value for i in final_columns]
    return {
        (start_nodes_by_row[row // n_finals], final_nodes_by_column[column])
        for row, column in zip(reached.row, reached.col)
    }
