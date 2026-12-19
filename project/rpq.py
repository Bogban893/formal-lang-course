from dataclasses import dataclass
from itertools import chain, product
from typing import Iterable

import numpy as np
from networkx import MultiDiGraph
from pyformlang.finite_automaton import NondeterministicFiniteAutomaton, State, Symbol
from scipy.sparse import csc_matrix, csr_matrix, identity, kron, lil_matrix, spmatrix

from project.automata import regex_to_dfa


@dataclass
class PreparedGraph:
    nodes: list
    indices: dict
    coordinates: dict

    def __iter__(self):
        return iter(self.nodes)

    def __len__(self):
        return len(self.nodes)


def prepare_graph(graph):
    nodes = list(graph)
    indices = {node: i for i, node in enumerate(nodes)}
    coordinates = {}
    for source, target, label in graph.edges(data="label"):
        rows, columns = coordinates.setdefault(label, ([], []))
        rows.append(indices[source])
        columns.append(indices[target])
    coordinates = {
        label: (np.asarray(rows, dtype=np.intp), np.asarray(columns, dtype=np.intp))
        for label, (rows, columns) in coordinates.items()
    }
    return PreparedGraph(nodes, indices, coordinates)


def _prepare_graph(graph, start_nodes, final_nodes, symbols, matrix_format):
    prepared = isinstance(graph, PreparedGraph)
    nodes = graph.nodes if prepared else list(graph)
    indices = graph.indices if prepared else {node: i for i, node in enumerate(nodes)}
    for node in chain(start_nodes or (), final_nodes or ()):
        if node not in indices:
            if prepared and nodes is graph.nodes:
                nodes, indices = nodes.copy(), indices.copy()
            indices[node] = len(nodes)
            nodes.append(node)

    starts = np.fromiter(
        (indices[node] for node in (start_nodes or graph)), dtype=np.intp
    )
    if not final_nodes:
        finals = np.zeros(len(nodes), dtype=bool)
        finals[: len(graph)] = True
    elif len(nodes) == len(graph) and len(final_nodes) == len(nodes):
        finals = np.ones(len(nodes), dtype=bool)
    else:
        finals = np.zeros(len(nodes), dtype=bool)
        final_indices = np.fromiter(
            (indices[node] for node in final_nodes), dtype=np.intp
        )
        finals[final_indices] = True

    labels = {symbol.value: symbol for symbol in symbols}
    if prepared:
        coordinates = {
            label: graph.coordinates[label]
            for label in labels
            if label in graph.coordinates
        }
    else:
        coordinates = {label: ([], []) for label in labels}
        for source, target, label in graph.edges(data="label"):
            positions = coordinates.get(label)
            if positions is not None:
                rows, columns = positions
                rows.append(indices[source])
                columns.append(indices[target])
    matrix_type = csr_matrix if matrix_format == "csr" else csc_matrix
    matrices = {
        labels[label]: matrix_type(
            (np.ones(len(rows), dtype=bool), (rows, columns)),
            shape=(len(nodes), len(nodes)),
        )
        for label, (rows, columns) in coordinates.items()
        if len(rows)
    }
    return nodes, matrices, starts, finals


def _extract_pairs(nodes, starts, rows, targets, rows_per_source):
    if len(rows) < len(nodes):
        return {
            (nodes[starts[row // rows_per_source]], nodes[target])
            for row, target in zip(rows, targets)
        }
    values = np.fromiter(nodes, dtype=object, count=len(nodes))
    sources = values[starts[rows // rows_per_source]]
    destinations = values[targets]
    return set(zip(sources, destinations))


class AdjacencyMatrixFA:
    def __init__(
        self,
        automaton: NondeterministicFiniteAutomaton | None = None,
        matrix_format: str = "csr",
    ):
        if matrix_format not in ("csr", "csc"):
            raise ValueError("matrix_format должен быть 'csr' или 'csc'")
        self.matrix_format = matrix_format
        self.matrices: dict[Symbol, spmatrix] = {}
        self.index_to_state: dict[int, State] = {}
        self.state_to_index: dict[State, int] = {}
        self.start_states: set[int] = set()
        self.final_states: set[int] = set()
        self.num_states: int = 0

        if automaton is None:
            return

        self.index_to_state = dict(enumerate(automaton.states))
        self.state_to_index = {st: i for i, st in self.index_to_state.items()}
        self.num_states = len(self.index_to_state)
        self.start_states = {self.state_to_index[st] for st in automaton.start_states}
        self.final_states = {self.state_to_index[st] for st in automaton.final_states}

        coordinates: dict[Symbol, tuple[list[int], list[int]]] = {}
        for source, symbol, target in automaton:
            rows, columns = coordinates.setdefault(symbol, ([], []))
            rows.append(self.state_to_index[source])
            columns.append(self.state_to_index[target])

        matrix_type = csr_matrix if matrix_format == "csr" else csc_matrix
        self.matrices = {
            symbol: matrix_type(
                (np.ones(len(rows), dtype=bool), (rows, columns)),
                shape=(self.num_states, self.num_states),
            )
            for symbol, (rows, columns) in coordinates.items()
        }

    def accepts(self, word: Iterable[Symbol]) -> bool:
        current = lil_matrix((1, self.num_states), dtype=bool)
        for i in self.start_states:
            current[0, i] = True
        current = current.asformat(self.matrix_format)

        for symbol in word:
            if not isinstance(symbol, Symbol):
                symbol = Symbol(symbol)
            if symbol not in self.matrices:
                return False
            current = current @ self.matrices[symbol]
            if current.nnz == 0:
                return False

        _, reached = current.nonzero()
        return any(i in self.final_states for i in reached)

    def transitive_closure(self, matrix_format: str | None = None) -> spmatrix:
        matrix_format = self.matrix_format if matrix_format is None else matrix_format
        if matrix_format not in ("csr", "csc"):
            raise ValueError("matrix_format должен быть 'csr' или 'csc'")
        closure = identity(self.num_states, dtype=bool, format=matrix_format)
        for m in self.matrices.values():
            closure = closure + m.asformat(matrix_format)

        while True:
            prev_nnz = closure.nnz
            closure = (closure + closure @ closure).asformat(matrix_format)
            if closure.nnz == prev_nnz:
                return closure

    def is_empty(self) -> bool:
        if not self.start_states or not self.final_states:
            return True
        closure = self.transitive_closure()
        return closure[sorted(self.start_states)][:, sorted(self.final_states)].nnz == 0


def intersect_automata(
    automaton1: AdjacencyMatrixFA,
    automaton2: AdjacencyMatrixFA,
    matrix_format: str | None = None,
) -> AdjacencyMatrixFA:
    n2 = automaton2.num_states
    matrix_format = automaton1.matrix_format if matrix_format is None else matrix_format
    result = AdjacencyMatrixFA(matrix_format=matrix_format)
    result.num_states = automaton1.num_states * n2

    for symbol in automaton1.matrices.keys() & automaton2.matrices.keys():
        result.matrices[symbol] = kron(
            automaton1.matrices[symbol],
            automaton2.matrices[symbol],
            format=matrix_format,
        ).astype(bool)

    for i, j in product(
        automaton1.index_to_state.keys(), automaton2.index_to_state.keys()
    ):
        state = State((automaton1.index_to_state[i], automaton2.index_to_state[j]))
        result.index_to_state[i * n2 + j] = state
        result.state_to_index[state] = i * n2 + j

    result.start_states = {
        i * n2 + j for i, j in product(automaton1.start_states, automaton2.start_states)
    }
    result.final_states = {
        i * n2 + j for i, j in product(automaton1.final_states, automaton2.final_states)
    }
    return result


def tensor_based_rpq(
    regex: str,
    graph: MultiDiGraph,
    start_nodes: set[int],
    final_nodes: set[int],
    matrix_format: str = "csr",
) -> set[tuple[int, int]]:
    regex_fa = AdjacencyMatrixFA(regex_to_dfa(regex), matrix_format=matrix_format)
    nodes, matrices, starts, finals = _prepare_graph(
        graph, start_nodes, final_nodes, regex_fa.matrices, matrix_format
    )
    if not len(starts) or not finals.any() or not regex_fa.start_states:
        return set()

    intersection = AdjacencyMatrixFA(matrix_format=matrix_format)
    n_regex = regex_fa.num_states
    intersection.num_states = len(nodes) * n_regex
    intersection.matrices = {
        symbol: kron(matrix, regex_fa.matrices[symbol], format=matrix_format)
        for symbol, matrix in matrices.items()
    }
    closure = intersection.transitive_closure()

    regex_starts = sorted(regex_fa.start_states)
    product_starts = (starts[:, None] * n_regex + regex_starts).ravel()
    reachable = closure[product_starts].tocoo()
    targets = reachable.col // n_regex
    accepting = np.zeros(n_regex, dtype=bool)
    accepting[list(regex_fa.final_states)] = True
    selected = accepting[reachable.col % n_regex] & finals[targets]
    return _extract_pairs(
        nodes, starts, reachable.row[selected], targets[selected], len(regex_starts)
    )
