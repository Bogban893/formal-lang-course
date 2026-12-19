import graphblas as gb
import numpy as np

from project.automata import regex_to_dfa
from project.rpq import AdjacencyMatrixFA, _extract_pairs, _prepare_graph


def _format(matrix, matrix_format):
    matrix.ss.config["format"] = "by_row" if matrix_format == "csr" else "by_col"
    matrix.ss.config["sparsity_control"] = "sparse"
    return matrix


def _empty(nrows, ncols, matrix_format):
    return _format(gb.Matrix(bool, nrows, ncols), matrix_format)


def _new(expression, matrix_format, **options):
    result = _empty(expression.nrows, expression.ncols, matrix_format)
    result(**options) << expression
    return result


def _identity(size, matrix_format):
    return _format(gb.Vector.from_scalar(True, size).diag(), matrix_format)


def _prepare(regex, graph, start_nodes, final_nodes, matrix_format):
    if matrix_format not in ("csr", "csc"):
        raise ValueError("matrix_format должен быть 'csr' или 'csc'")
    automaton = AdjacencyMatrixFA(regex_to_dfa(regex), matrix_format)
    nodes, matrices, starts, finals = _prepare_graph(
        graph, start_nodes, final_nodes, automaton.matrices, matrix_format
    )
    graph_matrices = {
        symbol: _format(gb.io.from_scipy_sparse(matrix), matrix_format)
        for symbol, matrix in matrices.items()
    }
    regex_matrices = {
        symbol: _format(gb.io.from_scipy_sparse(matrix), matrix_format)
        for symbol, matrix in automaton.matrices.items()
    }
    return automaton, nodes, graph_matrices, regex_matrices, starts, finals


def tensor_based_rpq(
    regex, graph, start_nodes, final_nodes, matrix_format="csr", threads=4
):
    with gb.ss.Context(nthreads=threads):
        automaton, nodes, matrices, regex_matrices, starts, finals = _prepare(
            regex, graph, start_nodes, final_nodes, matrix_format
        )
        if not len(starts) or not finals.any() or not automaton.start_states:
            return set()

        n_regex = automaton.num_states
        closure = _identity(len(nodes) * n_regex, matrix_format)
        for symbol, matrix in matrices.items():
            closure(accum=gb.binary.lor) << matrix.kronecker(
                regex_matrices[symbol], gb.binary.land
            )
        while True:
            added = _empty(closure.nrows, closure.ncols, matrix_format)
            added(~closure.S) << closure.mxm(closure, gb.semiring.lor_land)
            added.wait()
            if not added.nvals:
                break
            closure(accum=gb.binary.lor) << added

        regex_starts = sorted(automaton.start_states)
        product_starts = (starts[:, None] * n_regex + regex_starts).ravel()
        reached = _new(closure[product_starts, :], matrix_format)
        rows, columns, _ = reached.to_coo(values=False)
        rows = rows.astype(np.intp, copy=False)
        targets = columns // n_regex
        accepting = np.zeros(n_regex, dtype=bool)
        accepting[list(automaton.final_states)] = True
        selected = accepting[columns % n_regex] & finals[targets]
        return _extract_pairs(
            nodes, starts, rows[selected], targets[selected], len(regex_starts)
        )


def ms_bfs_based_rpq(
    regex,
    graph,
    start_nodes,
    final_nodes,
    matrix_format="csr",
    front_format="csr",
    threads=4,
):
    if front_format not in ("csr", "csc"):
        raise ValueError("front_format должен быть 'csr' или 'csc'")
    with gb.ss.Context(nthreads=threads):
        automaton, nodes, matrices, regex_matrices, starts, finals = _prepare(
            regex, graph, start_nodes, final_nodes, matrix_format
        )
        if (
            not len(starts)
            or not finals.any()
            or not automaton.start_states
            or not automaton.final_states
        ):
            return set()

        n_regex = automaton.num_states
        front = _format(
            gb.Matrix.from_coo(
                np.arange(len(starts)) * n_regex + next(iter(automaton.start_states)),
                starts,
                True,
                nrows=len(starts) * n_regex,
                ncols=len(nodes),
            ),
            front_format,
        )
        visited = _format(front.dup(), front_format)
        identity = _identity(len(starts), matrix_format)
        steps = [
            (
                _new(
                    identity.kronecker(regex_matrices[symbol].T, gb.binary.land),
                    matrix_format,
                ),
                matrix,
            )
            for symbol, matrix in matrices.items()
        ]
        while front.nvals:
            next_front = _empty(front.nrows, front.ncols, front_format)
            for regex_step, graph_step in steps:
                advanced = _new(
                    front.mxm(graph_step, gb.semiring.lor_land),
                    front_format,
                    axb_method="saxpy",
                )
                next_front(
                    ~visited.S, accum=gb.binary.lor, axb_method="saxpy"
                ) << regex_step.mxm(advanced, gb.semiring.lor_land)
            front = next_front
            visited(accum=gb.binary.lor) << front
        visited.wait()

        final_rows = [
            i * n_regex + state
            for i in range(len(starts))
            for state in sorted(automaton.final_states)
        ]
        reached = _new(visited[final_rows, :], front_format)
        rows, targets, _ = reached.to_coo(values=False)
        rows = rows.astype(np.intp, copy=False)
        selected = finals[targets]
        return _extract_pairs(
            nodes,
            starts,
            rows[selected],
            targets[selected],
            len(automaton.final_states),
        )
