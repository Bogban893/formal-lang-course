from itertools import product
import random
from time import perf_counter

import networkx as nx
import pytest

from project.rpq import prepare_graph
from tests.test_rpq_formats import reference_rpq

gb = pytest.importorskip("graphblas")
graphblas_rpq = pytest.importorskip("project.graphblas_rpq")


@pytest.mark.parametrize(
    "matrix_format,front_format", product(["csr", "csc"], repeat=2)
)
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("regex", ["$", "a b*", "(a|b)*", "a|a b", "missing"])
def test_graphblas_matches_independent_search(
    matrix_format, front_format, threads, regex
):
    rng = random.Random(42)
    graph = nx.MultiDiGraph()
    nodes = [(i, i + 1) for i in range(12)]
    graph.add_nodes_from(reversed(nodes))
    for _ in range(40):
        graph.add_edge(
            rng.choice(nodes[:-1]),
            rng.choice(nodes[:-1]),
            label=rng.choice(["a", "b", "irrelevant", None]),
        )
    graph.add_edge(nodes[0], nodes[1], label="a")
    graph.add_edge(nodes[0], nodes[1], label="a")
    for starts, finals in [(set(), set()), (set(nodes[:4]), set(nodes[3:]))]:
        expected = reference_rpq(regex, graph, starts, finals)
        for data in (graph, prepare_graph(graph)):
            assert (
                graphblas_rpq.tensor_based_rpq(
                    regex, data, starts, finals, matrix_format, threads
                )
                == expected
            )
            assert (
                graphblas_rpq.ms_bfs_based_rpq(
                    regex, data, starts, finals, matrix_format, front_format, threads
                )
                == expected
            )


@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
def test_graphblas_empty_and_outside_vertices(matrix_format):
    graph = nx.MultiDiGraph()
    for function in (graphblas_rpq.tensor_based_rpq, graphblas_rpq.ms_bfs_based_rpq):
        assert function("a*", graph, set(), set(), matrix_format) == set()
        assert function("$", graph, {999}, {999}, matrix_format) == {(999, 999)}
        assert function("a", graph, {999}, {30}, matrix_format) == set()
        with pytest.raises(ValueError):
            function("a", graph, set(), set(), "coo")
    with pytest.raises(ValueError):
        graphblas_rpq.ms_bfs_based_rpq("a", graph, set(), set(), front_format="coo")


@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
def test_graphblas_storage_is_fixed(matrix_format):
    matrix = graphblas_rpq._identity(20, matrix_format)
    assert matrix.ss.format == matrix_format
    result = graphblas_rpq._new(matrix.mxm(matrix, gb.semiring.lor_land), matrix_format)
    result.wait()
    assert result.ss.format == matrix_format
    assert result.ss.config["sparsity_control"] == {"sparse"}


@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
@pytest.mark.parametrize("algorithm", ["tensor_based_rpq", "ms_bfs_based_rpq"])
def test_profile_preserves_answers_and_counts_reachability(algorithm, matrix_format):
    graph = nx.MultiDiGraph()
    graph.add_edge(10, 20, label="a")
    graph.add_edge(20, 30, label="a")
    stages = {}
    started = perf_counter()
    answer = getattr(graphblas_rpq, algorithm)(
        "a*", prepare_graph(graph), {10}, set(), matrix_format, profile=stages
    )
    elapsed = perf_counter() - started
    assert answer == reference_rpq("a*", graph, {10}, set())
    timings = [
        stages[f"{stage}_seconds"] for stage in ("prepare", "compute", "extract")
    ]
    assert all(seconds >= 0 for seconds in timings)
    assert sum(timings) <= elapsed
    # Full closure has three reflexive and three nonempty paths; BFS visits only 10's row.
    assert stages["reachability_nvals"] == (6 if algorithm == "tensor_based_rpq" else 3)
    assert stages["mxm_calls"] > 0
