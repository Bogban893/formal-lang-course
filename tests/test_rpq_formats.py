from collections import deque
from itertools import product
import random

import networkx as nx
import pytest

from project.automata import regex_to_dfa
from project.ms_bfs_rpq import ms_bfs_based_rpq
from project.rpq import (
    AdjacencyMatrixFA,
    intersect_automata,
    tensor_based_rpq,
    prepare_graph,
)


@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
def test_automaton_format_and_intersection(matrix_format):
    left = AdjacencyMatrixFA(regex_to_dfa("a*"), matrix_format=matrix_format)
    right = AdjacencyMatrixFA(regex_to_dfa("a a*"))
    intersection = intersect_automata(left, right)

    for automaton in (left, intersection):
        assert automaton.matrix_format == matrix_format
        assert all(m.format == matrix_format for m in automaton.matrices.values())
        assert automaton.transitive_closure().format == matrix_format
    assert left.accepts([])
    assert intersection.accepts(["a", "a"])
    assert not intersection.accepts([])
    assert not intersection.is_empty()

    other_format = "csc" if matrix_format == "csr" else "csr"
    assert left.transitive_closure(other_format).format == other_format
    assert left.matrix_format == matrix_format
    assert intersect_automata(left, right, other_format).matrix_format == other_format


def reference_rpq(regex, graph, starts, finals):
    """Обход пар (вершина графа, состояние ДКА) без разреженных матриц."""
    dfa = regex_to_dfa(regex)
    starts = starts or set(graph)
    finals = finals or set(graph)
    result = set()
    for source in starts:
        visited = {(source, state) for state in dfa.start_states}
        queue = deque(visited)
        while queue:
            vertex, state = queue.popleft()
            if vertex in finals and state in dfa.final_states:
                result.add((source, vertex))
            for _, target, label in graph.out_edges(vertex, data="label"):
                if label is None:
                    continue
                for next_state in dfa(state, label):
                    pair = target, next_state
                    if pair not in visited:
                        visited.add(pair)
                        queue.append(pair)
    return result


@pytest.mark.parametrize(
    "matrix_format,front_format", product(["csr", "csc"], repeat=2)
)
@pytest.mark.parametrize("regex", ["$", "a b*", "(a|b)*", "c"])
def test_rpq_formats_match_traversal(matrix_format, front_format, regex):
    graph = nx.MultiDiGraph()
    graph.add_nodes_from([10, 30, 70, 100])
    graph.add_edge(10, 30, label="a")
    graph.add_edge(30, 70, label="b")
    graph.add_edge(70, 70, label="b")
    graph.add_edge(70, 10, label="a")
    starts, finals = {10, 70, 100}, {30, 70, 100}
    expected = reference_rpq(regex, graph, starts, finals)

    assert (
        tensor_based_rpq(regex, graph, starts, finals, matrix_format=matrix_format)
        == expected
    )
    assert (
        ms_bfs_based_rpq(
            regex,
            graph,
            starts,
            finals,
            matrix_format=matrix_format,
            front_format=front_format,
        )
        == expected
    )


@pytest.mark.parametrize(
    "matrix_format,front_format", product(["csr", "csc"], repeat=2)
)
def test_empty_graph_formats(matrix_format, front_format):
    graph = nx.MultiDiGraph()
    assert (
        tensor_based_rpq("a*", graph, set(), set(), matrix_format=matrix_format)
        == set()
    )
    assert (
        ms_bfs_based_rpq(
            "a*",
            graph,
            set(),
            set(),
            matrix_format=matrix_format,
            front_format=front_format,
        )
        == set()
    )


def test_invalid_formats():
    with pytest.raises(ValueError):
        AdjacencyMatrixFA(matrix_format="coo")
    automaton = AdjacencyMatrixFA()
    with pytest.raises(ValueError):
        automaton.transitive_closure("coo")
    with pytest.raises(ValueError):
        intersect_automata(automaton, automaton, "coo")
    for algorithm in (tensor_based_rpq, ms_bfs_based_rpq):
        with pytest.raises(ValueError):
            algorithm("a", nx.MultiDiGraph(), set(), set(), matrix_format="coo")
    with pytest.raises(ValueError):
        ms_bfs_based_rpq("a", nx.MultiDiGraph(), set(), set(), front_format="coo")


@pytest.mark.parametrize(
    "matrix_format,front_format", product(["csr", "csc"], repeat=2)
)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "regex", ["$", "a b*", "(a|b)*", "a|a b", "(a b)*|b a*", "missing"]
)
def test_optimized_queries_against_independent_search(
    matrix_format, front_format, seed, regex
):
    rng = random.Random(seed)
    graph = nx.MultiDiGraph()
    nodes = [101 + i * 7 for i in range(12)]
    graph.add_nodes_from(reversed(nodes))
    for _ in range(35):
        graph.add_edge(
            rng.choice(nodes[:-1]),
            rng.choice(nodes[:-1]),
            label=rng.choice(["a", "b", "irrelevant", None]),
        )
    graph.add_edge(nodes[0], nodes[1], label="a")
    graph.add_edge(nodes[0], nodes[1], label="a")
    starts = set(rng.sample(nodes, 4)) if seed else set()
    finals = set(rng.sample(nodes, 6)) if seed else set()
    expected = reference_rpq(regex, graph, starts, finals)
    assert tensor_based_rpq(regex, graph, starts, finals, matrix_format) == expected
    assert (
        ms_bfs_based_rpq(regex, graph, starts, finals, matrix_format, front_format)
        == expected
    )


@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
def test_explicit_vertices_outside_graph(matrix_format):
    # graph_to_nfa treats these as isolated states; the fast path must agree.
    graph = nx.MultiDiGraph()
    graph.add_edge(10, 30, label="a")
    for algorithm in (tensor_based_rpq, ms_bfs_based_rpq):
        assert algorithm("$", graph, {999}, {999}, matrix_format) == {(999, 999)}
        assert algorithm("a", graph, {999}, {30}, matrix_format) == set()


@pytest.mark.parametrize(
    "matrix_format,front_format", product(["csr", "csc"], repeat=2)
)
def test_large_answer_decoding_keeps_original_node_values(matrix_format, front_format):
    nodes = [(1, 2), (3, 4)]
    graph = nx.MultiDiGraph()
    graph.add_edge(nodes[0], nodes[1], label="a")
    graph.add_edge(nodes[1], nodes[0], label="a")
    expected = set(product(nodes, repeat=2))
    # Multiple accepting states also produce repeated pairs before set deduplication.
    for regex in ("a*", "a|a a"):
        assert (
            tensor_based_rpq(regex, graph, set(nodes), set(nodes), matrix_format)
            == expected
        )
        assert (
            ms_bfs_based_rpq(
                regex, graph, set(nodes), set(nodes), matrix_format, front_format
            )
            == expected
        )


@pytest.mark.parametrize(
    "matrix_format,front_format", product(["csr", "csc"], repeat=2)
)
def test_prepared_graph_matches_networkx_and_is_not_changed(
    matrix_format, front_format
):
    graph = nx.MultiDiGraph()
    graph.add_edge(10, 30, label="a")
    graph.add_edge(30, 70, label="b")
    graph.add_edge(70, 10, label="a")
    graph.add_edge(10, 30, label="a")
    graph.add_edge(10, 30)
    graph.add_node(100)
    prepared = prepare_graph(graph)
    for regex in ("$", "a b*", "(a|b)*", "missing"):
        for starts, finals in ((set(), set()), ({10}, {30, 70}), ({999}, {999})):
            assert tensor_based_rpq(regex, prepared, starts, finals, matrix_format) == (
                tensor_based_rpq(regex, graph, starts, finals, matrix_format)
            )
            assert ms_bfs_based_rpq(
                regex, prepared, starts, finals, matrix_format, front_format
            ) == ms_bfs_based_rpq(
                regex, graph, starts, finals, matrix_format, front_format
            )
    assert prepared.nodes == list(graph)
    assert prepared.indices == {node: i for i, node in enumerate(graph)}
