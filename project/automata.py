from networkx import MultiDiGraph
from pyformlang.finite_automaton import (
    DeterministicFiniteAutomaton,
    NondeterministicFiniteAutomaton,
    State,
    Symbol,
)
from pyformlang.regular_expression import Regex


def regex_to_dfa(regex: str) -> DeterministicFiniteAutomaton:
    e_nfa = Regex(regex).to_epsilon_nfa()
    dfa = e_nfa.to_deterministic()
    return dfa.minimize()


def graph_to_nfa(
    graph: MultiDiGraph, start_states: set[int], final_states: set[int]
) -> NondeterministicFiniteAutomaton:
    nfa = NondeterministicFiniteAutomaton()

    states = {node: State(node) for node in graph.nodes}
    symbols = {}
    nfa.states.update(states.values())

    for u, v, data in graph.edges(data=True):
        label = data.get("label")
        if label is not None:
            if label not in symbols:
                symbols[label] = Symbol(label)
            nfa.add_transition(states[u], symbols[label], states[v])

    actual_start = start_states if start_states else graph.nodes()
    for node in actual_start:
        nfa.add_start_state(states[node] if node in states else State(node))

    actual_final = final_states if final_states else graph.nodes()
    for node in actual_final:
        nfa.add_final_state(states[node] if node in states else State(node))

    return nfa
