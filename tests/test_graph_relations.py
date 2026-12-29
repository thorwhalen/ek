"""Every relation of a typed graph counts, and an edge to nowhere is a mistake, not a crash."""

import itertools

import pytest

from ek.base import EdgeType, GraphGrammar
from ek.facade import evaluate
from ek.metrics.graphs import TypedEdge, TypedGraph, TypedGraphMetric, TypedNode

pytest.importorskip("networkx")

NODES = [TypedNode("a", "person", {"name": "Ada"}), TypedNode("b", "firm", {"name": "Acme"})]
WEIGHTS = {"founded": 5.0, "works_at": 3.0, "owns": 2.0}
GRAMMAR = GraphGrammar(
    edge_types={t: EdgeType(t, "person", "firm", importance=w) for t, w in WEIGHTS.items()}
)


def _graph(*types, nodes=NODES):
    return TypedGraph(nodes, [TypedEdge("a", "b", t) for t in types])


def _distance(pred, gold, **kwargs):
    return TypedGraphMetric(grammar=GRAMMAR, **kwargs)(pred, gold).detail["raw_distance"]


@pytest.mark.parametrize(
    "pred, gold, expected",
    [
        (["founded", "works_at"], ["founded", "works_at"], 0.0),
        (["works_at", "founded"], ["founded", "works_at"], 0.0),  # order is no matter
        (["works_at"], ["founded", "works_at"], 5.0),  # one relation missed
        (["founded", "works_at"], ["works_at"], 5.0),  # one made up
        (["owns", "works_at"], ["founded", "works_at"], 5.0),  # one mislabelled
        (["founded"], ["works_at", "owns"], 7.0),  # relabel one, miss the other
        (["owns", "owns"], ["owns"], 0.0),  # a relation stated twice is one relation
    ],
)
def test_each_relation_between_two_nodes_counts(pred, gold, expected):
    assert _distance(_graph(*pred), _graph(*gold)) == expected


@pytest.mark.parametrize("nodes", [NODES[:1], NODES])
@pytest.mark.parametrize(
    "pred, gold, expected",
    [
        (["owns"], ["owns"], 0.0),
        (["owns"], ["founded"], 5.0),
        ([], ["owns"], 2.0),
        (["owns", "works_at"], ["works_at"], 2.0),
    ],
)
def test_a_relation_of_a_node_to_itself_counts(pred, gold, expected, nodes):
    pred, gold = (
        TypedGraph(nodes, [TypedEdge("a", "a", t) for t in types])
        for types in (pred, gold)
    )
    assert _distance(pred, gold) == expected
    assert _distance(gold, pred) == expected


def test_a_retyped_node_keeps_its_relation_to_itself():
    loop = [TypedEdge("a", "a", "owns")]
    person, firm = (TypedGraph([TypedNode("a", t)], loop) for t in ("person", "firm"))
    assert _distance(person, firm) == 2.0  # a node out and one in; the relation stays


def test_missing_every_relation_and_node_is_the_maximum():
    score = TypedGraphMetric(grammar=GRAMMAR)(TypedGraph(), _graph("founded", "owns"))
    assert score.value == 1.0
    assert score.detail["raw_distance"] == 4.0 + 7.0  # two nodes and names, two relations


def test_relabel_cost_is_the_cheapest_pairing():
    from ek.metrics.graphs import _relabel_cost

    costs = [0.5, 1.0, 2.0, 5.0]
    lists = [c for n in range(4) for c in itertools.product(costs, repeat=n)]
    for a, b in itertools.product(lists, repeat=2):
        short, long = sorted((list(a), list(b)), key=len)
        padded = short + [0.0] * (len(long) - len(short))
        best = min(
            sum(map(max, padded, order)) for order in itertools.permutations(long)
        )
        assert _relabel_cost(a, b) == best


def test_a_predicted_edge_to_an_undeclared_node_scores_as_a_mistake():
    dangling = TypedGraph(NODES, [TypedEdge("a", "b", "owns"), TypedEdge("a", "zz", "owns")])
    # one untyped node (1.0) and one edge (2.0) too many
    assert _distance(dangling, _graph("owns")) == 3.0
    report = evaluate(
        [(dangling, _graph("owns")), (_graph("owns"), _graph("owns"))], metric="graph"
    )
    assert report.n == 2 and report.scores[1].value == 0.0 < report.aggregate


def test_an_undeclared_node_never_matches_an_untyped_one():
    gold = TypedGraph([TypedNode("a", ""), TypedNode("b", "")], [TypedEdge("a", "b")])
    undeclared = TypedGraph((), gold.edges)
    assert TypedGraphMetric()(gold, gold).value == 0.0
    assert TypedGraphMetric()(undeclared, gold).value > 0.5


def test_a_weights_callable_is_not_asked_about_an_undeclared_node():
    table = {"person": 1.0, "firm": 1.0, "owns": 2.0, "name": 1.0}
    metric = TypedGraphMetric(weights=lambda g, ref: table[ref.field or ref.name])
    dangling = TypedGraph(NODES, [TypedEdge("a", "b", "owns"), TypedEdge("a", "z", "owns")])
    assert metric(dangling, _graph("owns")).detail["raw_distance"] == 3.0


def test_a_gold_edge_to_an_undeclared_node_is_refused_by_name():
    gold = TypedGraph(NODES, [TypedEdge("a", "zz", "owns")])
    with pytest.raises(ValueError, match="gold graph.*'zz'"):
        TypedGraphMetric()(_graph("owns"), gold)


def test_to_networkx_keeps_every_type():
    g = _graph("founded", "works_at").to_networkx()
    assert g.edges["a", "b"]["types"] == ("founded", "works_at")
    assert g.edges["a", "b"]["type"] == "works_at"
