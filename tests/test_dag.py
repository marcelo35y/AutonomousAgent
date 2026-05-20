"""Tests for DAG (Directed Acyclic Graph) engine."""
import pytest

from src.core.dag import DAG, DAGNode, DAGValidationError


def test_dag_add_node():
    dag = DAG()
    node = dag.add_node("a", name="Node A")
    assert node.id == "a"
    assert "a" in dag
    assert len(dag) == 1


def test_dag_add_edge():
    dag = DAG()
    dag.add_node("a")
    dag.add_node("b")
    dag.add_edge("a", "b")
    assert "a" in dag.nodes["b"].dependencies
    assert "b" in dag.nodes["a"].dependents


def test_dag_no_cycle():
    dag = DAG()
    dag.add_node("a")
    dag.add_node("b")
    dag.add_node("c")
    dag.add_edge("a", "b")
    dag.add_edge("b", "c")
    assert not dag.has_cycle()


def test_dag_topological_sort():
    dag = DAG()
    dag.add_node("a")
    dag.add_node("b")
    dag.add_node("c")
    dag.add_edge("a", "b")
    dag.add_edge("a", "c")
    order = dag.topological_sort()
    assert order.index("a") < order.index("b")
    assert order.index("a") < order.index("c")


def test_dag_roots_and_leaves():
    dag = DAG()
    dag.add_node("a")
    dag.add_node("b")
    dag.add_node("c")
    dag.add_edge("a", "b")
    dag.add_edge("b", "c")
    assert dag.get_roots() == ["a"]
    assert dag.get_leaves() == ["c"]


def test_dag_execution_layers():
    dag = DAG()
    dag.add_node("a")
    dag.add_node("b")
    dag.add_node("c")
    dag.add_node("d")
    dag.add_edge("a", "b")
    dag.add_edge("a", "c")
    dag.add_edge("b", "d")
    dag.add_edge("c", "d")
    layers = dag.get_execution_layers()
    assert len(layers) == 3
    assert layers[0] == ["a"]
    assert set(layers[1]) == {"b", "c"}
    assert layers[2] == ["d"]


def test_dag_get_ready_nodes():
    dag = DAG()
    dag.add_node("a")
    dag.add_node("b")
    dag.add_node("c")
    dag.add_edge("a", "b")
    ready = dag.get_ready_nodes(completed=set())
    assert "a" in ready
    assert "b" not in ready

    ready = dag.get_ready_nodes(completed={"a"})
    assert "b" in ready


def test_dag_validate():
    dag = DAG()
    dag.add_node("a")
    dag.add_node("b")
    dag.add_edge("a", "b")
    issues = dag.validate()
    assert len(issues) == 0


def test_dag_critical_path():
    dag = DAG()
    dag.add_node("a")
    dag.add_node("b")
    dag.add_node("c")
    dag.add_edge("a", "b")
    dag.add_edge("a", "c")
    durations = {"a": 5.0, "b": 10.0, "c": 3.0}
    path = dag.compute_critical_path(durations)
    assert "b" in path


def test_dag_duplicate_node_raises():
    dag = DAG()
    dag.add_node("a")
    with pytest.raises(ValueError):
        dag.add_node("a")


def test_dag_edge_missing_node_raises():
    dag = DAG()
    dag.add_node("a")
    with pytest.raises(ValueError):
        dag.add_edge("a", "nonexistent")
