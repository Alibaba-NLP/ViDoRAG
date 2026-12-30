import math

import pytest

from utils.overall_evaluator import hit_rate_at_k, mrr_at_k, ndcg_at_k


@pytest.mark.parametrize("metric, expected", [
    (hit_rate_at_k, 0.5),
    (mrr_at_k, 0.25),
    (ndcg_at_k, 0.5 / math.log2(3)),
])
def test_all_results_cutoff_is_local_to_each_query(metric, expected):
    relevant = [["a"], ["b"]]
    retrieved = [[], ["c", "b"]]
    assert metric(relevant, retrieved, -1) == pytest.approx(expected)
    assert metric(relevant[::-1], retrieved[::-1], -1) == pytest.approx(expected)
    assert metric(relevant, retrieved, 1) == 0
