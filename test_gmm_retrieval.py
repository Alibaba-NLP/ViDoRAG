import unittest
from types import SimpleNamespace

from search_engine import gmm


class GmmRetrievalTest(unittest.TestCase):
    def test_sparse_inputs_do_not_require_two_clusters(self):
        self.assertEqual(gmm([]), [])
        node = SimpleNamespace(score=0.8)
        self.assertEqual(gmm([node]), [node])
        self.assertIsNone(node.score)

    def test_padding_to_five_does_not_exceed_a_smaller_topk(self):
        nodes = [SimpleNamespace(score=s) for s in (0.99, 0.12, 0.11, 0.10)]
        result = gmm(nodes, input_length=4, max_valid_length=2, min_valid_length=5)
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], nodes[0])
        self.assertIs(result[1], nodes[1])
        self.assertEqual(nodes[2].score, 0.11)
