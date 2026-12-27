import unittest

import torch

from layers.hyp_layers import HypAgg
from manifolds import Hyperboloid, PoincareBall


class LocalAggregationTest(unittest.TestCase):
    def setUp(self):
        self.c = torch.tensor([0.7], dtype=torch.float64)
        self.v = torch.tensor([[0., 0.1, 0.2], [0., -0.2, 0.05], [0., 0.3, -0.1]],
                              dtype=torch.float64)

    def layer(self, manifold):
        return HypAgg(manifold, self.c, 3, 0., True, True).double()

    def test_single_neighbor(self):
        # sigmoid(0) * 2 gives each selected neighbor unit weight.
        adj = torch.tensor([[0., 2., 0.], [0., 0., 2.], [2., 0., 0.]], dtype=torch.float64)
        for manifold in (PoincareBall(), Hyperboloid()):
            layer = self.layer(manifold)
            with torch.no_grad():
                layer.att.linear.weight.zero_()
                layer.att.linear.bias.zero_()
            x = manifold.expmap0(self.v, self.c)
            for matrix in (adj, adj.to_sparse()):
                with self.subTest(manifold=manifold.name, sparse=matrix.is_sparse):
                    result = layer(x, matrix)
                    self.assertTrue(torch.allclose(result, x[[1, 2, 0]], atol=1e-8, rtol=1e-7))

    def test_weighted_sparse_matches_dense(self):
        # The first two entries represent the same edge. Node 2 has no neighbors.
        indices = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 2]])
        values = torch.tensor([0.2, 0.5, 0.6, 0.4], dtype=torch.float64)
        adj = torch.sparse_coo_tensor(indices, values, (3, 3))
        for manifold in (PoincareBall(), Hyperboloid()):
            layer = self.layer(manifold)
            x = manifold.expmap0(self.v, self.c).requires_grad_()
            dense = layer(x, adj.to_dense())
            sparse = layer(x, adj)
            self.assertTrue(torch.allclose(sparse, dense, atol=1e-9, rtol=1e-7))
            self.assertTrue(torch.allclose(sparse[2], x[2], atol=1e-9, rtol=1e-7))
            inputs = (x, layer.att.linear.weight, layer.att.linear.bias)
            grads = [torch.autograd.grad(out.sum(), inputs) for out in (dense, sparse)]
            for a, b in zip(*grads):
                self.assertTrue(torch.allclose(a, b, atol=1e-8, rtol=1e-6))
