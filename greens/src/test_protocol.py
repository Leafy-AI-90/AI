"""Small deterministic checks for the benchmark and image geometry."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from data import WEIGHTS
from evaluate import counts, intervals, measures
from model import Pyramid, encoder, features, turn


class TestProtocol(unittest.TestCase):
    def test_area(self):
        t = torch.tensor([True, True, True, True, False])
        p = torch.tensor([True, False, True, False, True])
        self.assertEqual(counts(p,t), (2,1,2))
        np.testing.assert_allclose(measures(counts(p,t)), [2/5,4/7,2/3,1/2])
        np.testing.assert_array_equal(measures([0,0,30]), [0]*4)

    def test_bootstrap(self):
        np.testing.assert_allclose(intervals([[4,2,1]]*6),
                                   np.tile(measures([4,2,1])[:,None], (1,3)))
        a = intervals([[1,0,0],[100,100,0]])
        self.assertAlmostEqual(a[0,0],101/201)
        np.testing.assert_allclose(a[0,1:], [.5,1])

    def test_geometry(self):
        y = torch.zeros((2,1,256,256))
        y[0,0,73,53] = 1
        y[1,0,28,30] = 1
        x = y.repeat(1,3,1,1)
        for i in (0,5,2,7):
            torch.testing.assert_close(turn(x,i)[:,0],turn(y,i)[:,0])

    def test_freeze_and_shape(self):
        torch.manual_seed(0)
        enc = encoder(WEIGHTS)
        net = Pyramid()
        f = features(enc, torch.rand((2,3,256,256)))
        self.assertEqual([v.shape[1] for v in f], [19,24,40,112,160])
        output = net(f)
        self.assertEqual(output.shape, (2,1,256,256))
        F.binary_cross_entropy_with_logits(output, torch.ones_like(output)).backward()
        self.assertTrue(all(v.grad is None and not v.requires_grad for v in enc.parameters()))
        self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
