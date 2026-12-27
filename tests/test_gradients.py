"""
Compares the gradients from backpropagation with gradients computed numerically.

Run from the main project folder: python -m unittest tests.test_gradients
"""
import unittest

import numpy as np

from neural_network import (Activation, Batch_Norm, Linear, Net, ReLU,
                            linear, sigmoid, softmax, tanh)

N_FEATURES, N_OUTPUTS, BATCH = 6, 4, 8

def loss_value(name, output, Y):
    """The loss whose derivative is returned by backward_loss, averaged over the batch."""
    if name == "NLL":
        return -np.sum(Y * np.log(output)) / BATCH
    if name == "MSE":
        return np.sum(np.mean((output - Y) ** 2, axis=0)) / BATCH
    if name == "Hinge":
        return np.sum(np.maximum(np.abs(Y - output) - 0.1, 0)) / BATCH

class TestGradients(unittest.TestCase):
    def check(self, hidden_modules, last_activation, loss):
        X = np.random.randn(N_FEATURES, BATCH)
        Y = np.eye(N_OUTPUTS)[:, np.random.randint(N_OUTPUTS, size=BATCH)]
        net = Net([Linear(N_FEATURES, 5)] + hidden_modules + [Linear(5, N_OUTPUTS), Activation(last_activation)],
                  loss, metrics=[], plot=False, lr_rate=0.001)
        net.k = BATCH
        net.optimizer.step = lambda: None  #Only the gradients are needed, without updating the weights
        net.forward_pass(X)
        net.backward_pass(Y)

        h = 1e-6
        for parameter in net.list_of_parameters:
            numerical = np.zeros_like(parameter.data)
            for index in np.ndindex(*parameter.data.shape):
                original = parameter.data[index]
                parameter.data[index] = original + h
                net.forward_pass(X)
                loss_plus = loss_value(loss, net.net_output, Y)
                parameter.data[index] = original - h
                net.forward_pass(X)
                loss_minus = loss_value(loss, net.net_output, Y)
                parameter.data[index] = original
                numerical[index] = (loss_plus - loss_minus) / (2 * h)
            np.testing.assert_allclose(parameter.grad, numerical, rtol=0, atol=1e-6)

    def setUp(self):
        np.random.seed(0)

    def test_activations(self):
        for activation in (ReLU, sigmoid, tanh, linear):
            self.check([Activation(activation)], softmax, "NLL")

    def test_losses(self):
        for loss in ("MSE", "Hinge"):
            self.check([Activation(tanh)], linear, loss)

    def test_batch_norm(self):
        self.check([Batch_Norm(5), Activation(tanh)], softmax, "NLL")

if __name__ == "__main__":
    unittest.main()
