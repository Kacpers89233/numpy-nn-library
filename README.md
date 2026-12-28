# NumPy-nn-library

A neural network library written from scratch in Python and NumPy, with its own layers, backpropagation and Adam optimizer. It reaches **98.24%** accuracy on the MNIST test set after 20 epochs, and no deep learning framework is needed to run it.

## Example

A network is a list of layers passed to `Net`:

![Code that defines the layers and creates the network](docs/images/example_code.png)

Then train it and check the result:

```python
My_Net.train(X_train, Y_train, epoc=20, X_val=X_val, Y_val=Y_val)
print(My_Net.evaluate(X_val, Y_val))
```

The full code is in [examples/mnist_example.py](examples/mnist_example.py).

### Result

![Test accuracy after each epoch](docs/images/accuracy_plot.png)

The plot shows one run of this example, trained on 60,000 images and tested on 10,000. The final accuracy is 98.24%. The initial weights are random, so your result will differ slightly.

## Quick start

```bash
git clone https://github.com/Kacpers89233/My_Neural_Network.git
cd My_Neural_Network
pip install -r requirements.txt
python -m examples.mnist_example
```

The first run downloads MNIST (about 11 MB) into the `data` folder. The accuracy plot opens after training, and the metrics are printed once you close it.

## Comparison with Keras

Five networks were trained in this library and in Keras, 10 epochs each, 3 runs per network:

- **Accuracy is practically the same:** about 98% with hidden layers and about 92.6% without them.
- **Keras is about 3 times faster** with hidden layers. Without them, this library is 4.5 times faster.

The calculations match too. With the same initial weights and the same batches, the weights of this library and Keras differ by only about 0.00000002 on average after 10 training steps. Details: [Custom network vs. Keras](docs/compare_with_keras.md).

## Features

| Part | Available |
|---|---|
| Layers | `Linear`, `Activation`, `Batch_Norm`, `Dropout` |
| Activations | `ReLU`, `sigmoid`, `tanh`, `softmax`, `linear` |
| Losses | `"NLL"` (categorical cross-entropy), `"MSE"`, `"Hinge"` (absolute error that ignores errors below 0.1) |
| Optimizer | Adam with mini-batches (32 samples by default) |
| Metrics | `"accuracy"`, `"per_class_accuracy"`, `"mistake_matrix"` |

- `mistake_matrix` counts only the mistakes: row *i*, column *j* is the number of times digit *i* was classified as *j*.
- `Batch_Norm` usually goes before the activation and `Dropout` after it, but any order works.

## How it works

1. **Forward pass.** Each layer has a `forward` method. The output of one layer is the input of the next.
2. **Loss.** The derivative of the loss is computed from the output of the network and the correct labels.
3. **Backward pass.** Each layer has a `backward` method. It takes the gradient from the layer after it, stores the gradients of its own parameters, and passes the gradient on to the layer before it.
4. **Update.** Adam uses the stored gradients to update all weights, biases and Batch Normalization parameters.

Data has the shape `(features, samples)`, so each **column** is one sample. Most libraries use rows instead. For MNIST, `X_train` has the shape `(784, 60000)`.

## Project structure

```text
neural_network/     the library
    layers.py       Linear, Activation, Batch_Norm, Dropout
    functions.py    activation functions and derivatives of the losses
    optimizer.py    Adam
    network.py      Net: training, prediction, evaluation
    data.py         downloading and preparing MNIST
    plots.py        accuracy plot
examples/           training on MNIST
benchmarks/         comparison with Keras
tests/              gradient tests
docs/               benchmark description and images
```

## Tests

The tests compare the gradients from backpropagation with gradients computed numerically. They cover four activations (softmax is tested together with `NLL`), all three losses and Batch Normalization.

```bash
python -m unittest tests.test_gradients
```

The comparison with Keras also needs TensorFlow. The full benchmark takes about 40 minutes:

```bash
pip install -r requirements-benchmark.txt
python -m benchmarks.benchmark
```

## Limitations

- `softmax` works only as the last activation, together with the `"NLL"` loss. With `"MSE"` and `"Hinge"`, use another activation at the end, such as `linear`.
- With `"NLL"`, the last layer has to be `Activation(softmax)`, or `Activation(sigmoid)` for independent yes/no outputs.
- `evaluate` works only for classification with 10 classes.
- `plot=True` needs validation data (`X_val` and `Y_val`).

## License

[MIT](LICENSE)
