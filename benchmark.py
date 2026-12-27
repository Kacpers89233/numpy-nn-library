"""
Compares My_Neural_Network with Keras on MNIST (accuracy and training time).

Both networks start from identical weights and use the same loss (NLL), optimizer (Adam),
learning rate, batch size and number of epochs. Only the training itself is timed.

Full benchmark:  python benchmark.py
Quick check:     python benchmark.py --epochs 1 --train-samples 6000
"""
import argparse
import os
import platform
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf

from My_Neural_Network import (Activation, Batch_Norm, Linear, Net, ReLU,
                               get_MNIST_data, softmax, tanh)

#Name, sizes of the hidden layers, activation, whether to use Batch_Norm (before the activation)
ARCHITECTURES = [
    ("No hidden layers (Single layer)", [], "relu", False),
    ("1 Hidden Layer (ReLU, 256 units)", [256], "relu", False),
    ("1 Hidden Layer (Tanh, 256 units)", [256], "tanh", False),
    ("1 Hidden Layer + BatchNorm (256)", [256], "relu", True),
    ("4 Hidden Layers (ReLU, 256 units)", [256] * 4, "relu", False),
]
ACTIVATIONS = {"relu": ReLU, "tanh": tanh}


def build_custom(hidden, activation, batch_norm, lr):
    """Builds the network from My_Neural_Network."""
    modules = []
    n_in = 784
    for n_out in hidden:
        modules.append(Linear(n_in, n_out))
        if batch_norm:
            modules.append(Batch_Norm(n_out))
        modules.append(Activation(ACTIVATIONS[activation]))
        n_in = n_out
    modules += [Linear(n_in, 10), Activation(softmax)]
    return Net(modules, "NLL", metrics=["accuracy"], plot=False, lr_rate=lr)


def build_keras(hidden, activation, batch_norm, lr, custom_net):
    """Builds the same network in Keras and copies the initial weights of custom_net into it."""
    model = keras.Sequential([keras.layers.Input((784,))])
    for n_out in hidden:
        model.add(keras.layers.Dense(n_out))
        if batch_norm:
            model.add(keras.layers.BatchNormalization(momentum=0.9))
        model.add(keras.layers.Activation(activation))
    model.add(keras.layers.Dense(10, activation="softmax"))

    dense_layers = [layer for layer in model.layers if isinstance(layer, keras.layers.Dense)]
    linear_modules = [module for module in custom_net.modules if isinstance(module, Linear)]
    for dense, linear in zip(dense_layers, linear_modules):
        dense.set_weights([linear.weights.data, linear.biases.data.ravel()])

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def run_pair(architecture, data, args, seed):
    """Trains both networks once. Returns (custom_acc, custom_time, keras_acc, keras_time)."""
    X_train, Y_train, X_val, Y_val, keras_data = data
    keras.utils.set_random_seed(seed)  #Seeds NumPy as well
    _, hidden, activation, batch_norm = architecture
    custom = build_custom(hidden, activation, batch_norm, args.lr)
    model = build_keras(hidden, activation, batch_norm, args.lr, custom)

    start = time.perf_counter()
    custom.train(X_train, Y_train, epoc=args.epochs, k=args.batch_size)
    custom_time = time.perf_counter() - start
    custom_acc = custom.evaluate(X_val, Y_val)["accuracy"]

    #Keras expects samples in rows, so it gets a transposed copy of the same data
    KX_train, KY_train, KX_val, KY_val = keras_data
    start = time.perf_counter()
    model.fit(KX_train, KY_train, epochs=args.epochs, batch_size=args.batch_size, verbose=0)
    keras_time = time.perf_counter() - start
    keras_acc = model.evaluate(KX_val, KY_val, verbose=0)[1]
    return custom_acc, custom_time, keras_acc, keras_time


def make_report(results, args):
    """Creates the Markdown table (mean ± standard deviation) with the settings below it."""
    lines = ["| # | Architecture | Custom Acc. | Custom Time | Keras Acc. | Keras Time |",
             "|---|---|:---:|:---:|:---:|:---:|"]
    for i, (name, runs) in enumerate(results, start=1):
        mean, std = np.mean(runs, axis=0), np.std(runs, axis=0)
        cells = [f"{mean[j]:.{d}f}{unit} ± {std[j]:.{d}f}{unit}"
                 for j, (d, unit) in enumerate([(3, ""), (1, "s"), (3, ""), (1, "s")])]
        lines.append(f"| {i} | {name} | " + " | ".join(cells) + " |")
    lines += ["",
              f"- **Settings:** {args.epochs} epochs, batch size {args.batch_size}, learning rate {args.lr}, "
              f"{args.train_samples} training samples, repeats: {args.repeats}",
              f"- **Versions:** Python {platform.python_version()}, NumPy {np.__version__}, "
              f"Keras {keras.__version__}, TensorFlow {tf.__version__}",
              f"- **Machine:** {platform.processor()}, {os.cpu_count()} logical cores, {platform.system()}",
              "- **Known differences:** the custom network computes in float64, Keras in float32. "
              "Adam divides by sqrt(v + 1e-8) in the custom network and by sqrt(v) + 1e-7 in Keras. "
              "Batch Normalization divides by sqrt(var) + 1e-3 in the custom network "
              "and by sqrt(var + 1e-3) in Keras.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare My_Neural_Network with Keras on MNIST.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--train-samples", type=int, default=60000)
    parser.add_argument("--output", default="benchmark_results.md")
    args = parser.parse_args()

    X_train, Y_train, X_val, Y_val = get_MNIST_data()
    X_train, Y_train = X_train[:, :args.train_samples], Y_train[:, :args.train_samples]
    args.train_samples = X_train.shape[1]
    keras_data = [np.ascontiguousarray(a.T, dtype="float32") for a in (X_train, Y_train, X_val, Y_val)]
    data = (X_train, Y_train, X_val, Y_val, keras_data)

    #Warm-up, so that the one-time start of TensorFlow does not count towards the first result
    warm_up = build_keras([], "relu", False, args.lr, build_custom([], "relu", False, args.lr))
    warm_up.fit(keras_data[0][:320], keras_data[1][:320], verbose=0)

    results = []
    for architecture in ARCHITECTURES:
        runs = []
        results.append((architecture[0], runs))
        for seed in range(args.repeats):
            runs.append(run_pair(architecture, data, args, seed))
            print("{} [{}/{}]: custom {:.3f} in {:.1f}s, Keras {:.3f} in {:.1f}s".format(
                architecture[0], seed + 1, args.repeats, *runs[-1]), flush=True)
            #Saved after every run, so interrupting the benchmark does not lose the results
            with open(args.output, "w", encoding="utf-8") as file:
                file.write(make_report(results, args))
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
