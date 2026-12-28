# Custom network vs. Keras

This benchmark trains the same five networks twice, once with `neural_network` (written from scratch in NumPy) and once with Keras (TensorFlow), and compares their accuracy and training time on MNIST.

## Comparison of the custom network and Keras

Both versions reach practically the same accuracy: about 92.6% without hidden layers and about 98% with them. The main difference is speed. Keras trains networks with hidden layers about 3 times faster, while the custom network is 4.5 times faster when there are no hidden layers.

## Results

Mean ± standard deviation over 3 runs. Accuracy is measured on the 10,000 test images.

| # | Architecture | Custom Acc. | Custom Time | Keras Acc. | Keras Time |
|---|---|:---:|:---:|:---:|:---:|
| 1 | No hidden layers (Single layer) | 0.926 ± 0.001 | 4.1s ± 0.3s | 0.927 ± 0.000 | 18.4s ± 1.6s |
| 2 | 1 Hidden Layer (ReLU, 256 units) | 0.980 ± 0.000 | 129.1s ± 5.6s | 0.979 ± 0.002 | 42.5s ± 4.6s |
| 3 | 1 Hidden Layer (Tanh, 256 units) | 0.978 ± 0.002 | 127.0s ± 4.8s | 0.979 ± 0.001 | 40.2s ± 2.2s |
| 4 | 1 Hidden Layer + BatchNorm (256) | 0.980 ± 0.001 | 125.6s ± 2.9s | 0.978 ± 0.001 | 42.1s ± 2.4s |
| 5 | 4 Hidden Layers (ReLU, 256 units) | 0.980 ± 0.001 | 170.4s ± 4.5s | 0.978 ± 0.002 | 59.6s ± 3.0s |

- **Settings:** 10 epochs, batch size 32, learning rate 0.001, 60000 training samples, repeats: 3
- **Versions:** Python 3.13.17, NumPy 2.5.5, Keras 3.16.0, TensorFlow 2.22.1
- **Machine:** Intel64 Family 6 Model 170 Stepping 4, GenuineIntel, 18 logical cores, Windows
- **Known differences:** the custom network computes in float64, Keras in float32. Each network shuffles the training images on its own.

A value of ± 0.000 means a standard deviation below 0.0005.

- **Accuracy is practically the same.** The gap between the two networks is 0.001–0.002 in every row, which is 10–20 images out of 10,000. In networks 2–5, the custom network is slightly ahead in three cases and Keras in one. Only in network 4 is the gap larger than both ± values, and three runs are too few to call either version better.
- **Keras is about 3 times faster with hidden layers:** from 2.9 times (network 5) to 3.2 times (network 3).
- **The custom network is 4.5 times faster without hidden layers:** 4.1 s against 18.4 s. The most likely reason is that this network is so small that the fixed cost of every step in Keras outweighs the calculations themselves.
- **More layers did not improve accuracy.** Network 5 has twice as many parameters as network 2 and takes 1.3–1.4 times longer to train, but both reach about 98%.

## Setup

Both networks use the same settings:

| Setting | Value |
|---|---|
| Training / test images | 60,000 / 10,000 |
| Input | 28 × 28 = 784 pixels, scaled to [0, 1] |
| Loss | Categorical cross-entropy (`NLL`) |
| Optimizer | Adam, learning rate 0.001, β₁ = 0.9, β₂ = 0.999 |
| Batch size | 32 |
| Epochs | 10, which gives 1,875 × 10 = 18,750 Adam steps |
| Batch Normalization | Before the activation, momentum 0.9 |
| Repeats | 3, each with different initial weights |

Both versions of each network also have the same number of trainable parameters:

| # | Layers | Trainable parameters |
|---|---|---:|
| 1 | 784 → 10 | 7,850 |
| 2, 3 | 784 → 256 → 10 | 203,530 |
| 4 | 784 → 256 (+ BatchNorm) → 10 | 204,042 |
| 5 | 784 → 256 → 256 → 256 → 256 → 10 | 400,906 |

To keep the comparison fair:

- **The initial weights are identical.** The custom network draws them from a normal distribution with standard deviation √(2 / inputs), which is 0.0505 for 784 inputs and 0.0884 for 256. The benchmark then copies them into Keras.
- **Only training is timed.** Loading the data and measuring accuracy are not included.
- **Keras is warmed up first**, so the one-time start of TensorFlow does not count towards the first result.

## Why the results differ slightly

The custom network uses the same formulas as Keras, including the epsilon constants: 1e-7 in Adam and 1e-3 in Batch Normalization. The initial weights are identical too. The results still differ slightly, for three reasons.

### 1. Order of the training images

Each network shuffles the 60,000 images on its own before every epoch, so the two see different batches from the first step. In this benchmark, that alone is enough to give each network a slightly different result.

### 2. Number precision

The custom network computes in `float64` (about 16 significant digits) and Keras in `float32` (about 7). Each rounding error is tiny, but every training step builds on the previous one, so the errors can grow.

### 3. Starting values in Batch Normalization (network 4 only)

For predictions, Batch Normalization uses a running average of the variance. It starts at 0 in the custom network and at 1 in Keras. The starting value loses 10% of its weight with every step: 35% is left after 10 steps and about 0.0000002% after 188 steps, a tenth of the first epoch. It has no practical effect on the final results.

### How much does precision matter?

To leave out the effect of shuffling, both networks were trained once on the same batches in the same order. The table shows how far apart their weights are, how often their answers differ after one epoch, and the accuracy of both networks at that point.

**The weight difference is an average, not a sum:** it is the mean of |custom weight − Keras weight| over all weights of the linear layers (without biases and Batch Normalization parameters). For scale, the initial weights of the first layer have a standard deviation of 0.05.

| # | Mean weight difference after 10 steps | Mean weight difference after 1 epoch (1,875 steps) | Digits classified differently (out of 10,000) | Custom Acc. | Keras Acc. |
|---|---:|---:|---:|:---:|:---:|
| 1 (no hidden layers) | 0.00000003 | 0.0000002 | 0 | 0.912 | 0.912 |
| 2 (ReLU) | 0.00000002 | 0.005 | 69 | 0.958 | 0.957 |
| 3 (Tanh) | 0.00000002 | 0.0000002 | 0 | 0.949 | 0.949 |
| 4 (BatchNorm, ReLU) | 0.00000002 | 0.003 | 43 | 0.961 | 0.960 |
| 5 (4 layers, ReLU) | 0.00000002 | 0.019 | 546 | 0.940 | 0.950 |

- **After 10 steps, the weights of all five pairs are practically identical.** This confirms that both implementations compute the same thing.
- **Networks 1 and 3 stay identical for the whole epoch** and give the same answer for every test image.
- **The ReLU networks drift apart**, most of all the deepest one. A likely reason is that the slope of ReLU jumps from 0 to 1 at zero, so a rounding error can switch a neuron on in one network and leave it off in the other.

## How to read the results

This section is about the main table at the top (10 epochs, 3 runs), not the one-epoch comparison above.

**Accuracy.** Compare the gap between the two networks with the ± values next to them. A gap of a similar size to the ± values, or smaller, is not evidence that one network is better. Two numbers give a sense of scale:

- **Test set size:** with 10,000 test images, 0.001 of accuracy is only 10 images. The limited number of images alone gives each accuracy a standard error of about 0.0027 at 92% and 0.0014 at 98%.
- **Single runs vary:** in the one-epoch comparison above, the two versions of network 5 differed by 0.010, even though they had the same initial weights and the same batches. This is why the benchmark repeats every training 3 times.

**Time.** Three known differences affect the measured times:

- **Precision:** `float64` numbers take twice as much memory, so every operation has twice as much data to process. The training images alone take 376 MB in the custom network and 188 MB in Keras.
- **Execution:** TensorFlow compiles the training step into a graph, while the custom network runs every operation from Python.
- **Fixed cost:** Keras prepares that graph at the start of each training, and the warm-up does not remove this cost. It matters most for the smallest network, where training itself is short.

Times depend on the computer, so compare them only within one table.

## Reproduce

Run from the main project folder:

```bash
pip install -r requirements-benchmark.txt
python -m benchmarks.benchmark
```

The table is saved to `benchmark_results.md`. For a quick check that takes a few minutes at most:

```bash
python -m benchmarks.benchmark --epochs 1 --train-samples 6000
```
