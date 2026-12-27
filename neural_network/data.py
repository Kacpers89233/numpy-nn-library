"""Downloading and preprocessing of the MNIST dataset."""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
MNIST_PATH = Path(__file__).resolve().parent.parent / "data" / "mnist.npz"

def download_MNIST():
    """
    Downloads the MNIST dataset (about 11 MB) into the data folder, unless it is already there.

    Returns:
        Path: The location of the mnist.npz file.
    """
    if not MNIST_PATH.exists():
        print("Downloading MNIST...")
        with urllib.request.urlopen(MNIST_URL, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != MNIST_SHA256:
            raise RuntimeError("The downloaded MNIST file is damaged, please try again.")
        MNIST_PATH.parent.mkdir(exist_ok=True)
        MNIST_PATH.write_bytes(content)
    return MNIST_PATH

def get_MNIST_data():
    """
    Imports the MNIST dataset, scales pixels to [0, 1], and reshapes images.

    Returns:
        Tuple: (X_train, Y_train, X_val, Y_val) where X shapes are (784, n_samples)
        and Y shapes are (10, n_samples) one-hot encoded.
    """
    with np.load(download_MNIST()) as mnist:
        X_train, Y_train = mnist["x_train"], mnist["y_train"]
        X_val, Y_val = mnist["x_test"], mnist["y_test"]
    X_train = X_train.reshape(-1, 784).T
    X_val = X_val.reshape(-1, 784).T
    Y_train = en_code_onehot(Y_train)
    Y_val = en_code_onehot(Y_val)
    X_train = X_train / 255
    X_val = X_val / 255
    return (X_train, Y_train, X_val, Y_val)

def de_code_to_digit(X):
    """
    Decodes one-hot encoded label columns back into scalar digits.

    Args:
        X: One-hot encoded dataset of shape (10, n_samples).

    Returns:
        list: A list of integer digits of length n_samples.
    """
    digits = []
    for point in X.T:
        digits.append(int(np.argmax(point)))
    return digits

def en_code_onehot(X):
    """
    Encodes a list of integer digits into one-hot vectors.

    Args:
        X: List or array of integer digits.

    Returns:
        np.ndarray: One-hot encoded matrix of shape (10, n_samples).
    """
    one_hot_coding = np.zeros((10,len(X)))
    for i,digit in enumerate(X):
        one_hot_coding[digit][i] = 1
    return one_hot_coding
