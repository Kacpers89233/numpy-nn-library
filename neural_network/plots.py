"""Plots of the training process."""
import matplotlib.pyplot as plt

def draw_accuracy(accuracy,epochs):
    """
    Plots validation accuracy over training epochs.

    Args:
        accuracy: List of accuracy values after each epoch.
        epochs: Range or list of epoch numbers.

    Returns:
        None (displays the plot).
    """
    plt.plot(epochs, accuracy, marker="o", color="b", label="Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Test accuracy after each epoch")
    plt.grid(True)
    plt.legend()
    plt.show()
