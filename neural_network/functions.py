"""Activation functions and derivatives of the loss functions."""
import numpy as np

LOSS_FUNCTIONS = ("NLL", "MSE", "Hinge")

def backward_loss(function,x,y,epsilon = 0.1):
    """
    Computes the derivative of the loss function with respect to the network output.

    Args:
        function: Name of the loss function ("NLL", "MSE", "Hinge").
        x: The output of the neural network.
        y: The target labels.
        epsilon: Error margin ignored by the Hinge loss, default is 0.1.

    Returns:
        np.ndarray: dLoss/dOutput. For Cross Entropy ("NLL"), it returns dLoss/dZ
        for mathematical simplification.
    """
    if(function == "NLL"):
        #Categorical Cross Entropy/Binary Cross Entropy
        return x - y
    if(function == "MSE"):
        #Mean Squared Error (averaging over the batch is done in Net.backward_pass)
        return 2 * (x - y) / x.shape[0]
    if(function == "Hinge"):
        #Hinge Loss
        return np.where(abs(y - x) - epsilon > 0, -np.sign(y - x), 0.0)

#Basic activation functions : tanh, linear, relu, sigmoid, softmax
#Backward : The derivative of the function df/dx, forward : The value f(x)
#Backward for softmax is not needed, because with softmax I would use Categorical Cross Entropy
#which will simplify to nice mathematical dLossdZ = x - y

def forward_tanh(x):
    return np.tanh(x)
def backward_tanh(x):
    return 1 - forward_tanh(x) ** 2
def forward_linear(x):
    return x
def backward_linear(x):
    return 1
def forward_sigmoid(x):
    return 1 / (1 + np.exp(-x))
def backward_sigmoid(x):
    return forward_sigmoid(x) * (1 - forward_sigmoid(x))
def forward_ReLU(x):
    return np.maximum(x, 0)
def backward_ReLU(x):
    return np.where(x > 0, 1.0, 0.0)
def forward_softmax(x):
    x = x - np.max(x,axis = 0,keepdims = True)
    return np.exp(x)/np.sum(np.exp(x),axis = 0,keepdims = True)

class Function:
    '''
    Represents activation function, forward is this function, backward is its derivative
    '''
    def __init__(self,forward_function,backward_function):
        self.forward_function = forward_function
        self.backward_function = backward_function

#My basic functions created as instance of a Function
ReLU = Function(forward_ReLU,backward_ReLU)
sigmoid = Function(forward_sigmoid,backward_sigmoid)
tanh = Function(forward_tanh,backward_tanh)
softmax = Function(forward_softmax,None)
linear = Function(forward_linear,backward_linear)
