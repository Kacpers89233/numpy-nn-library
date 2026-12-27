"""Network layers. All arrays have the shape (n_features, batch_size)."""
import numpy as np

class Learned_parameter:
    """
    Represents a trainable parameter of the neural network (e.g., weights or biases).

    Attributes:
        data: The current value of the parameter.
        grad: The gradient with respect to this parameter, used in the Adam optimizer.
    """
    def __init__(self,data,grad):
        self.data = data
        self.grad = grad

class Module :
    '''
    Parent class for every module
    '''
    def __init__(self):
        pass
    def forward(self,X,training = None):
        raise NotImplementedError
    def backward(self,X):
        raise NotImplementedError

class Linear(Module):
    """
    Represents a fully connected (linear) layer in the network.

    Attributes:
        weights: Learned_parameter instance for the weight matrix.
        biases: Learned_parameter instance for the bias vector.
        Z: The output of this module.
        X: The input to this linear module.
    """
    def __init__(self,dim_input,dim_output):
        #Inicialization He
        self.weights = Learned_parameter(np.random.normal(0, np.sqrt(2) * (1/dim_input ** (.5)), [dim_input,dim_output]),0)
        self.biases = Learned_parameter(np.zeros((dim_output,1)),0)
        self.Z = np.zeros((dim_output,1))
    def give_params(self):
        '''
        :return: Returns list of learned params, necessary for Adam computation
        '''
        return[self.weights,self.biases]
    def forward(self,X,training = None):
        """
        Computes the linear transformation (forward pass).

        Args:
            X: Input array of shape (dim_input, batch_size).
            training: Unused parameter, kept for interface consistency across modules.

        Returns:
            np.ndarray: The output matrix Z of shape (dim_output, batch_size).
        """
        self.X = X
        self.Z = self.weights.data.T@X + self.biases.data
        return self.Z
    def backward(self,dLossdZ):
        """
        Performs the backward pass (backpropagation) for the linear module.

        Args:
            dLossdZ: Gradient with respect to the output of shape (dim_output, batch_size).

        Returns:
            np.ndarray: Gradient with respect to the input of shape (dim_input, batch_size).
        """
        self.weights.grad = self.X@dLossdZ.T
        self.biases.grad = np.sum(dLossdZ,axis = 1,keepdims = True)
        dLossdX = self.weights.data @ dLossdZ
        return dLossdX

class Activation(Module):
    """
    Represents the activation module of the neural network.

    Attributes:
        function: The activation function object.
        Z: The input cached from the forward pass.
    """
    def __init__(self,function):
        self.function = function

    def forward(self,Z,training = None):
        """
        Computes the activation function forward pass.

        Args:
            Z: The input from the linear module of shape (number_of_neurons, batch_size).
            training: Unused parameter, kept for interface consistency.

        Returns:
            np.ndarray: The activated output of shape (number_of_neurons, batch_size).
        """
        self.Z = Z
        A = self.function.forward_function(Z)
        return A
    def backward(self,dLossdA):
        """
        Performs the backward pass for the activation module.

        Args:
            dLossdA: Gradient with respect to the output of shape (number_of_neurons, batch_size).

        Returns:
            np.ndarray: Gradient with respect to the input of shape (number_of_neurons, batch_size).
        """
        dLossdZ = dLossdA * self.function.backward_function(self.Z)
        return dLossdZ
class Batch_Norm(Module):
    """
    Represents a Batch Normalization layer, which normalizes inputs to stabilize and speed up training.

    Attributes:
        G: Learned scaling parameter
        B: Learned shifting parameter 
        running_mean: Moving average of the mean, used during inference.
        running_var: Moving average of the variance, used during inference.
        K: Batch size stored from the forward pass.
        Z_normed: Cached normalized values before scaling and shifting.
    """
    def __init__(self,n):
        self.G = Learned_parameter(np.ones((n,1)),0)
        self.B = Learned_parameter(np.zeros((n,1)),0)
        self.running_mean = 0
        self.running_var = 0

    def give_params(self):
        '''
        :return: Returns learning params, necessary for computing Adam step size
        '''
        return [self.G,self.B]
    def forward(self,Z,training = None):
        """
        Computes the forward pass for Batch Normalization.

        Args:
            Z: The input to this layer, typically the output of a linear module.
            Shape: (number_of_neurons, batch_size).
            training: Boolean flag. During training, computes mean and variance for the current batch
                      and updates running averages. During inference (prediction), uses the stored
                      running averages to handle single points or arbitrary batches.

        Returns:
            np.ndarray: The output of this module. Shape: (number_of_neurons, batch_size).
        """
        self.K = Z.shape[1]
        if training :
            #We count mean and var of each feature and than normalize each of the features
            mean = np.mean(Z, axis=1, keepdims=True)
            var = np.var(Z,axis = 1,keepdims = True)
            self.running_mean = 0.9 * self.running_mean + 0.1 * mean
            self.running_var = 0.9 * self.running_var + 0.1 * var
            self.sd = np.sqrt(var + 1e-3)
            self.Z_normed = (Z - mean) / self.sd
        else:
            #We base on running averages counted while training
            self.Z_normed = (Z - self.running_mean) / np.sqrt(self.running_var + 1e-3)
        #The normalized values are scaled and biased
        Z_final = self.Z_normed*self.G.data + self.B.data
        return Z_final

    def backward(self,dLossdA):
        """
        Performs the backward pass for the Batch Normalization layer. Typically placed before Activation module

        Args:
            dLossdA: Gradient with respect to the output of shape (number_of_neurons, batch_size).

        Returns:
            np.ndarray: Gradient with respect to the input (linear module output) of shape (number_of_neurons, batch_size).
        """
        #We compute dLossdB and dLossdG
        self.B.grad = np.sum(dLossdA,axis = 1,keepdims = True)
        self.G.grad = np.sum(dLossdA*self.Z_normed,axis = 1,keepdims = True)
        #We compute dLossdZ
        dLossdZ_norm = dLossdA * self.G.data
        dLossdZ = (1/self.K * 1/self.sd*
                   (self.K*dLossdZ_norm - np.sum(dLossdZ_norm,axis = 1,keepdims = True)
                   -self.Z_normed*np.sum(dLossdZ_norm*self.Z_normed, axis = 1, keepdims = True)))
        return dLossdZ
class Dropout(Module):
    """
    Represents a Dropout module used for regularization to prevent overfitting.
    Typically placed after the activation function.

    Attributes:
        p: The probability of setting any feature value to zero during training.
    """
    def __init__(self,p):
        self.p = p
    def forward(self,A,training = True):
        """
        Computes the forward pass for the Dropout layer.

        Args:
            A: The input from the activation function of shape (number_of_neurons, batch_size).
            training: Boolean flag. If True, randomly zeroes out elements with probability p and scales the remaining values.
                      If False (during inference), passes the input through unchanged.

        Returns:
            np.ndarray: The output of the dropout layer of shape (number_of_neurons, batch_size).
        """
        n = A.shape[0]
        m = A.shape[1]
        if training :
            self.mask = np.random.choice([0, 1], size=(n, m), p=[self.p, 1 - self.p])
            #We scale not to loose the total sum of information
            self.mask = self.mask/(1-self.p)
            A = A* self.mask
        return A
    def backward(self,dLossdZ):
        """
        Performs the backward pass for the Dropout layer.

        Args:
            dLossdZ: Gradient with respect to the output of shape (number_of_neurons, batch_size).

        Returns:
            np.ndarray: Gradient with respect to the activation module output of shape (number_of_neurons, batch_size).
        """
        return dLossdZ * self.mask
