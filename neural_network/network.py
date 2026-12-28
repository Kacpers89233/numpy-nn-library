"""The Net class: forward pass, backpropagation, training and evaluation."""
import numpy as np

from .data import de_code_to_digit
from .functions import LOSS_FUNCTIONS, backward_loss
from .layers import Batch_Norm, Linear
from .optimizer import Adam
from .plots import draw_accuracy

class Net:
    def __init__(self,list_of_modules,loss_function,metrics,plot,lr_rate):
        """
        Represents the entire neural network model.

        Attributes:
            modules: List of network layers/modules.
            loss_function: The loss function used to evaluate model performance.
            L: Total number of modules in the network.
            metrics: Accuracy metrics to be computed during training.
            accuracy_history: Historical accuracy data used for plotting (epochs on the x-axis).
            plot: Boolean flag indicating whether to generate a training plot.
            lr_rate: Learning rate, necessary for the optimizer.
            list_of_parameters: List of learnable parameters updated during training.
            optimizer: The optimization algorithm used (e.g., Adam).
            net_output: The final output of the entire network.
        """
        if loss_function not in LOSS_FUNCTIONS:
            raise ValueError(f"Unknown loss function: {loss_function!r}. Available: {', '.join(LOSS_FUNCTIONS)}")
        self.modules = list_of_modules
        self.loss_function = loss_function
        self.L = len(list_of_modules)
        self.metrics = metrics
        self.accuracy_history = []
        self.plot = plot
        self.lr_rate =lr_rate
        self.list_of_parameters = self.get_parameters()
        self.optimizer = Adam(self.list_of_parameters,lr_rate)

    def get_parameters(self):
        """
        Gathers all learnable parameters from every module in the neural network.

        Returns:
            list: A combined list containing references to all model parameters.
        """
        list_of_parameters = []
        for module in self.modules:
            if(isinstance(module,Batch_Norm) or isinstance(module,Linear)):
                list_of_parameters.extend(module.give_params())
        return list_of_parameters

    def get_weights(self,lin_module_number):
        """
        Retrieves the weight matrix for a specific linear layer.

        Args:
            lin_module_number: The index of the linear module whose weights are requested.
                              (Corresponds to the count of linear layers).

        Returns:
            np.ndarray: The weight matrix of the specified linear module.
        """
        i = 1
        for module in self.modules:
            if(isinstance(module,Linear)):
                if(i == lin_module_number):
                    return module.weights
                i+=1

    def forward_pass(self,X,training = True):
        """
        Performs the forward pass for the entire neural network.

        Args:
            X: Input data of shape (n_sample_features, batch_size).
            training: Boolean flag indicating whether the network is in training mode or inference mode.

        Returns:
            np.ndarray: The final output of the network (e.g., of shape (10, batch_size) for the MNIST dataset).
        """
        self.X = X
        input = X
        for i in range(len(self.modules)):
            input = self.modules[i].forward(input,training)
        self.net_output = input

    def backward_pass(self,Y):
        """
        Executes the full backpropagation process for the neural network
        and performs optimization steps on all learned parameters.

        Args:
            Y: The ground-truth labels for the input samples.
        """
        #We count dLoss/dNet_output, averaged over the batch (the last batch can be smaller than the others)
        grad = backward_loss(self.loss_function,self.net_output,Y)/Y.shape[1]
        for i in range(self.L-1,-1,-1):
            if(i == self.L-1 and self.loss_function =="NLL"):
                #When our function is NLL we don't count dLoss/dA, because of mathematical simplicity
                #It is much better to count dLoss/dZ, which mean to skip computing gradient for the
                #last activation module in the net
                pass
            else:
                grad = self.modules[i].backward(grad)
        #All the gradient steps are made here
        self.optimizer.step()

    def train(self,X,Y,epoc,k = 32,X_val = None,Y_val = None):
        """
        Trains the neural network using mini-batch gradient descent.

        Args:
            X: Input training data of shape (n_sample_features, batch_size).
            Y: Ground-truth labels for the training data (e.g., shape (10, batch_size) for MNIST).
            epoc: Number of training epochs.
            k: Batch size, default is 32.
            X_val: Optional validation dataset features.
            Y_val: Optional ground-truth labels for the validation dataset.

        Returns:
            None
        """
        data_size = X.shape[1]
        k = data_size if k == None else k
        #The plot shows only the current training
        self.accuracy_history = []
        for e in range(epoc):
            #We shuffle the data randomly after each epoc
            permutation = np.random.permutation(data_size)
            X_shuffled = X[:, permutation]
            Y_shuffled = Y[:, permutation]
            index = 0
            for index in range(0,data_size,k):
                #We divide dataset for batches
                Batch = X_shuffled[:,index:index+k]
                Batch_Y = Y_shuffled[:,index:index+k]
                self.forward_pass(Batch)
                self.backward_pass(Batch_Y)
            if(self.plot == True):
                #It is necessary to compute accuracy while training if we want to draw a plot
                self.evaluate(X_val,Y_val)
        if(self.plot == True):
            #Here we are drawing the plot
            epochs = [i + 1 for i in range(epoc)]
            draw_accuracy(self.accuracy_history,epochs)


    def predict(self,X):
        """
        Performs a forward pass for the entire neural network to make predictions.

        Args:
            X: Input data to the network of shape (n_sample_features, data_size).

        Returns:
            np.ndarray: The output of the whole network (e.g., class probabilities or logits
                        of shape (10, data_size) for the MNIST dataset).
        """
        self.forward_pass(X,training = False)
        Y_net = self.net_output
        return self.net_output

    def evaluate(self,X_val,Y_val):
        """
        Computes evaluation metrics after the training process using the validation dataset.
        Available metrics include:
            - accuracy: Overall classification accuracy.
            - mistake_matrix: Confusion matrix showing misclassifications (row i, column j represents
              the number of times digit i was misclassified as digit j).
            - per-class_accuracy: Accuracy score for each individual digit class.

        Args:
            X_val: The validation dataset features.
            Y_val: The labels for the validation dataset in a one-hot encoded format.

        Returns:
            dict: A dictionary containing the computed metrics.
        """
        metrics_dictionary = {}
        mistake_matrix = np.zeros((10,10))
        digit_table = np.zeros(10)
        digit_counter = np.zeros(10)
        digit_dictionary = {}
        Y_net = de_code_to_digit(self.predict(X_val))
        Y_val = de_code_to_digit(Y_val)
        mistake = 0
        for i in range(len(Y_val)):
            digit_counter[Y_val[i]] += 1
            if(Y_net[i] != Y_val[i]):
                mistake += 1
                mistake_matrix[Y_val[i]][Y_net[i]] += 1
                digit_table[Y_val[i]] += 1
        self.accuracy_history.append(1-mistake/len(Y_val))
        if("accuracy" in self.metrics):
            metrics_dictionary["accuracy"] = 1-mistake/len(Y_val)
        if("mistake_matrix" in self.metrics):
            metrics_dictionary["mistake_matrix"] = mistake_matrix
        if("per_class_accuracy" in self.metrics):
            digit_table = (digit_counter - digit_table) / digit_counter
            for i in range(10):
                digit_dictionary[str(i)] = round(float(digit_table[i]), 3)
            metrics_dictionary["per_class_accuracy"] = digit_dictionary
        return metrics_dictionary
