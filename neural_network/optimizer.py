"""The Adam optimizer."""
import numpy as np

class Adam:
    """
    Represents the Adam optimizer.

    Default values:
        - 0.9 for the first moment running average (m)
        - 0.999 for the second moment running average (v)
        - 0.001 for the learning rate
        - 1e-7 for epsilon (to prevent division by zero)

    Attributes:
        lr_rate: The step size used for parameter updates.
        parameters: References to each learnable parameter in the network.
        m: Moving average of the gradients (first moment) for each parameter.
        v: Moving average of the squared gradients (second moment) for each parameter.
        t: Step counter tracking the number of update iterations performed.
    """
    def __init__(self,parameters,lr_rate):
        self.lr_rate = lr_rate
        self.parameters = parameters
        self.m = [0]*len(parameters)
        self.v = [0]*len(parameters)
        self.t = 0
    def step(self):
        """
        Performs a single optimization step using the Adam update rule,
        updating the model parameters and moving averages.
        """
        self.t += 1
        #The bias correction of m and v is included in the step size, the same way as in Keras
        step_size = self.lr_rate * np.sqrt(1-0.999**self.t)/(1-0.9**self.t)
        for i,param in enumerate(self.parameters):
            self.m[i] = self.m[i] * 0.9 + 0.1*param.grad
            self.v[i] = self.v[i] * 0.999 + 0.001*param.grad**2
            param.data = param.data - step_size * self.m[i] / (np.sqrt(self.v[i]) + 1e-7)
