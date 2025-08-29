from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
class MLP(nn.Module):
    
    def __init__(self, n_inputs, n_hidden, n_classes):
        """
        Initializes multi-layer perceptron object.    
        Args:
            n_inputs: number of inputs (i.e., dimension of an input vector).
            n_hidden: list of integers, where each integer is the number of units in each linear layer
            n_classes: number of classes of the classification problem (i.e., output dimension of the network)
        """
        super(MLP, self).__init__()
        
        # Define hidden layers and output layer
        self.hidden_layers = nn.ModuleList()  
        previous_layer_size = n_inputs
        for hidden_units in n_hidden:
            self.hidden_layers.append(nn.Linear(previous_layer_size, hidden_units))
            previous_layer_size = hidden_units

        self.output_layer = nn.Linear(previous_layer_size, n_classes)
        
    def forward(self, x):
        """
        Predict network output from input by passing it through several layers.
        Args:
            x: input to the network
        Returns:
            out: output of the network
        """
        x = x.view(x.size(0), -1)
        for hidden_layer in self.hidden_layers:
            #print(f'forward data shape : {x.shape}')
            x = F.relu(hidden_layer(x))  
        
        out = self.output_layer(x)  
        return out
