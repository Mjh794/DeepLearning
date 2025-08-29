from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn

class VanillaRNN(nn.Module):
    def __init__(self, input_length, input_dim, hidden_dim, output_dim):
        """
        Args:
            input_length (int): The number of time steps (sequence length).
            input_dim (int): The dimension of the input features.
            hidden_dim (int): The dimension of the hidden state.
            output_dim (int): The dimension of the output features.
        """
        super(VanillaRNN, self).__init__()
        self.input_length = input_length
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
       
        self.W_xh = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.1)  
        self.W_hh = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1)  
        self.b_h = nn.Parameter(torch.zeros(hidden_dim))  
        
        # Define weights and biases for the output layer
        self.W_hy = nn.Parameter(torch.randn(hidden_dim, output_dim) * 0.1)  
        self.b_y = nn.Parameter(torch.zeros(output_dim))  

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_length, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        batch_size = x.size(0)
        
       
        h_t = torch.zeros(batch_size, self.hidden_dim, device=x.device)
    
        for t in range(self.input_length):
            x_t = x[:, t, :]  
            h_t = torch.tanh(x_t @ self.W_xh + h_t @ self.W_hh + self.b_h)  

        y = h_t @ self.W_hy + self.b_y
        return y

