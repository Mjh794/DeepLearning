from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn



class VanillaRNN(nn.Module):
    def __init__(self, input_length, input_dim, hidden_dim, output_dim, dropout=0.5):
        """
        Args:
            input_length (int): Number of time steps (sequence length).
            input_dim (int): Dimension of the input features.
            hidden_dim (int): Dimension of the hidden state.
            output_dim (int): Dimension of the output features.
            dropout (float): Dropout rate for regularization.
        """
        super(VanillaRNN, self).__init__()
        self.input_length = input_length
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Define weights for the recurrent and input layers
        self.W_xh = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.W_hh = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.b_h = nn.Parameter(torch.zeros(hidden_dim))

        # Output layer weights and biases
        self.W_hy = nn.Linear(hidden_dim, output_dim)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Xavier uniform."""
        nn.init.xavier_uniform_(self.W_xh)
        nn.init.xavier_uniform_(self.W_hh)
        nn.init.xavier_uniform_(self.W_hy.weight)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_length, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        batch_size = x.size(0)

        # Initialize hidden state
        h_t = torch.zeros(batch_size, self.hidden_dim, device=x.device)

        # Iterate over the time steps
        for t in range(self.input_length):
            x_t = x[:, t, :]  # Extract input at time step t
            h_t = torch.tanh(x_t @ self.W_xh + h_t @ self.W_hh + self.b_h)
            h_t = self.dropout(h_t)  # Apply dropout

        # Output layer
        y = self.W_hy(h_t)  # Linear transformation on the final hidden state
        return y


