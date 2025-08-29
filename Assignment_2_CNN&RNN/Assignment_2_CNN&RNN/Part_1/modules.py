import numpy as np

class Linear(object):
    def __init__(self, in_features, out_features,lr):
        """
        Initializes a linear (fully connected) layer. 
        TODO: Initialize weights and biases.
        - Weights should be initialized to small random values (e.g., using a normal distribution).
        - Biases should be initialized to zeros.
        Formula: output = x * weight + bias
        """
        # Initialize weights and biases with the correct shapes.
        self.params = {'weight': np.random.randn(in_features, out_features)*0.01, 'bias': np.zeros(out_features)}
        self.grads = {'weight': np.zeros((in_features, out_features)) , 'bias': np.zeros(out_features)}
        self.lr=lr
 
    def forward(self, x):
        """
        Performs the forward pass using the formula: output = xW + b
        TODO: Implement the forward pass.
        """
        self.x = x
        z = np.dot(x, self.params['weight']) + self.params['bias']
        return z

    def backward(self, dout):
        """
        Backward pass to calculate gradients of loss w.r.t. weights and inputs.
        TODO: Implement the backward pass.
        """

        dX = np.dot(dout, self.params['weight'].T)
        dW = np.dot(self.x.T, dout)
        db = np.sum(dout, axis=0)

        self.grads['weight'] = dW
        self.grads['bias'] = db

        self.params['weight']-=self.lr * dW
        #print(dout)
        self.params['bias']-=self.lr * db
        
        return dX

class ReLU(object):
    def forward(self, x):
        """
        Applies the ReLU activation function element-wise to the input.
        Formula: output = max(0, x)
        TODO: Implement the forward pass.
        """
        self.x = x
        return np.maximum(0,x)

    def backward(self, dout):
        """
        Computes the gradient of the ReLU function.
        TODO: Implement the backward pass.
        Hint: Gradient is 1 for x > 0, otherwise 0.
        """
        
        return dout*(self.x > 0)

class SoftMax(object):
    def forward(self, x):
        """
        Applies the softmax function to the input to obtain output probabilities.
        Formula: softmax(x_i) = exp(x_i) / sum(exp(x_j)) for all j
        TODO: Implement the forward pass using the Max Trick for numerical stability.
        """
        #print(x.shape)
        exp_values = np.exp(x - np.max(x, axis=1, keepdims=True)) # subtract max for numerical stability
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities
        #print(probabilities[:5])
        return probabilities

    def backward(self, dout):
        """
        The backward pass for softmax is often directly integrated with CrossEntropy for simplicity.
        TODO: Keep this in mind when implementing CrossEntropy's backward method.
        """
        return dout

class CrossEntropy(object):
    def forward(self, x, y):
        """
        Computes the CrossEntropy loss between predictions and true labels.
        Formula: L = -sum(y_i * log(p_i)), where p is the softmax probability of the correct class y.
        TODO: Implement the forward pass.
        """

        epsilon = 1e-10
        x = np.clip(x, epsilon, 1.0)
        loss = -np.sum(y * np.log(x), axis=1)  
        return np.mean(loss)

    def backward(self, x, y):
        """
        Computes the gradient of CrossEntropy loss with respect to the input.
        TODO: Implement the backward pass.
        Hint: For softmax output followed by cross-entropy loss, the gradient simplifies to: p - y.
        """
        return x - y
