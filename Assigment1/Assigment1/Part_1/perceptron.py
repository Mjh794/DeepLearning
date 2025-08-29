import numpy as np

class Perceptron(object):

    def __init__(self, n_inputs, max_epochs=40, learning_rate=0.01):
        """
        Initializes the perceptron object.
        - n_inputs: Number of inputs.
        - max_epochs: Maximum number of training cycles.
        - learning_rate: Magnitude of weight changes at each training cycle.
        - weights: Initialize weights (including bias).
        """
        self.n_inputs = n_inputs  # Fill in: Initialize number of inputs
        self.max_epochs = max_epochs  # Fill in: Initialize maximum number of epochs
        self.learning_rate = learning_rate  # Fill in: Initialize learning rate
        self.weights = np.zeros(n_inputs + 1)  # Fill in: Initialize weights with zeros 
        
    def forward(self, input_vec):
        """
        Predicts label from input.
        Args:
            input_vec (np.ndarray): Input array of training data, input vec must be all samples
        Returns:
            int: Predicted label (1 or -1) or Predicted lables.
        """
        activation = lambda x : 1 if x > 0 else -1
        return activation(np.dot(input_vec, self.weights[1:]) + self.weights[0])
        
    def train(self, training_inputs, labels):
        """
        Trains the perceptron.
        Args:
            training_inputs (list of np.ndarray): List of numpy arrays of training points.
            labels (np.ndarray): Array of expected output values for the corresponding point in training_inputs.
        """
       
        errors = []

        for j in range(self.max_epochs): 
            """
                What we should do in one epoch ? 
                you are required to write code for 
                1.do forward pass
                2.calculate the error
                3.compute parameters' gradient 
                4.Using gradient descent method to update parameters(not Stochastic gradient descent!,
                please follow the algorithm procedure in "perceptron_tutorial.pdf".)
            """
          
           
            #print(f"Epoch {j+1}\{self.max_epochs} begins.")
            errs = 0
            predicts = []
            gradients_w = []
            gradients_b = []
            for i in range(len(training_inputs)):
                prediction = self.forward(np.array(training_inputs[i]))
                predicts.append(prediction)
                error = labels[i] * prediction
       
                if error < 0:
                    errs+=1
                    gradients_w.append(-labels[i] * training_inputs[i])
                    gradients_b.append(-labels[i])
             
            error_rate_per_epoch = errs / len(training_inputs) 
       
            errors.append(error_rate_per_epoch)
         
            gradient_w = np.sum(gradients_w) / (len(gradients_w) + 1 )
            gradient_b = np.sum(gradients_b) / (len(gradients_b) + 1 )
     
            self.weights[1:]-=gradient_w * self.learning_rate
            self.weights[0]-=gradient_b * self.learning_rate 
       


            
        return errors

               
    def predict(self,testing_inputs,labels):
        """
        Predicts label from input.
        Args:
            input_vec (np.ndarray): Input array of training data, input vec must be all samples
        Returns:
            int: Predicted label (1 or -1) or Predicted lables.
        """
        predictions = []
        correct = 0
        for i in range(len(testing_inputs)):
            predictions.append(self.forward(np.array(testing_inputs[i])))
            if predictions[i] == labels[i]:
                correct  += 1
        accuracy = correct / len(labels)
        print(f"The testing accuracy is {accuracy * 100}%")


   
            
    