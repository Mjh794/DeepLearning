import argparse
import numpy as np
from Part_2.mlp_numpy import MLP  
from Part_2.modules import CrossEntropy
from sklearn.datasets import make_moons  
# Import function to split dataset into training and test sets
from sklearn.model_selection import train_test_split 
# Import function to calculate accuracy score
from sklearn.metrics import accuracy_score  
import matplotlib.pyplot as plt
import time

# Default constants
DNN_HIDDEN_UNITS_DEFAULT = '20'
LEARNING_RATE_DEFAULT = 1e-2
MAX_EPOCHS_DEFAULT = 100 # adjust if you use batch or not
EVAL_FREQ_DEFAULT = 5
BATCH_SIZE = 1

def get_accuracy(predictions, targets):
    """
    Computes the prediction accuracy, i.e., the percentage of correct predictions.
    
    Args:
        predictions: 2D float array of size [number_of_data_samples, n_classes]
        targets: 2D int array of size [number_of_data_samples, n_classes] with one-hot encoding
    
    Returns:
        accuracy: scalar float, the accuracy of predictions as a percentage.
    """
    # TODO: Implement the accuracy calculation
    # Hint: Use np.argmax to find predicted classes, and compare with the true classes in targets
    predicted= np.argmax(predictions, axis=1)
    truth = np.argmax(targets, axis=1)
    correct_predictions = np.sum(predicted == truth)
    accuracy = (correct_predictions / targets.shape[0]) * 100.0
    return accuracy



def train(dnn_hidden_units, learning_rate, max_steps, eval_freq,batch_size):
    """
    Performs training and evaluation of MLP model.
    
    Args:
        dnn_hidden_units: Comma separated list of number of units in each hidden layer
        learning_rate: Learning rate for optimization
        max_steps: Number of epochs to run trainer
        eval_freq: Frequency of evaluation on the test set
        NOTE: Add necessary arguments such as the data, your model...
    """
    # TODO: Load your data here
    X, y = make_moons(n_samples=1000, shuffle=True, noise=0.2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=42)
    # One-hot encode the labels
    y_train = np.array([[0,1] if i == 0 else [1,0] for i in y_train])
    y_test = np.array([[0,1] if i == 0 else [1,0] for i in y_test])
    
    #batch process
    X_batches = np.array_split(X_train, np.ceil(X_train.shape[0] / batch_size))
    y_batches = np.array_split(y_train, np.ceil(y_train.shape[0] / batch_size))

    # TODO: Initialize your MLP model and loss function (CrossEntropy) here
    model = MLP(X_train.shape[1], dnn_hidden_units, 2,learning_rate)
    loss_fn = CrossEntropy()
    loss_list = []
    acc_list = []
    test_acc = []
    start_time = time.time()
    for step in range(max_steps):
        # TODO: Implement the training loop
        # 1. Forward pass
        # 2. Compute loss
        # 3. Backward pass (compute gradients)
        # 4. Update weights


        for i in range(len(X_batches)):
            X_batch = X_batches[i]
            y_batch = y_batches[i]
            output = model.forward(X_batch)
            model.backward(loss_fn.backward(output, y_batch))
            #training_accuracy = get_accuracy(output, y_batch)
            #loss = loss_fn.forward(output, y_batch)
            #print(f"Step: {step}, Training loss: {loss}, Training Accuracy: {training_accuracy}")
            
            #loss_list.append(loss)
        
        #每个epoch的平均训练loss和准确率
        avg_loss = loss_fn.forward(model.forward(X_train), y_train)
        avg_accuracy = get_accuracy(model.forward(X_train), y_train)
        print(f"Step: {step}\{max_steps}, Training_Loss: {avg_loss}, Training_Accuracy: {avg_accuracy}%")
        loss_list.append(avg_loss)
        acc_list.append(avg_accuracy)

        if step % eval_freq == 0 or step == max_steps - 1:
            # TODO: Evaluate the model on the test set
            # 1. Forward pass on the test set
            # 2. Compute loss and accuracy
            predicts = model.forward(X_test)
            test_loss = loss_fn.forward(predicts, y_test)
            test_accuracy = get_accuracy(predicts, y_test)
            test_acc.append(test_accuracy)
            print("-----")
            print(f"Test result: Step: {step}\{max_steps}, Test_Loss: {test_loss}, Test_Accuracy: {test_accuracy}%")
            print("-----")
        
        #if step % eval_freq == 0 or step == max_steps - 1:
            # TODO: Evaluate the model on the test set
            # 1. Forward pass on the test set
            # 2. Compute loss and accuracy
            #predicts = model.forward(X_test)
            #loss = loss_fn.forward(predicts, y_test)
            #accuracy = get_accuracy(predicts, y_test)
            
            #print(f"Step: {step}, Loss: {loss}, Accuracy: {accuracy}")
    #
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Training complete! The final accuracy on test set is {test_acc[-1]}% , with time in {elapsed_time} seconds")
    plt.figure(figsize=(13, 6))
    plt.plot(loss_list, marker='o', linestyle='-', color='red', label='Loss')
    plt.title('Training Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Training_Loss')
    #plt.xticks(range(len(loss_list)))    
    plt.legend() 
    plt.savefig(f'Training_loss_{batch_size}.png')  

    plt.figure(figsize=(13, 6))
    plt.plot(acc_list, marker='o', linestyle='-', color='green', label='Train_Accuracy')
    plt.title('Training accuracy Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Training_Accuracy')
    #plt.xticks(range(len(acc_list)))    
    plt.legend() 
    plt.savefig(f'Training_accuracy_{batch_size}.png')  

    plt.figure(figsize=(13, 6))
    plt.plot(test_acc, marker='o', linestyle='-', color='blue', label='Test_Accuracy')
    plt.title('Testing accuracy per 5 Epochs')
    plt.xlabel('5 Epochs')
    plt.ylabel('Testing_Accuracy')
    #plt.xticks(range(len(test_acc)))    
    plt.legend() 
    plt.savefig(f'Testing_accuracy_{batch_size}.png') 


def main():
    """
    Main function.
    """
    # Parsing command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--dnn_hidden_units', type=str, default=DNN_HIDDEN_UNITS_DEFAULT,
                        help='Comma separated list of number of units in each hidden layer')
    parser.add_argument('--learning_rate', type=float, default=LEARNING_RATE_DEFAULT,
                        help='Learning rate')
    parser.add_argument('--max_steps', type=int, default=MAX_EPOCHS_DEFAULT,
                        help='Number of epochs to run trainer')
    parser.add_argument('--eval_freq', type=int, default=EVAL_FREQ_DEFAULT,
                        help='Frequency of evaluation on the test set')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                        help='batch size of stochastic gradient descent') 
    FLAGS = parser.parse_known_args()[0]
    
    train(FLAGS.dnn_hidden_units, FLAGS.learning_rate, FLAGS.max_steps, FLAGS.eval_freq,FLAGS.batch_size)

if __name__ == '__main__':
    main()
