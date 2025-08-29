from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import numpy as np
import os
from Part_1.pytorch_mlp import MLP
import torch
import time
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import torch.optim.lr_scheduler as LR_scheduler
from tqdm import tqdm


# Default constants
DNN_HIDDEN_UNITS_DEFAULT = '128'
LEARNING_RATE_DEFAULT = 1e-2
MAX_EPOCHS_DEFAULT = 150
EVAL_FREQ_DEFAULT = 10
BATCH_SIZE = 32
INPUT_SIZE = 3 * 32 * 32  
NUM_CLASSES = 10

def accuracy(predictions, targets):
    """
    Computes the prediction accuracy, i.e., the average of correct predictions
    of the network.
    Args:
        predictions: 2D float array of size [number_of_data_samples, n_classes]
        labels: 2D int array of size [number_of_data_samples, n_classes] with one-hot encoding of ground-truth labels
    Returns:
        accuracy: scalar float, the accuracy of predictions.
    """
    predicts = torch.argmax(predictions, dim=1)  
    accuracy = (predicts == targets).float().mean().item()
    return accuracy

def train(hidden_units, learning_rate, max_steps, eval_freq,batch_size=BATCH_SIZE):
    """
    Performs training and evaluation of MLP model.
    NOTE: You should the model on the whole test set each eval_freq iterations.
    """
    # YOUR TRAINING CODE GOES HERE
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    
    transform_train = transforms.Compose([
    #transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

# 加载CIFAR10数据集
    train_dataset = torchvision.datasets.CIFAR10(root='Part_1/CIFAR10', train=True,
                                        download=True, transform=transform_train)
    test_dataset = torchvision.datasets.CIFAR10(root='Part_1/CIFAR10', train=False,
                                       download=True, transform=transform_test)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size,
                                          shuffle=True, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=len(test_dataset),
                                         shuffle=False, num_workers=2)
    
    
    # Model  3 * 32 * 32 , 512 , 256 , 10
    model = MLP(n_inputs=INPUT_SIZE, n_hidden=hidden_units, n_classes=NUM_CLASSES).to(device)  


    criterion = torch.nn.CrossEntropyLoss()  
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate,momentum=0.9, weight_decay=1e-4)
    scheduler = LR_scheduler.MultiStepLR(optimizer, milestones=[30, 45], gamma=0.2)
    train_loss = []
    train_acc  = []
    test_acc = []
    Test_loss = []
    
    print(f"Starting training with {device_name}...")
    start_time = time.time()
    for epoch in range(max_steps):
        model.train()  
        loss_list = []
        acc_list = [] #计算完毕之后就会重置

       
        for batch_idx, (inputs, labels) in enumerate(tqdm(train_loader)):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()  
            #inputs = inputs.transpose(0, 1)
            #print(f'inputs shape : {inputs.shape}')
            #for name, param in model.named_parameters():
                #print(name, param.shape) 
            outputs = model(inputs) 
            loss = criterion(outputs, labels)  
            loss_list.append(loss.item())
            train_accuracy = accuracy(outputs, labels)  
            acc_list.append(train_accuracy)
            loss.backward()  
            optimizer.step()  

        scheduler.step()

        train_loss_per_epoch = sum(loss_list) / len(loss_list)
        train_acc_per_epoch = sum(acc_list) / len(acc_list)
        train_loss.append(train_loss_per_epoch)
        train_acc.append(train_acc_per_epoch)
        

        if (epoch + 1) % eval_freq == 0:
            model.eval()  
            with torch.no_grad():
                for X_test, y_test in test_loader:
                    X_test_pt = torch.tensor(X_test, dtype=torch.float32).to(device)  
                    y_test_pt = torch.tensor(y_test, dtype=torch.long).to(device)
                    test_outputs = model(X_test_pt)  
                    Test_loss.append(criterion(test_outputs, y_test_pt).item())
                    test_accuracy = accuracy(test_outputs, y_test_pt)  
                    test_acc.append(test_accuracy)
            print(f"Epoch {epoch + 1}/{max_steps}, Test Loss: {loss.item():.4f}, Test Accuracy: {test_accuracy:.2%}")


    end_time = time.time()
    print("-----")
    print(f"Training complete. The final accuracy on test set is {test_acc[-1]:.2%}, Training time: {end_time - start_time:.2f} seconds")
    print("-----")
    
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(train_loss, color='orange', label='Train_Loss')
    plt.plot(Test_loss, color='blue', label='Test_Loss')
    plt.title('MLP : Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid()
    #plt.xticks(range(len(loss_list)))    
    plt.legend() 
    #plt.savefig(f'Training_loss_{batch_size}.png')  

    plt.subplot(1, 2, 2)
    plt.plot(train_acc, color='orange', label='Train_Accuracy')
    plt.plot(test_acc, color='blue', label='Test_Accuracy')
    plt.title('MLP : accuracy Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    #plt.xticks(range(len(acc_list)))    
    plt.legend() 
    plt.grid()
    plt.tight_layout()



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
    
    train(FLAGS.dnn_hidden_units, FLAGS.learning_rate, FLAGS.max_steps, FLAGS.eval_freq)

if __name__ == '__main__':
    main()


    