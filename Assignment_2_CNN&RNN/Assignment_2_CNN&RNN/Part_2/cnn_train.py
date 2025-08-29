from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import numpy as np
import os
from Part_2.cnn_model import CNN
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
LEARNING_RATE_DEFAULT = 1e-4
BATCH_SIZE_DEFAULT = 32
MAX_EPOCHS_DEFAULT = 5000
EVAL_FREQ_DEFAULT = 500
OPTIMIZER_DEFAULT = 'ADAM'

FLAGS = None

def accuracy(predictions, labelss):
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
    accuracy = (predicts == labelss).float().mean().item()
    return accuracy
 

def train(learning_rate, max_steps, eval_freq,batch_size=BATCH_SIZE_DEFAULT):
    """
    Performs training and evaluation of MLP model.
    NOTE: You should the model on the whole test set each eval_freq iterations.
    """
    # YOUR TRAINING CODE GOES HERE
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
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
    
    model = CNN().to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,weight_decay=1e-5)
    scheduler = LR_scheduler.StepLR(optimizer, step_size=10, gamma=0.2)
    train_loss = []
    train_acc  = []
    test_acc = []
    test_loss = []
    
    print(f"Starting training with {device_name}...")
    start_time = time.time()
    for epoch in range(max_steps):
        model.train()
        loss_list = []
        acc_list = []

        for batch_idx, (inputs, labels) in enumerate(tqdm(train_loader)):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss_list.append(loss.item())
            train_accuracy = accuracy(outputs, labels)  
            acc_list.append(train_accuracy)
            loss.backward()
            optimizer.step()
            #if batch_idx % eval_freq == 0:
                #print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.4f}'.format(
                #epoch, batch_idx * len(inputs), len(train_loader.dataset),
                #100. * batch_idx / len(train_loader), loss.item()))
                #train_loss.append(loss.item())
                #train_acc.append(accuracy(output, labels))
                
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
                    testloss = criterion(test_outputs, y_test_pt)
                    test_loss.append(testloss.item())
                    test_accuracy = accuracy(test_outputs, y_test_pt)  
                    test_acc.append(test_accuracy)
            print(f"Epoch {epoch + 1}/{max_steps}, Test Loss: {loss.item():.4f}, Test Accuracy: {test_accuracy:.2%}")
        #for batch_idx, (inputs, labels) in enumerate(test_loader):            
           #inputs, labels = inputs.to(device), labels.to(device)
            #output = model(inputs)
            #loss = criterion(output, labels)
            #if batch_idx % eval_freq == 0:
                #print('Test Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                #epoch, batch_idx * len(inputs), len(test_loader.dataset),
                #100. * batch_idx / len(test_loader), loss.item()))
                #test_loss.append(loss.item())
                #test_acc.append(accuracy(output, labels))
    end_time = time.time()
    print("-----")
    print(f"Training complete. The final accuracy on test set is {test_acc[-1]:.2%}, Training time: {end_time - start_time:.2f} seconds")
    print("-----")
    
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(train_loss, color='orange', label='Train_Loss')
    plt.plot(test_loss, color='blue', label='Test_Loss')
    plt.title('CNN : Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid()
    #plt.xticks(range(len(loss_list)))    
    plt.legend() 
    #plt.savefig(f'Training_loss_{batch_size}.png')  

    plt.subplot(1, 2, 2)
    plt.plot(train_acc, color='orange', label='Train_Accuracy')
    plt.plot(test_acc, color='blue', label='Test_Accuracy')
    plt.title('CNN : accuracy Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    #plt.xticks(range(len(acc_list)))    
    plt.legend() 
    plt.grid()
    plt.tight_layout()
    #plt.savefig(f'Training_accuracy_{batch_size}.png')  

    #plt.figure(figsize=(13, 6))
    #plt.plot(test_acc,  linestyle='-', color='blue', label='Test_Accuracy')
    #plt.title('CNN : Testing accuracy per 5 Epochs')
    #plt.xlabel('5 Epochs')
    #plt.ylabel('Testing_Accuracy')
    #plt.xticks(range(len(test_acc)))    
    #plt.legend() 
    #plt.savefig(f'Testing_accuracy_{batch_size}.png')

    
    






def main():
    """
    Main function
    """
    train()

if __name__ == '__main__':
  # Command line arguments
  parser = argparse.ArgumentParser()
  parser.add_argument('--learning_rate', type = float, default = LEARNING_RATE_DEFAULT,
                      help='Learning rate')
  parser.add_argument('--max_steps', type = int, default = MAX_EPOCHS_DEFAULT,
                      help='Number of steps to run trainer.')
  parser.add_argument('--batch_size', type = int, default = BATCH_SIZE_DEFAULT,
                      help='Batch size to run trainer.')
  parser.add_argument('--eval_freq', type=int, default=EVAL_FREQ_DEFAULT,
                        help='Frequency of evaluation on the test set')
  #parser.add_argument('--data_dir', type = str, default = DATA_DIR_DEFAULT,
                      #help='Directory for storing input data')
  FLAGS, unparsed = parser.parse_known_args()

  main()