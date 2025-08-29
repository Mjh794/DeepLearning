from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse

import torch
from torch.utils.data import DataLoader

from Part_3.dataset import PalindromeDataset
from Part_3.vanilla_rnn import VanillaRNN
from Part_3.utils import AverageMeter
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam,RMSprop
from torch.optim.lr_scheduler import StepLR

import matplotlib.pyplot as plt

def plot_results(train_losses, val_losses, train_accuracies, val_accuracies):
    epochs = range(1, len(train_losses) + 1)


    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, val_losses, label='Test Loss')
    plt.title('Loss vs. Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()


    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, label='Train Accuracy')
    plt.plot(epochs, val_accuracies, label='Test Accuracy')
    plt.title('Accuracy vs. Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()
def train(model, data_loader, optimizer, criterion, device, max_norm,output_history=False):
    model.train()
    losses = AverageMeter("Loss")
    accuracies = AverageMeter("Accuracy")

    for step, (batch_inputs, batch_targets) in enumerate(data_loader):
        batch_inputs, batch_targets = batch_inputs.to(device), batch_targets.to(device)

        
        outputs = model(batch_inputs)
        loss = criterion(outputs, batch_targets)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)

        optimizer.step()
        preds = outputs.argmax(dim=1)
        acc = (preds == batch_targets).float().mean().item()
        losses.update(loss.item(), batch_inputs.size(0))
        accuracies.update(acc, batch_inputs.size(0))

        if step % 10 == 0 and output_history:
            print(f'[{step}/{len(data_loader)}] {losses} {accuracies}')

    return losses.avg, accuracies.avg


@torch.no_grad()
def evaluate(model, data_loader, criterion, device,output_history=False):
    model.eval()
    losses = AverageMeter("Loss")
    accuracies = AverageMeter("Accuracy")

    for step, (batch_inputs, batch_targets) in enumerate(data_loader):
        batch_inputs, batch_targets = batch_inputs.to(device), batch_targets.to(device)
  
        outputs = model(batch_inputs)
        loss = criterion(outputs, batch_targets)

    
        preds = outputs.argmax(dim=1)
        acc = (preds == batch_targets).float().mean().item()

        losses.update(loss.item(), batch_inputs.size(0))
        accuracies.update(acc, batch_inputs.size(0))

        if step % 10 == 0 and output_history:
            print(f'[{step}/{len(data_loader)}] {losses} {accuracies}')

    return losses.avg, accuracies.avg



def main(config=None,input_length=5,input_dim=1,num_classes=10,num_hidden=32,
         batch_size=128,learning_rate=0.001,max_epoch=40,max_norm=10,data_size=1000,
         portion_train=0.8,plot=False,output_history=False):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    
    model = VanillaRNN(input_length, input_dim, num_hidden, num_classes)
    model.to(device)


    dataset = PalindromeDataset(input_length, data_size, one_hot=(input_dim > 1))


    train_size = int(len(dataset) * portion_train)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_dloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dloader = DataLoader(val_dataset, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = RMSprop(model.parameters(), lr=learning_rate,weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=20, gamma=0.1)
    
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    for epoch in range(max_epoch):
        if output_history:
            print(f"Epoch {epoch + 1}/{max_epoch}")

        train_loss, train_acc = train(model, train_dloader, optimizer, criterion, device, max_norm=max_norm, output_history=output_history)
        val_loss, val_acc = evaluate(model, val_dloader, criterion, device, output_history=output_history)

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        if output_history:
            print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.2%}")
            print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.2%}")

        scheduler.step()
    
    print(f'Done training. Final validation accuracy: {val_accuracies[-1]:.2%}, with input length {input_length}')
    if plot:
        plot_results(train_losses, val_losses, train_accuracies, val_accuracies)
    return val_accuracies[-1]



if __name__ == "__main__":

    # Parse training configuration
    parser = argparse.ArgumentParser()

    # Model params
    parser.add_argument('--input_length', type=int, default=5,
                        help='Length of an input sequence')
    parser.add_argument('--input_dim', type=int, default=1,
                        help='Dimensionality of input sequence')
    parser.add_argument('--num_classes', type=int, default=10,
                        help='Dimensionality of output sequence')
    parser.add_argument('--num_hidden', type=int, default=128,
                        help='Number of hidden units in the model')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Number of examples to process in a batch')
    parser.add_argument('--learning_rate', type=float,
                        default=0.0001, help='Learning rate')
    parser.add_argument('--max_epoch', type=int,
                        default=50, help='Number of epochs to run for')
    parser.add_argument('--max_norm', type=float, default=10.0)
    parser.add_argument('--data_size', type=int,
                        default=1000, help='Size of the total dataset')
    parser.add_argument('--portion_train', type=float, default=0.8,
                        help='Portion of the total dataset used for training')

    config = parser.parse_args()
    # Train the model
    for t in range(5,20):
        main(config,input_length=t)
    #main(config=None,input_length=50)
