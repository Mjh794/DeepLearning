from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse

import torch
from torch.utils.data import DataLoader

from Part_1.dataset import PalindromeDataset
from Part_1.lstm import LSTM
from Part_1.utils import AverageMeter
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import RMSprop
from torch.optim.lr_scheduler import StepLR
from Part_1.vanilla_rnn import VanillaRNN as RNN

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
def train(model, data_loader, optimizer, criterion, device, max_norm):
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

        #if step % 10 == 0 and output_history:
            #print(f'[{step}/{len(data_loader)}] {losses} {accuracies}')

    return losses.avg, accuracies.avg


@torch.no_grad()
def evaluate(model, data_loader, criterion, device):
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

        #if step % 10 == 0 and output_history:
            #print(f'[{step}/{len(data_loader)}] {losses} {accuracies}')

    return losses.avg, accuracies.avg



def main(model_name='LSTM',input_length=15,input_dim=1,num_classes=10,num_hidden=32,
         batch_size=64,learning_rate=1e-3,max_epoch=60,max_norm=10,data_size=1000,
         portion_train=0.8,plot=True,output_history=True):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if model_name == 'LSTM':
        model = LSTM(input_length, input_dim, num_hidden, num_classes)
    elif model_name == 'RNN':
        model = RNN(input_length, input_dim, num_hidden, num_classes)
    
    model.to(device)


    dataset = PalindromeDataset(input_length, data_size, one_hot=(input_dim > 1))


    train_size = int(len(dataset) * portion_train)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_dloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dloader = DataLoader(val_dataset, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = RMSprop(model.parameters(), lr=learning_rate,weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.5)
    
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    for epoch in range(max_epoch):
        if output_history:
            print(f"Epoch {epoch + 1}/{max_epoch}")

        train_loss, train_acc = train(model, train_dloader, optimizer, criterion, device, max_norm=max_norm)
        val_loss, val_acc = evaluate(model, val_dloader, criterion, device)
        if len(val_accuracies) > 10 and val_acc >= max(val_accuracies):
            torch.save(model.state_dict(), f"{model_name}_{input_length}_{val_acc}.pt")
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        if output_history:
            print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.2%}")
            print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.2%}")
   
        scheduler.step()
       

    print(f'Done training. Final validation accuracy: {val_accuracies[-1]:.2%}, with input length {input_length},model {model_name}')
    if plot:
        plot_results(train_losses, val_losses, train_accuracies, val_accuracies)
    return val_accuracies[-1]


if __name__ == "__main__":
    main(model_name='RNN')
