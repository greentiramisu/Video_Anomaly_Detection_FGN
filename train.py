import argparse
import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import wandb
import random

from preprocess_data import Save2Npy
from loader import DataGenerator
from model import FusionModel, FusionModel_concat, FusionModel_onlyOPT, FusionModel_onlyRGB

parser = argparse.ArgumentParser()
parser.add_argument('--src_path', type=str)
parser.add_argument('--tar_path', type=str)
parser.add_argument('--num_epochs', type=int)
parser.add_argument('--save_path', type=str)
args=parser.parse_args()


def _train():
    model.train()
    acc_temp = 0
    running_loss = 0
    for i, data in enumerate(train_loader, 0):
    # forward propagation and backpropagation
        inputs, labels = data
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    # calculate accuracy and loss on training set
        pred = torch.argmax(outputs.data, dim = 1)
        label_index = torch.argmax(labels, dim = 1)

        running_loss += loss.item() * inputs.size(0)
        acc_temp += (label_index == pred).sum()

    train_acc = acc_temp / len(train_loader.dataset)
    train_loss = running_loss / len(train_loader.dataset)

    return train_acc, train_loss

def _val():
    model.eval()
    with torch.no_grad():
        running_loss_val = 0
        acc_temp_val =0
        for i, data in enumerate(val_loader, 0):
            inputs, labels = data
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            pred = torch.argmax(outputs.data, dim = 1)
            label_index = torch.argmax(labels, dim = 1)

            acc_temp_val += (label_index == pred).sum()
            running_loss_val += loss.item() * inputs.size(0)

        # calculate accuracy and loss on validation set

        val_acc = acc_temp_val / len(val_loader.dataset)
        val_loss = running_loss_val / len(val_loader.dataset)

    return val_acc, val_loss



if __name__=='__main__':
    source_path = args.src_path
    target_path = args.tar_path

    # convert video to .npy
    for f1 in ['train', 'val']:
        for f2 in ['Fight', 'NonFight']:
            path1 = os.path.join(source_path, f1, f2)
            path2 = os.path.join(target_path, f1, f2)
            Save2Npy(file_dir=path1, save_dir=path2)


    device = torch.device('cuda' if torch.backends.mps.is_available() else 'cpu') #맥이슈...

    model = FusionModel_concat()
    optimizer = optim.SGD(model.parameters(), lr=0.003, momentum=0.9, weight_decay=1e-6, nesterov=True)
    criterion = nn.CrossEntropyLoss()

    trainset_path = '/train'
    validation_path = '/val'
    mounted_directory_path = ''

    # define dataset and dataloader
    train_dataset = DataGenerator(mounted_directory_path + trainset_path, data_augmentation= False, phase = 'train')
    val_dataset = DataGenerator(mounted_directory_path + validation_path, data_augmentation = False, phase = 'train')
    train_loader = DataLoader(train_dataset, batch_size = 4, shuffle = True)
    val_loader = DataLoader(val_dataset, batch_size = 4, shuffle = True)


    seed=0
    random.seed(seed)
    np.random.seed(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    if device =='cuda':
        print('gpu device is using')
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

    wandb.login()
    wandb.init(project='computer vision', name='RWF2000')

    epochs = args.num_epochs
    for epoch in range(epochs):
        # Perform training and validation
        train_acc, train_loss = _train()
        val_acc, val_loss = _val()

        print(f'Train Accuracy: {train_acc:.3f}, Train Loss: {train_loss:.3f}, Validation Accuracy: {val_acc:.3f}, Validation Loss: {val_loss:.3f}')

        # Save the weights
        torch.save(model, os.path.join(args.save_path, f'epoch_{epoch+1}.pt)'))

        # Log the training and validation results
        wandb.log({"train_acc": train_acc, "train_loss": train_loss,
                "val_acc": val_acc, "val_loss": val_loss})