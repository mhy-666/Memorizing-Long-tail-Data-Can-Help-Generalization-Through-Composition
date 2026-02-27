import torch
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import _LRScheduler
from torch.optim.lr_scheduler import LambdaLR
import numpy as np
import argparse
import os
import matplotlib.pyplot as plt
import torch.nn as nn
from PIL import Image
from collections import defaultdict
import random
import json


def rescale_init(model, scale=1.0):
    for para in model.parameters():
        para.data = para.data*scale
    return model
    
class ZipfToyDataset(Dataset):
    def __init__(self, data, targets, original_targets):
        self.data = data
        self.targets = targets
        self.original_targets = original_targets

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx]
        label = self.targets[idx]
        original_targets = self.original_targets[idx]
        return image, label, original_targets

class TwoLayerNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(TwoLayerNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size, bias=False)

    def forward(self, x):
        final_output = 0
        for i in range(3):
            out = self.fc1(x[:, i*100:(i+1)*100])
            out = self.relu(out)
            out = self.fc2(out)
            final_output += out
        return final_output

class OneLayerNet(nn.Module):
    def __init__(self, input_size, output_size):
        super(OneLayerNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 1, bias=False)

    def forward(self, x):
        final_output = 0
        for i in range(3):
            out = self.fc1(x[:, i*100:(i+1)*100])
            final_output += out
        return final_output

def custom_lr_scheduler(current_step: float, total_steps: float, base_lr: float) -> float:
    """
    Custom learning rate scheduler.
    
    Args:
    current_step (int): Current training step.
    total_steps (int): Total number of training steps.
    base_lr (float): Base learning rate.
    
    Returns:
    float: Current learning rate.
    """
    warmup_steps = int(0.15 * total_steps)
    
    if current_step < warmup_steps:
        # Linear increase from 0 to base_lr in the first 15% of steps
        return (current_step / warmup_steps) * base_lr
    else:
        # Linear decrease from base_lr to 0 in the remaining 85% of steps
        return base_lr * (1 - float(current_step - warmup_steps) / float(total_steps - warmup_steps))


# Evaluate the model
def eval(test_loader, criterion):
    model.eval()
    correct = {i: 0 for i in range(10)}
    total = 0
    total_loss = 0
    with torch.no_grad():
        for packed_data in test_loader:
            if len(packed_data) == 2:
                images, labels = packed_data
            elif len(packed_data) == 3:
                images, labels, original_targets = packed_data
            images = images.to(device)
            labels = labels.to(device)
            labels = labels.unsqueeze(1)
            outputs = model(images)
            # _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            loss = criterion(outputs, labels.float())
            total_loss += loss.item()*labels.size(0)

    
    return (total_loss / total)


# Train the model
def train(num_epochs):
    log_dict = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'train_loss_noise': [], 'train_loss_clean': []}
    for epoch in range(num_epochs):
        total = 0
        correct = 0
        total_loss = 0
        model.train()
        for i, (images, labels, original_targets) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            labels = labels.unsqueeze(1)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels.float())
                  

            # _, predicted = torch.max(outputs.data, 1)
            # print('labels:', labels)
            # print('outputs:', outputs)
            # print('predicted:', predicted)
            total += labels.size(0)
            # correct += (predicted == labels).sum().item()
            total_loss += loss.item()*labels.size(0)


            # print(loss.item())
                
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if scheduler is not None:
                scheduler.step()
                
                # print('learning rate')
                # print(scheduler.get_last_lr())


            # Print the progress
            if (i + 1) % 100 == 0:
                print('Epoch [{}/{}], Step [{}/{}], Train Loss: {:.6f}'.format(
                    epoch + 1, num_epochs, i + 1, len(train_loader), loss.item()))
        
        print('Epoch [{}/{}]'.format(epoch + 1, num_epochs))
        test_loss = eval(test_loader, criterion)
        print('Test loss: {:.6f}'.format(test_loss))
        log_dict['test_loss'].append(test_loss)
        log_dict['train_loss'].append(total_loss / total)

        # if scheduler is not None:
        #     scheduler.step()
        if args.label_noise > 0.0:
            train_loss_noise = eval(train_loader_noise)
            print('Train loss (noise): {:.6f}'.format(train_loss_noise))
            log_dict['train_loss_noise'].append(train_loss_noise)
        
            train_loss_clean = eval(train_loader_clean)
            print('Train loss (clean): {:.6f}'.format(train_loss_clean))
            log_dict['train_loss_clean'].append(train_loss_clean)
        else:
            train_loss_clean = eval(train_loader, criterion)
            print('Train loss (clean): {:.6f}'.format(train_loss_clean))
            log_dict['train_loss_clean'].append(train_loss_clean)

        if epoch in save_ckpt_epochs:
            torch.save(model.state_dict(), path+'model_epoch{}.ckpt'.format(epoch))
        
    # Save the model checkpoint
    torch.save(model.state_dict(), path+'model.ckpt')
    # Save log_dict as numpy file
    np.save(path+'log_dict.npy', log_dict)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ResNet MNIST Training')
    parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    parser.add_argument('--weight_decay', default=0, type=float, help='weight decay')
    parser.add_argument('--batch_size', default=256, type=int, help='batch size')
    parser.add_argument('--num_epochs', default=20, type=int, help='number of epochs')
    parser.add_argument('--job_id', default=None, type=int, help='job id')
    parser.add_argument('--scheduler', default='upanddown', type=str, help='scheduler', choices=['cos', 'multistep', 'fix', 'upanddown'])
    parser.add_argument('--seed', default=42, type=int, help='seed')
    parser.add_argument('--subset_fraction', default=1.0, type=float, help='subset fraction')
    parser.add_argument('--data_aug', default=0, type=int, help='data augmentation', choices=[0,1])
    parser.add_argument('--load_subset_indices_path', default=None, type=str, help='path to load subset indices')
    parser.add_argument('--label_noise', default=0.0, type=float, help='label noise')
    parser.add_argument('--load_label_noise_path', default=None, type=str, help='path to label noise file')
    parser.add_argument('--save_path', default='./outputs/mnist_combinatorial/', type=str, help='path to save')
    parser.add_argument('--init_scale', default=1.0, type=float, help='init scale')
    parser.add_argument('--ckpt_epochs', default='-1', type=str, help='save ckpt epoch, seperate with ,')
    parser.add_argument('--loss_func', default='MSE', type=str, help='loss function, MSE or CrossEntropy')
    parser.add_argument('--optimizer', default='SGD', type=str, help='optimizer', choices=['AdamW', 'Adam', 'SGD'])
    
    num_class = 10
            
    args = parser.parse_args()

    if args.job_id is not None:
        path = args.save_path+'{}/'.format(args.job_id)
    else:
        path = args.save_path
    print('Path: ', path)

    save_ckpt_epochs = args.ckpt_epochs.split(',')
    save_ckpt_epochs = [int(epoch) for epoch in save_ckpt_epochs if epoch != '']
    print('Save ckpt epochs: ', save_ckpt_epochs)

    # Save args in json file
    with open(path+'args.json', 'w') as f:
        json.dump(vars(args), f)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Define the device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)
 
    # load the training dataset
    train_dataset = torch.load('./data/toy_combinatorial_train_dataset_lightertail.pt')

    # load the testing dataset
    test_dataset = torch.load('./data/toy_combinatorial_test_dataset_lightertail_no_powerlaw.pt')


    train_dataset.clean_targets = train_dataset.targets.clone()
    if args.label_noise > 0.0:
        if args.load_label_noise_path is not None:
            label_noise = np.load(args.load_label_noise_path, allow_pickle=True).item()
            print(label_noise['idx'])
            print('load label noise')          
        else:
            label_noise = {}
            label_noise['idx'] = np.random.choice(len(train_dataset.targets), int(args.label_noise*len(train_dataset.targets)), replace=False)
            # make sure flipped label is not true label
            label_noise['label'] = (1+np.random.choice(num_class-1, len(label_noise['idx']), replace=True) + np.array(train_dataset.targets)[label_noise['idx']]) % num_class
            # Save label_noise as numpy file
            np.save(path+'label_noise.npy', label_noise)

        for i in range(len(label_noise['idx'])):
            train_dataset.targets[label_noise['idx'][i]] = label_noise['label'][i]

    if args.label_noise > 0.0:
        train_dataset_noise = torch.utils.data.Subset(train_dataset, label_noise['idx'])
        train_dataset_clean = torch.utils.data.Subset(train_dataset, np.setdiff1d(np.arange(len(train_dataset)), label_noise['idx']))

    # Subset the dataset
    if args.subset_fraction < 1.0:
        if args.load_subset_indices_path is not None:
            subset_indices = np.load(args.load_subset_indices_path, allow_pickle=True).astype(int)
            print('load subset indices ', args.load_subset_indices_path)
        else:
            subset_indices = np.random.choice(len(train_dataset), int(args.subset_fraction*len(train_dataset)), replace=False)
            # Save subset_indices as numpy file
            np.save(path+'subset_indices.npy', subset_indices)
        if args.label_noise > 0.0:
            train_dataset_noise = torch.utils.data.Subset(train_dataset, np.intersect1d(subset_indices, label_noise['idx']))
            train_dataset_clean = torch.utils.data.Subset(train_dataset, np.intersect1d(subset_indices, np.setdiff1d(np.arange(len(train_dataset)), label_noise['idx'])))
            print('train_dataset_noise size', len(train_dataset_noise))
        train_dataset = torch.utils.data.Subset(train_dataset, subset_indices)
    print('train_dataset size', len(train_dataset))
        
        
    # Create the data loaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    if args.label_noise > 0.0:
        train_loader_noise = torch.utils.data.DataLoader(train_dataset_noise, batch_size=args.batch_size, shuffle=False)
        train_loader_clean = torch.utils.data.DataLoader(train_dataset_clean, batch_size=args.batch_size, shuffle=False)


    # Choose experiment parameters
    optimizer_dict = {
    'AdamW': torch.optim.AdamW,
    'Adam': torch.optim.Adam,
    'SGD': torch.optim.SGD
    }

    activation_dict = {
        'ReLU': nn.ReLU,
        'Tanh': nn.Tanh,
        'Sigmoid': nn.Sigmoid,
        'GELU': nn.GELU
    }

    loss_function_dict = {
        'MSE': nn.MSELoss,
        'CrossEntropy': nn.CrossEntropyLoss
    }

    loss_function = args.loss_func   # 'MSE' or 'CrossEntropy'
    optimizer = args.optimizer     # 'AdamW' or 'Adam' or 'SGD'
    weight_decay = args.weight_decay
    lr = args.lr
    initialization_scale = args.init_scale

    activation = 'ReLU'     # 'ReLU' or 'Tanh' or 'Sigmoid' or 'GELU'

    # create loss function
    assert activation in activation_dict, f"Unsupported activation function: {activation}"
    activation_fn = activation_dict[activation]

    # create model

    # model = nn.Linear(300, 1, bias=False)
    model = TwoLayerNet(100, 2000, 1)
    model.to(device)
    model = rescale_init(model, initialization_scale)
    print(model)

    # create optimizer
    assert optimizer in optimizer_dict, f"Unsupported optimizer choice: {optimizer}"
    optimizer = optimizer_dict[optimizer](model.parameters(), lr=lr, weight_decay = weight_decay)
    # optimizer = optimizer_dict[optimizer](model.parameters(), lr=lr)
    print(optimizer)

    # define loss function
    assert loss_function in loss_function_dict
    criterion = loss_function_dict[loss_function]()
    print(criterion)

    # Define the loss function and optimizer
    if args.scheduler == 'cos':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    elif args.scheduler == 'multistep':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15, 50])
    elif args.scheduler == 'fix':
        scheduler = None
    elif args.scheduler == 'upanddown':
        scheduler = LambdaLR(optimizer, lr_lambda=lambda step: custom_lr_scheduler(step, args.num_epochs*len(train_loader), lr) / lr)
    else:
        raise ValueError('Invalid scheduler')

    train(num_epochs=args.num_epochs)