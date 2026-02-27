import torch
import torchvision
from torchvision import transforms
import numpy as np
import argparse
import json
import torch.nn as nn
from train_combinatorial_mnist_3_channels import ZipfMNISTDataset
from resnet_mnist_models_regression import ResNet18_regression, ResNet18_2_regression, ResNet18_3_regression, ResNet18_4_regression
from collections import defaultdict

# load models and get test&train predictions
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', default=256, type=int, help='batch size')
    parser.add_argument('--job_id', default=None, type=int, help='job id')
    parser.add_argument('--load_path', default='./outputs/', type=str, help='load path')
    parser.add_argument('--train_points', default=5000, type=int, help='train points')
    parser.add_argument('--train_or_test', default=True, type=bool, help='prediction on trainset or testset')

    args = parser.parse_args()

    path = args.load_path+'{}/'.format(args.job_id)
    print('Path: ', path)

    # read args.json file from path
    with open(path+'args.json', 'r') as f:
        args_dict = json.load(f)
        print(args_dict)

    # Define the device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # load subset indices
    subset_indices = np.arange(40000) if args_dict['subset_fraction'] == 1 else np.load(args_dict['load_subset_indices_path'])
    print('Subset indices size: ', subset_indices.shape)

    # load model weights from ckpt file

    model_list_name = ['epoch300']
    # load the training dataset
    train_dataset = torch.load('./data/mnist_combinatorial_train_dataset_lightertail_3_channels_no_randomcrop_specific9.pt')

    # load the testing dataset
    test_dataset = torch.load('/usr/project/newxtmp/xxxx/data/mnist_combinatorial_test_dataset_lightertail_3_channels_no_powerlaw_withnumber9_fixed_no_randomcrop_allother9.pt')
    print("test_dataset size")
    print(len(test_dataset))

    if args_dict['label_noise'] > 0.0:
        train_dataset_noise = torch.utils.data.Subset(train_dataset, label_noise['idx'])
        train_dataset_clean = torch.utils.data.Subset(train_dataset, np.setdiff1d(np.arange(len(train_dataset)), label_noise['idx']))

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    in_subset = np.zeros(len(train_dataset))
    in_subset[subset_indices] = 1

    @torch.no_grad()
    def get_model_prediction(model, data_loader, criterion):
        model.eval()
        # correct = 0
        correct = {i: 0 for i in range(10)}
        orignal_targets_loss = {i: 0 for i in range(10)}
        targets_loss = {i: 0 for i in range(55)}
        orignal_targets_total = {i: 0 for i in range(10)}
        targets_total = {i: 0 for i in range(55)}
        eight_loss = defaultdict(int)
        eight_total = defaultdict(int)
        nine_loss = defaultdict(int)
        nine_total = defaultdict(int)
        test_loss = 0.0
        # total_loss = 0
        total = 0
        predicted_logits = np.empty((0, 1))
        # predicted_values = np.empty((0, )) 
        # true_values = np.empty((0, ))
        with torch.no_grad():
            for packed_data in data_loader:
                if len(packed_data) == 2:
                    images, labels = packed_data
                elif len(packed_data) == 3:
                    images, labels, original_targets = packed_data
                elif len(packed_data) == 4:
                    images, labels, original_targets, original_indices = packed_data
                    
                images = images.to(device)
                labels = labels.to(device)
                labels = labels.unsqueeze(1)
                outputs = model(images)
                # outputs = outputs_list[3]
                # print(outputs_list[0])

                # _, predicted = torch.max(outputs.data, 1)
                # print(outputs.shape)
                # print(labels.shape)
                loss = criterion(outputs, labels.float())
                # print(loss.item())
                # print(original_targets[0].shape)
                # print(labels[0].shape)

                total += labels.size(0)
                print(labels.shape)
                print(outputs.shape)
                for i in range(len(original_targets)):
                    loss_i = criterion(outputs[i], labels[i].float()).item()
                    orignal_targets_loss[original_targets[i][0].item()] += loss_i
                    orignal_targets_loss[original_targets[i][1].item()] += loss_i
                    orignal_targets_loss[original_targets[i][2].item()] += loss_i
                    orignal_targets_total[original_targets[i][0].item()] += 1
                    orignal_targets_total[original_targets[i][1].item()] += 1
                    orignal_targets_total[original_targets[i][2].item()] += 1
                    

                for i in range(len(labels)):
                    targets_loss[labels[i].item()] += criterion(outputs[i], labels[i].float()).item()
                    targets_total[labels[i].item()] += 1
    
                predicted_logits = np.concatenate((predicted_logits, outputs.cpu().numpy()), axis=0)
                test_loss += loss.item()*labels.size(0)

        return predicted_logits, orignal_targets_loss, orignal_targets_total, targets_loss, targets_total, test_loss/total

    pred_dict = {}
    pred_dict['in_subset'] = in_subset
    for model_name in model_list_name:
        print('\nload model:', model_name)
        pred_dict[model_name] = {}
       
        # load model weights from ckpt file
        model = ResNet18_regression()

        if model_name == 'epoch300':
            model.load_state_dict(torch.load(path+'model.ckpt', map_location=device))
        else:
            model.load_state_dict(torch.load(path+'model_'+model_name+'.ckpt', map_location=device))
        model.to(device)

        if args.train_or_test:
            train_pred_logits, orignal_targets_loss, orignal_targets_total, targets_loss, targets_total, train_loss = get_model_prediction(model, train_loader, torch.nn.MSELoss())
            pred_dict[model_name]['train_pred_logits'] = train_pred_logits
            print('Clean loss on whole train set: ', train_loss)
        else:
            
            test_pred_logits, orignal_targets_loss, orignal_targets_total, targets_loss, targets_total, test_loss = get_model_prediction(model, test_loader, torch.nn.MSELoss())
            pred_dict[model_name]['test_pred_logits'] = test_pred_logits
            pred_dict[model_name]['orignal_targets_loss'] = orignal_targets_loss
            pred_dict[model_name]['orignal_targets_total'] = orignal_targets_total
            pred_dict[model_name]['targets_loss'] = targets_loss
            pred_dict[model_name]['targets_total'] = targets_total
            pred_dict[model_name]['test_loss'] = test_loss
            
    if args.train_or_test:
        np.save(path+'predicted_logits.npy', pred_dict)
    else:
        np.save(path+'testset_predicted_logits_withoutsampling_number9.npy', pred_dict)
        