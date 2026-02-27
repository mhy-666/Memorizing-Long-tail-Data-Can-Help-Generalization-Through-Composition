import torch
import torchvision
from torchvision import transforms
import numpy as np
import argparse
import json
import torch.nn as nn
from train_combinatorial_gaussian_mixtures import ZipfToyDataset
from train_combinatorial_gaussian_mixtures import TwoLayerNet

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
    train_dataset = torch.load('./data/toy_combinatorial_train_dataset_lightertail.pt')

    # load the testing dataset
    test_dataset = torch.load('./data/toy_combinatorial_test_dataset_lightertail_no_powerlaw_withnumber9(not in training set).pt')
    print("test_dataset size")
    print(len(test_dataset))

    if args_dict['label_noise'] > 0.0:
        train_dataset_noise = torch.utils.data.Subset(train_dataset, label_noise['idx'])
        train_dataset_clean = torch.utils.data.Subset(train_dataset, np.setdiff1d(np.arange(len(train_dataset)), label_noise['idx']))

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    in_subset = np.zeros(len(train_dataset))
    in_subset[subset_indices] = 1
    # model's prediction
    @torch.no_grad()
    def get_model_prediction(model, data_loader, criterion):
        model.eval()
        # correct = 0
        correct = {i: 0 for i in range(10)}
        orignal_targets_loss = {i: 0 for i in range(10)}
        targets_loss = {i: 0 for i in range(28)}
        orignal_targets_total = {i: 0 for i in range(10)}
        targets_total = {i: 0 for i in range(28)}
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
                images = images.to(device)
                labels = labels.to(device)
                labels = labels.unsqueeze(1)
                outputs = model(images)
                # _, predicted = torch.max(outputs.data, 1)
                # print(outputs.shape)
                # print(labels.shape)
                loss = criterion(outputs, labels.float())
                # print(loss.item())
                # print(original_targets[0].shape)
                # print(labels[0].shape)

                total += labels.size(0)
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

            # print(predicted_logits.shape, predicted_logits[:10])
        return orignal_targets_loss, orignal_targets_total, targets_loss, targets_total, test_loss/total, predicted_logits

    pred_dict = {}
    pred_dict['in_subset'] = in_subset
    for model_name in model_list_name:
        print('\nload model:', model_name)
        pred_dict[model_name] = {}
       
        # load model weights from ckpt file
        model = model = TwoLayerNet(100, 2000, 1)
        # model = nn.Linear(300, 1, bias=False)
        if model_name == 'epoch300':
            model.load_state_dict(torch.load(path+'model.ckpt', map_location=device))
        else:
            model.load_state_dict(torch.load(path+'model_'+model_name+'.ckpt', map_location=device))
        model.to(device)

        if args.train_or_test:
            orignal_targets_loss, orignal_targets_total, targets_loss, targets_total, train_loss, train_pred_logits = get_model_prediction(model, train_loader, torch.nn.MSELoss())
            pred_dict[model_name]['train_pred_logits'] = train_pred_logits
            print('Clean loss on whole train set: ', train_loss)

        else:
            orignal_targets_loss, orignal_targets_total, targets_loss, targets_total, test_loss, test_pred_logits = get_model_prediction(model, test_loader, torch.nn.MSELoss())
            
            pred_dict[model_name]['orignal_targets_loss'] = orignal_targets_loss
            pred_dict[model_name]['orignal_targets_total'] = orignal_targets_total
            pred_dict[model_name]['targets_loss'] = targets_loss
            pred_dict[model_name]['targets_total'] = targets_total
            pred_dict[model_name]['test_loss'] = test_loss

    if args.train_or_test:
        np.save(path+'predicted_logits.npy', pred_dict)
    else:
        np.save(path+'testset_predicted_logits_number9(not in training set).npy', pred_dict)
        