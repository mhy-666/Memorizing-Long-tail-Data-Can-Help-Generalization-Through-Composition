import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks):
        super(ResNet, self).__init__()
        self.in_planes = 64

        # Initial convolution and batch normalization
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # Adaptive pooling to (1, 1) to handle various input sizes
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Fully connected layer for regression (output = 1 value)
        self.fc = nn.Linear(512, 1)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        final_output = 0
        list_output = []
        for i in range(3):
            out = F.relu(self.bn1(self.conv1(x[:, i, :, :].unsqueeze(1))))
            out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)  # Pooling after the first conv layer
            out = self.layer1(out)
            out = self.layer2(out)
            out = self.layer3(out)
            out = self.layer4(out)
            out = self.avgpool(out)  # Adaptive pooling to (1, 1)
            out = torch.flatten(out, 1)  # Flatten to (batch_size, 512)
            out = self.fc(out)  # Final output
            final_output += out
            list_output.append(out)
        list_output.append(final_output)
        return list_output[3]

class ResNet_2(nn.Module):
    def __init__(self, block, num_blocks):
        super(ResNet_2, self).__init__()
        self.in_planes = 64

        # Initial convolution and batch normalization
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # Adaptive pooling to (1, 1) to handle various input sizes
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Fully connected layer for regression (output = 1 value)
        self.fc = nn.Linear(512*3, 1)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        final_output = 0
        list_output = []
        for i in range(3):
            out = F.relu(self.bn1(self.conv1(x[:, i, :, :].unsqueeze(1))))
            out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)  # Pooling after the first conv layer
            out = self.layer1(out)
            out = self.layer2(out)
            out = self.layer3(out)
            out = self.layer4(out)
            out = self.avgpool(out)  # Adaptive pooling to (1, 1)
            out = torch.flatten(out, 1)  # Flatten to (batch_size, 512)
            list_output.append(out)

        # Concatenate along feature dimension (dim=1), output shape: (batch_size, 3 * 512)
        concatenated_output = torch.cat(list_output, dim=1)

        # Pass through the fully connected layer
        final_output = self.fc(concatenated_output)  # Shape: (batch_size, num_classes)

        list_output.append(final_output)
        return list_output[3]

class ResNet_2layer(nn.Module):
    def __init__(self, block, num_blocks):
        super(ResNet_2layer, self).__init__()
        self.in_planes = 64

        # Initial convolution and batch normalization
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # Adaptive pooling to (1, 1) to handle various input sizes
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # 2 layer network for regression (output = 1 value)
        self.fc1 = nn.Linear(512*3, 100, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(100, 1, bias=False)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        final_output = 0
        list_output = []
        for i in range(3):
            out = F.relu(self.bn1(self.conv1(x[:, i, :, :].unsqueeze(1))))
            out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)  # Pooling after the first conv layer
            out = self.layer1(out)
            out = self.layer2(out)
            out = self.layer3(out)
            out = self.layer4(out)
            out = self.avgpool(out)  # Adaptive pooling to (1, 1)
            out = torch.flatten(out, 1)  # Flatten to (batch_size, 512)
            list_output.append(out)

        # Concatenate along feature dimension (dim=1), output shape: (batch_size, 3 * 512)
        
        concatenated_output = torch.cat(list_output, dim=1)

        # Pass through the 2 layer network
        final_output = self.fc1(concatenated_output)
        final_output = self.relu(final_output)
        final_output = self.fc2(final_output)
        list_output.append(final_output)
        return list_output[3]

class ResNet_normal(nn.Module):
    def __init__(self, block, num_blocks):
        super(ResNet_normal, self).__init__()
        self.in_planes = 64

        # Initial convolution and batch normalization
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # Adaptive pooling to (1, 1) to handle various input sizes
        self.avgpool = nn.AdaptiveAvgPool2d((1, 3))

        # Fully connected layer for regression (output = 1 value)
        self.fc = nn.Linear(512*3, 1)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        
        out = F.relu(self.bn1(self.conv1(x)))
        # out = F.relu(self.bn1(self.conv1(x[:, i, :, :].unsqueeze(1))))
        out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)  # Pooling after the first conv layer
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)  # Adaptive pooling to (1, 1)
        out = torch.flatten(out, 1)  # Flatten to (batch_size, 512)
        out = self.fc(out)  # Final output
            
        return out

def ResNet18_regression():
    return ResNet(BasicBlock, [2, 2, 2, 2])

def ResNet18_2_regression():
    return ResNet_2(BasicBlock, [2, 2, 2, 2])

def ResNet18_3_regression():
    return ResNet_2layer(BasicBlock, [2, 2, 2, 2])

def ResNet18_4_regression():
    return ResNet_normal(BasicBlock, [2, 2, 2, 2])

# Example usage:
model = ResNet18_regression()
input_tensor = torch.randn(2, 3, 28, 28)  # Batch size of 1, with 3 channels, 28x28 spatial dimensions
output = model(input_tensor)
# print(output.shape)  # Should return [1, 1] for regression
