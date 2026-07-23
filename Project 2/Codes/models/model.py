import torch
import torch.nn as nn


class BaseNetwork(nn.Module):
    def __init__(self, block_class, num_classes=10):
        super(BaseNetwork, self).__init__()
        
        # 1. Initial Feature Extractor
        self.initial_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # 2. second Feature Extractor
        self.sec_conv = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # 3. Block 1: Input 64 -> Output 128
        self.layer1 = block_class(64, 128)
        
        # 4. Block 2: Input 128 -> Output 128
        self.layer2 = block_class(128, 128)

        # 5. third conv layer
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
      
        # 6. Block 3: Input 256 -> Output 256
        self.layer3 = block_class(256, 256)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # 7. Classifier
        self.fc = nn.Linear(256, num_classes)

        # 8. Softmax
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.initial_conv(x)
        x = self.sec_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.conv3(x)
        x = self.layer3(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.softmax(x)
        return x



class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        
        # Main path (Conv -> BatchNorm -> ReLU -> Conv -> BatchNorm)
        # padding=1 and stride=1 as per instructions
        self.main_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        
        # Skip connection (Shortcut)
        self.shortcut = nn.Sequential()
        
        # If in_channels and out_channels are different, we need Type 2 (Right image)
        # We use a 1x1 convolution to adjust the channel dimensions to match.
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            )
            
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.main_path(x)
        shortcut_out = self.shortcut(x)
        
        # Element-wise addition
        out += shortcut_out
        
        # Final ReLU applied AFTER the addition
        out = self.relu(out)
        
        return out
    
class BlockB(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(BlockB, self).__init__()
        # Inception blocks usually split the total out_channels among branches.
        # For simplicity, we divid equally

        mid_channel = out_channels // 4
        rem = out_channels - 3*mid_channel # For the case which out_channels is not divisible by 4

        # Branch 1: Pool -> 1x1
        self.branch1 = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, mid_channel, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(mid_channel)
        )

        # Branch 2: 1x1
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channel, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(mid_channel)
        )
        # Branch 3: 1x1 -> 3x3
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(64, mid_channel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(mid_channel)
        )

        # Branch 4: 1x1 -> 3x3 -> 3x3
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(64, 96, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(96, rem, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(rem)
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        # Concatenate along the channel dimension (dim=1)
        return torch.cat([b1, b2, b3, b4], dim=1)
    


class BlockC(nn.Module):
    def __init__(self, in_channels, out_channels, groups=8):
        super(BlockC, self).__init__()
        self.groups = groups
        # Width of each grouped path
        width = out_channels // groups 
        
        # We use a list of modules for the parallel branches
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, width, kernel_size=1, stride=1, padding=0),
                nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(width)
            ) for _ in range(groups)
        ])
        
        # 1x1 conv to merge branches and adjust to out_channels
        self.project = nn.Conv2d(width * groups, out_channels, kernel_size=1, stride=1, padding=0)
        
        # Shortcut connection
        self.shortcut = nn.Sequential(nn.BatchNorm2d(out_channels))
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # Process each branch and store in a list
        branch_outs = [branch(x) for branch in self.branches]
        # Concatenate branches
        out = torch.cat(branch_outs, dim=1)
        out = self.project(out)
        
        # Add residual shortcut
        out += self.shortcut(x)
        return torch.relu(out)