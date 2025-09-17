import torch
import torch.nn as nn
import torch.nn.functional as F

#1 - Baseline
class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()

        self.relu=nn.ReLU(inplace=True)

        ## Hint: Please refer to above table for constructing layers
        # Construct block of RGB layers which takes RGB channel(3) as input
        # (64 x 224 x 224 x 3)의 input이 될듯.

        self.convbox1_1 = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox1_2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox1_3 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox2_1 = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox2_2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox2_3 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        # Construct merging Block

        self.convbox3_1 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 2))
        )

        self.convbox3_2 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 2))
        )

        self.convbox3_3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 3))
        )

        # Fully Connected Layers
        self.fc1 = nn.Linear(128, 128) #768 -> 128
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 2)

        # Initialize weights
        self.__init_weight()

    def forward(self, x): #([1, 64, 224, 224, 5])
        x = x.transpose(2,4) #([1, 64, 5, 224, 224])
        x = x.transpose(3,4) #([1, 64, 5, 224, 224])
        x = x.transpose(1,2) #([1, 5, 64, 224, 224]) - 1/RGB&OpticalFlow/Frame/Width/Height
        rgb = x[:,:3,:,:,:] #([1, 3, 64, 224, 224])
        opt = x[:,3:5,:,:,:] #([1, 2, 64, 224, 224])

        # Pass through the RGB data through the blocks of RGB layers
        rgb = self.convbox1_1(rgb)
        rgb = self.convbox1_2(rgb)
        rgb = self.convbox1_3(rgb)
        rgb = self.convbox1_3(rgb) #(for faster calculation...)

        # Pass through the optical flow data through the blocks of RGB layers
        opt = self.convbox2_1(opt)
        opt = self.convbox2_2(opt)
        opt = self.convbox2_3(opt)
        opt = self.convbox2_3(opt) #(for faster calculation...)

        # Fuse by performing elementwise multiplication of rgb and opt tensors.
        fused = torch.mul(rgb, opt)
        # Perform maxpooling of fused
        fused = F.max_pool3d(fused, kernel_size = (8, 1, 1))

        # Pass through the fused data into merging block
        merged = self.convbox3_1(fused)
        merged = self.convbox3_2(merged)
        merged = self.convbox3_3(merged)

        # Fully Connected Layers
        x = merged.view(merged.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)

        return x

    def __init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') #아마도...?


#2 - onlyRGB
class FusionModel_onlyRGB(nn.Module):
    def __init__(self):
        super(FusionModel_onlyRGB, self).__init__()

        self.relu=nn.ReLU(inplace=True)

        ## Hint: Please refer to above table for constructing layers
        # Construct block of RGB layers which takes RGB channel(3) as input
        # (64 x 224 x 224 x 3)의 input이 될듯.

        self.convbox1_1 = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox1_2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox1_3 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        # Construct merging Block

        self.convbox3_1 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 2))
        )

        self.convbox3_2 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 2))
        )

        self.convbox3_3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 3))
        )

        # Fully Connected Layers
        self.fc1 = nn.Linear(128, 128) #768 -> 128
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 2)

        # Initialize weights
        self.__init_weight()

    def forward(self, x): #([1, 64, 224, 224, 5])
        x = x.transpose(2,4) #([1, 64, 5, 224, 224])
        x = x.transpose(3,4) #([1, 64, 5, 224, 224])
        x = x.transpose(1,2) #([1, 5, 64, 224, 224]) - 1/RGB&OpticalFlow/Frame/Width/Height
        rgb = x[:,:3,:,:,:] #([1, 3, 64, 224, 224])

        # Pass through the RGB data through the blocks of RGB layers
        rgb = self.convbox1_1(rgb)
        rgb = self.convbox1_2(rgb)
        rgb = self.convbox1_3(rgb)
        rgb = self.convbox1_3(rgb)

        # Fuse by performing elementwise multiplication of rgb and opt tensors.
        #fused = torch.mul(rgb, opt)
        # Perform maxpooling of fused
        fused = F.max_pool3d(rgb, kernel_size = (8, 1, 1))

        # Pass through the fused data into merging block
        merged = self.convbox3_1(fused)
        merged = self.convbox3_2(merged)
        merged = self.convbox3_3(merged)

        # Fully Connected Layers
        x = merged.view(merged.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)

        return x

    def __init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') #아마도...?

#3 - onlyOpticalFlow
class FusionModel_onlyOPT(nn.Module):
    def __init__(self):
        super(FusionModel_onlyOPT, self).__init__()

        self.relu=nn.ReLU(inplace=True)

        self.convbox2_1 = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox2_2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox2_3 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        # Construct merging Block

        self.convbox3_1 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 2))
        )

        self.convbox3_2 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 2))
        )

        self.convbox3_3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 3))
        )

        # Fully Connected Layers
        self.fc1 = nn.Linear(128, 128) #768 -> 128
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 2)

        # Initialize weights
        self.__init_weight()

    def forward(self, x): #([1, 64, 224, 224, 5])
        x = x.transpose(2,4) #([1, 64, 5, 224, 224])
        x = x.transpose(3,4) #([1, 64, 5, 224, 224])
        x = x.transpose(1,2) #([1, 5, 64, 224, 224]) - 1/RGB&OpticalFlow/Frame/Width/Height
        opt = x[:,3:5,:,:,:] #([1, 2, 64, 224, 224])


        # Pass through the optical flow data through the blocks of RGB layers
        opt = self.convbox2_1(opt)
        opt = self.convbox2_2(opt)
        opt = self.convbox2_3(opt)
        opt = self.convbox2_3(opt)

        # Fuse by performing elementwise multiplication of rgb and opt tensors.
        #fused = torch.mul(rgb, opt)
        # Perform maxpooling of fused
        fused = F.max_pool3d(opt, kernel_size = (8, 1, 1))

        # Pass through the fused data into merging block
        merged = self.convbox3_1(fused)
        merged = self.convbox3_2(merged)
        merged = self.convbox3_3(merged)

        # Fully Connected Layers
        x = merged.view(merged.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)

        return x

    def __init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') #아마도...?


#4 - concat
class FusionModel_concat(nn.Module):
    def __init__(self):
        super(FusionModel_concat, self).__init__()

        self.relu=nn.ReLU(inplace=True)

        self.convbox1_1 = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox1_2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox1_3 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        # Construct block of optical flow layers which takes the optical flow channel(2) as input
        # (64 x 224 x 224 x 2)의 input이 된다아.

        self.convbox2_1 = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox2_2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        self.convbox2_3 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (1, 2, 2))
        )

        # Construct merging Block

        self.convbox3_1 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 2))
        )

        self.convbox3_2 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 2))
        )

        self.convbox3_3 = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size = (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size = (2, 2, 3))
        )

        # Fully Connected Layers
        self.fc1 = nn.Linear(256, 128) #256 for concated
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 2)

        # Initialize weights
        self.__init_weight()

    def forward(self, x): #([1, 64, 224, 224, 5])
        x = x.transpose(2,4) #([1, 64, 5, 224, 224])
        x = x.transpose(3,4) #([1, 64, 5, 224, 224])
        x = x.transpose(1,2) #([1, 5, 64, 224, 224]) - 1/RGB&OpticalFlow/Frame/Width/Height
        rgb = x[:,:3,:,:,:] #([1, 3, 64, 224, 224])
        opt = x[:,3:5,:,:,:] #([1, 2, 64, 224, 224])

        # Pass through the RGB data through the blocks of RGB layers
        rgb = self.convbox1_1(rgb)
        rgb = self.convbox1_2(rgb)
        rgb = self.convbox1_3(rgb)
        rgb = self.convbox1_3(rgb) #(for faster calculation...)

        # Pass through the optical flow data through the blocks of RGB layers
        opt = self.convbox2_1(opt)
        opt = self.convbox2_2(opt)
        opt = self.convbox2_3(opt)
        opt = self.convbox2_3(opt) #(for faster calculation...)

        # Fuse by performing elementwise multiplication of rgb and opt tensors.
        concated = torch.cat([rgb, opt], dim = 1)
        # Perform maxpooling of fused
        concated = F.max_pool3d(concated, kernel_size = (8, 1, 1))

        # Pass through the fused data into merging block
        merged = self.convbox3_1(concated)
        merged = self.convbox3_2(merged)
        merged = self.convbox3_3(merged)

        # Fully Connected Layers
        x = merged.view(merged.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)

        return x

    def __init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') #아마도...?