import torch

import torch.nn as nn

from vies.methods.colorization.vcgan.networks.network_module import *

def conv3x3(in_planes, out_planes, stride = 1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size = 3, stride = stride, padding = 1, bias = False)

def conv1x1(in_planes, out_planes, stride = 1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size = 1, stride = stride, bias = False)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride = 1, downsample = None, norm_layer = None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.InstanceNorm2d
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace = True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride = 1, downsample = None, norm_layer = None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.InstanceNorm2d
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = norm_layer(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = norm_layer(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.lrelu = nn.LeakyReLU(0.2, inplace = True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.lrelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.lrelu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.lrelu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes = 1000, zero_init_residual = False, norm_layer = None):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.InstanceNorm2d
        self.inplanes = 64
        self.begin = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size = 7, stride = 1, padding = 3, bias = False),
            nn.LeakyReLU(0.2, inplace = True),
            nn.Conv2d(64, 64, kernel_size = 4, stride = 2, padding = 1, bias = False),
            norm_layer(64),
            nn.LeakyReLU(0.2, inplace = True),
            nn.Conv2d(64, 64, kernel_size = 4, stride = 2, padding = 1, bias = False),
            norm_layer(64),
            nn.LeakyReLU(0.2, inplace = True)
        )

        self.layer1 = self._make_layer(block, 64, layers[0], norm_layer = norm_layer)
        self.layer2 = self._make_layer(block, 128, layers[1], stride = 2, norm_layer = norm_layer)
        self.layer3 = self._make_layer(block, 256, layers[2], stride = 2, norm_layer = norm_layer)
        self.layer4 = self._make_layer(block, 512, layers[3], stride = 2, norm_layer = norm_layer)

        self.last = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size = 3, stride = 1, padding = 1, bias = False),
            nn.LeakyReLU(0.2, inplace = True)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode = 'fan_out', nonlinearity = 'relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride = 1, norm_layer = None):
        if norm_layer is None:
            norm_layer = nn.InstanceNorm2d
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, norm_layer = norm_layer))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.begin(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.last(x)

        return x

class SecondStageNet(nn.Module):
    def __init__(self, config):
        super(SecondStageNet, self).__init__()
        # Global feature extraction part of pre-trained ResNet-50 network
        self.fenet = ResNet(Bottleneck, [3, 4, 6, 3])
        self.fenet2 = ResNet(Bottleneck, [3, 4, 6, 3])
        # 1 * 1 convolution block for making more channels
        self.begin = Conv2dLayer(config.in_channels, config.start_channels, 7, 1, 3, pad_type = config.pad, activation = config.activ_g, norm = 'none')
        # Down sampling part of generator
        self.down1 = Conv2dLayer(config.start_channels, config.start_channels * 2, 4, 2, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.down2 = Conv2dLayer(config.start_channels * 2, config.start_channels * 4, 4, 2, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.down3 = Conv2dLayer(config.start_channels * 4, config.start_channels * 8, 4, 2, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.down4 = Conv2dLayer(config.start_channels * 8, config.start_channels * 16, 4, 2, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.down5 = Conv2dLayer(config.start_channels * 16, config.start_channels * 16, 4, 2, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.down6 = Conv2dLayer(config.start_channels * 48, config.start_channels * 16, 4, 2, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        # Up sampling part of generator
        self.up1 = TransposeConv2dLayer(config.start_channels * 16, config.start_channels * 16, 3, 1, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.a1 = Self_Attn_FM(config.start_channels * 16)
        self.up2 = TransposeConv2dLayer(config.start_channels * 32, config.start_channels * 16, 3, 1, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.a2 = Self_Attn_FM(config.start_channels * 16)
        self.up3 = TransposeConv2dLayer(config.start_channels * 32, config.start_channels * 8, 3, 1, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.a3 = Self_Attn_FM(config.start_channels * 8)
        self.up4 = TransposeConv2dLayer(config.start_channels * 16, config.start_channels * 4, 3, 1, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.up5 = TransposeConv2dLayer(config.start_channels * 8, config.start_channels * 2, 3, 1, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        self.up6 = TransposeConv2dLayer(config.start_channels * 4, config.start_channels, 3, 1, 1, pad_type = config.pad, activation = config.activ_g, norm = config.norm)
        # Output convolution block for Main Colorization Network
        self.final = Conv2dLayer(config.start_channels * 2, config.out_channels, 7, 1, 3, pad_type = config.pad, activation = 'tanh', norm = 'none')

    def forward(self, x, x_last):
        # Grayscale
        l = x[:, [0], :, :]
        # Pre-processing input grayscale images
        d0 = self.begin(l)                                      # out: batch * 32 * 256 * 256
        # U-Net generator with skip connections from encoder to decoder
        d1 = self.down1(d0)                                     # out: batch * 64 * 128 * 128
        d2 = self.down2(d1)                                     # out: batch * 128 * 64 * 64
        d3 = self.down3(d2)                                     # out: batch * 256 * 32 * 32
        d4 = self.down4(d3)                                     # out: batch * 512 * 16 * 16
        d5 = self.down5(d4)                                     # out: batch * 512 * 8 * 8

        global_features = self.fenet(x)                         # out: batch * 512 * 8 * 8
        global_features2 = self.fenet2(x_last)                  # out: batch * 512 * 8 * 8
        d5_ = torch.cat((d5, global_features, global_features2), 1)               # out: batch * (1536 = 512 + 512) * 8 * 8

        d6 = self.down6(d5_)                                    # out: batch * 512 * 4 * 4
        # Decoder
        u1 = self.up1(d6)                                       # out: batch * 512 * 8 * 8
        u1 = self.a1(u1)
        u1 = torch.cat((u1, d5), 1)                             # out: batch * (1024 = 512 + 512) * 8 * 8
        u2 = self.up2(u1)                                       # out: batch * 512 * 16 * 16
        u2 = self.a2(u2)
        u2 = torch.cat((u2, d4), 1)                             # out: batch * (1024 = 512 + 512) * 16 * 16
        u3 = self.up3(u2)                                       # out: batch * 256 * 32 * 32
        u3 = self.a3(u3)
        u3 = torch.cat((u3, d3), 1)                             # out: batch * (512 = 256 + 256) * 32 * 32
        u4 = self.up4(u3)                                       # out: batch * 128 * 64 * 64
        u4 = torch.cat((u4, d2), 1)                             # out: batch * (256 = 128 + 128) * 64 * 64
        u5 = self.up5(u4)                                       # out: batch * 64 * 128 * 128
        u5 = torch.cat((u5, d1), 1)                             # out: batch * (128 = 64 + 64) * 128 * 128
        u6 = self.up6(u5)                                       # out: batch * 32 * 256 * 256
        u6 = torch.cat((u6, d0), 1)                             # out: batch * (64 = 32 + 32) * 256 * 256
        # Colorization output
        x = self.final(u6)                                      # out: batch * 3 * 256 * 256

        return x
