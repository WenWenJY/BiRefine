import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, dilation=1):
        super(Conv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias,
                              dilation=dilation)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class UpConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super(UpConv2d, self).__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DoubleConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super(DoubleConv2d, self).__init__()
        self.conv1 = Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias)
        self.conv2 = Conv2d(out_channels, out_channels, kernel_size, stride, padding, bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class AttentionGroup(nn.Module):
    def __init__(self, num_channels):
        super(AttentionGroup, self).__init__()
        # 修复：补全 out_channels=num_channels
        self.conv1 = Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv2 = Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv3 = Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv_1x1 = nn.Conv2d(num_channels, 3, kernel_size=1)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        s = torch.softmax(self.conv_1x1(x), dim=1)

        att = s[:,0,:,:].unsqueeze(1) * x1 + s[:,1,:,:].unsqueeze(1) * x2 \
            + s[:,2,:,:].unsqueeze(1) * x3

        return x + att


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(nn.Conv2d(in_planes, in_planes // 16, 1, bias=False),
                                nn.ReLU(),
                                nn.Conv2d(in_planes // 16, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.conv1 = DoubleConv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = DoubleConv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = DoubleConv2d(128, 256, kernel_size=3, padding=1)
        self.conv4 = DoubleConv2d(256, 512, kernel_size=3, padding=1)
        self.conv5 = DoubleConv2d(512, 1024, kernel_size=3, padding=1)
        self.pooling = nn.MaxPool2d(kernel_size=2)

        self.att1 = AttentionGroup(64)
        self.att2 = AttentionGroup(128)
        self.att3 = AttentionGroup(256)
        self.att4 = AttentionGroup(512)
        self.att5 = AttentionGroup(1024)

    def forward(self, x):
        out1 = self.conv1(x)
        out1 = self.att1(out1)

        out2 = self.conv2(self.pooling(out1))
        out2 = self.att2(out2)

        out3 = self.conv3(self.pooling(out2))
        out3 = self.att3(out3)

        out4 = self.conv4(self.pooling(out3))
        out4 = self.att4(out4)

        out5 = self.conv5(self.pooling(out4))
        out5 = self.att5(out5)

        return out1, out2, out3, out4, out5

class DecoderMap(nn.Module):
    def __init__(self):
        super(DecoderMap, self).__init__()
        self.upconv1 = UpConv2d(1024, 512, kernel_size=2, stride=2)
        self.upconv2 = UpConv2d(512, 256, kernel_size=2, stride=2)
        self.upconv3 = UpConv2d(256, 128, kernel_size=2, stride=2)
        self.upconv4 = UpConv2d(128, 64, kernel_size=2, stride=2)

        self.conv1 = DoubleConv2d(1024, 512, kernel_size=3, padding=1)
        self.conv2 = DoubleConv2d(512, 256, kernel_size=3, padding=1)
        self.conv3 = DoubleConv2d(256, 128, kernel_size=3, padding=1)
        self.conv4 = DoubleConv2d(128, 64, kernel_size=3, padding=1)

        self.conv1x1 = nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_128 = nn.Conv2d(128, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_64 = nn.Conv2d(256, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_32 = nn.Conv2d(512, 1, kernel_size=1, stride=1, padding=0, bias=True)

        self.ca1 = ChannelAttention(512)
        self.sa1 = SpatialAttention()
        self.ca2 = ChannelAttention(256)
        self.sa2 = SpatialAttention()
        self.ca3 = ChannelAttention(128)
        self.sa3 = SpatialAttention()
        self.ca4 = ChannelAttention(64)
        self.sa4 = SpatialAttention()

    def forward(self, out1, out2, out3, out4, x):
        x = self.upconv1(x)
        out4 = F.interpolate(out4, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out4], dim=1)
        x = self.conv1(x)
        x = self.ca1(x) * x
        x_32 = self.sa1(x) * x
        map_32 = self.aux_conv_32(x_32)

        x = self.upconv2(x)
        out3 = F.interpolate(out3, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out3], dim=1)
        x = self.conv2(x)
        x = self.ca2(x) * x
        x_64 = self.sa2(x) * x
        map_64 = self.aux_conv_64(x_64)

        x = self.upconv3(x)
        out2 = F.interpolate(out2, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out2], dim=1)
        x = self.conv3(x)
        x = self.ca3(x) * x
        x_128 = self.sa3(x) * x
        map_128 = self.aux_conv_128(x_128)

        x = self.upconv4(x)
        out1 = F.interpolate(out1, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out1], dim=1)
        x = self.conv4(x)
        x = self.ca4(x) * x
        x = self.sa4(x) * x
        map = self.conv1x1(x)
        return map, map_128, map_64, map_32, x, x_128, x_64, x_32


class DecoderCenterline(nn.Module):
    def __init__(self):
        super(DecoderCenterline, self).__init__()
        self.upconv1 = UpConv2d(1024, 512, kernel_size=2, stride=2)
        self.upconv2 = UpConv2d(512, 256, kernel_size=2, stride=2)
        self.upconv3 = UpConv2d(256, 128, kernel_size=2, stride=2)
        self.upconv4 = UpConv2d(128, 64, kernel_size=2, stride=2)

        self.conv1 = DoubleConv2d(1024, 512, kernel_size=3, padding=1)
        self.conv2 = DoubleConv2d(512, 256, kernel_size=3, padding=1)
        self.conv3 = DoubleConv2d(256, 128, kernel_size=3, padding=1)
        self.conv4 = DoubleConv2d(128, 64, kernel_size=3, padding=1)

        self.conv1x1 = nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_128 = nn.Conv2d(128, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_64 = nn.Conv2d(256, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_32 = nn.Conv2d(512, 1, kernel_size=1, stride=1, padding=0, bias=True)

        self.ca1 = ChannelAttention(512)
        self.sa1 = SpatialAttention()
        self.ca2 = ChannelAttention(256)
        self.sa2 = SpatialAttention()
        self.ca3 = ChannelAttention(128)
        self.sa3 = SpatialAttention()
        self.ca4 = ChannelAttention(64)
        self.sa4 = SpatialAttention()

    def forward(self, out1, out2, out3, out4, x):
        x = self.upconv1(x)
        out4 = F.interpolate(out4, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out4], dim=1)
        x = self.conv1(x)
        x = self.ca1(x) * x
        x = self.sa1(x) * x
        aux_32 = self.aux_conv_32(x)

        x = self.upconv2(x)
        out3 = F.interpolate(out3, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out3], dim=1)
        x = self.conv2(x)
        x = self.ca2(x) * x
        x = self.sa2(x) * x
        aux_64 = self.aux_conv_64(x)

        x = self.upconv3(x)
        out2 = F.interpolate(out2, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out2], dim=1)
        x = self.conv3(x)
        x = self.ca3(x) * x
        x = self.sa3(x) * x
        aux_128 = self.aux_conv_128(x)

        x = self.upconv4(x)
        out1 = F.interpolate(out1, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out1], dim=1)
        x = self.conv4(x)
        x = self.ca4(x) * x
        x = self.sa4(x) * x
        x = self.conv1x1(x)
        return x, aux_128, aux_64, aux_32


class UnetAttentionTwoStream(nn.Module):
    def __init__(self):
        super(UnetAttentionTwoStream, self).__init__()
        self.encoder = Encoder()
        self.decoderMap = DecoderMap()
        self.decoderCenterline = DecoderCenterline()

    def forward(self, x):
        out1, out2, out3, out4, out5 = self.encoder(x.float())
        map, map_128, map_64, map_32, x_feat, x_128, x_64, x_32 = self.decoderMap(out1, out2, out3, out4, out5)
        cl, cl_128, cl_64, cl_32 = self.decoderCenterline(out1, out2, out3, out4, out5)
        return (map, map_128, map_64, map_32,
                cl, cl_128, cl_64, cl_32)


if __name__ == "__main__":
    net = UnetAttentionTwoStream()
    img = torch.zeros((1, 1, 256, 256))   # 非标准尺寸测试自适应
    mp, mp_128, mp_64, mp_32, cl, cl_128, cl_64, cl_32 = net(img)
    print("main map:", mp.shape)
    print("map128:", mp_128.shape)
    print("map64:", mp_64.shape)
    print("map32:", mp_32.shape)
    print("main cl:", cl.shape)
    print("cl128:", cl_128.shape)
    print("cl64:", cl_64.shape)
    print("v32:", cl_32.shape)

    # 参数量统计
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n总参数量：{total_params / 1e6:.2f} M")
    print(f"可训练参数：{trainable_params / 1e6:.2f} M")

    # main map: torch.Size([256, 256])
    # map128: torch.Size([128, 128])
    # map64: torch.Size([64, 64])
    # map32: torch.Size([32, 32])
    # main cl: torch.Size([256, 256])
    # cl128: torch.Size([128, 128])
    # cl64: torch.Size([64, 64])
    # v32: torch.Size([32, 32])
    # 总参数量：81.06 M
    # 可训练参数：81.06 M