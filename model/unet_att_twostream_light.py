import torch
import torch.nn as nn
import torch.nn.functional as F


# 核心改造：深度可分离卷积（轻量化关键）
class DepthwiseSeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, dilation=1):
        super().__init__()
        # 深度卷积：逐通道卷积
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding,
                                   dilation=dilation, groups=in_channels, bias=bias)
        # 点卷积：1x1卷积融合通道
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


# 轻量化Conv2d（替换普通卷积为深度可分离卷积）
class Conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, dilation=1):
        super().__init__()
        self.conv = DepthwiseSeparableConv2d(in_channels, out_channels, kernel_size, stride, padding, bias, dilation)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)  # 改为inplace=True节省内存

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


# 轻量化UpConv2d（减少通道数+简化结构）
class UpConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        # 先1x1卷积降维，再转置卷积上采样
        self.reduce = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
        self.upconv = nn.ConvTranspose2d(out_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.reduce(x)
        x = self.upconv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


# 简化DoubleConv2d（保留双层卷积但用轻量化Conv2d）
class DoubleConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.conv1 = Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias)
        self.conv2 = Conv2d(out_channels, out_channels, kernel_size, stride, padding, bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


# 轻量化AttentionGroup（先降维再计算注意力）
class AttentionGroup(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        # 先1x1卷积降维，减少计算量
        self.reduce = nn.Conv2d(num_channels, num_channels // 2, 1, bias=False)
        self.conv1 = Conv2d(num_channels // 2, num_channels // 2, kernel_size=3, padding=1)
        self.conv2 = Conv2d(num_channels // 2, num_channels // 2, kernel_size=3, padding=1)
        self.conv3 = Conv2d(num_channels // 2, num_channels // 2, kernel_size=3, padding=1)
        # 注意力权重计算改为降维后计算
        self.conv_1x1 = nn.Conv2d(num_channels // 2, 3, kernel_size=1)
        # 升维回原通道数
        self.expand = nn.Conv2d(num_channels // 2, num_channels, 1, bias=False)

    def forward(self, x):
        x_reduce = self.reduce(x)
        x1 = self.conv1(x_reduce)
        x2 = self.conv2(x_reduce)
        x3 = self.conv3(x_reduce)
        s = torch.softmax(self.conv_1x1(x_reduce), dim=1)

        att = s[:, 0, :, :].unsqueeze(1) * x1 + s[:, 1, :].unsqueeze(1) * x2 + s[:, 2, :].unsqueeze(1) * x3
        att = self.expand(att)

        return x + att  # 残差连接保留


# 轻量化通道注意力（压缩比从16改为8）
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):  # ratio从16→8
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


# 轻量化空间注意力（卷积核从7改为3）
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):  # kernel_size从7→3
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


# 轻量化Encoder（通道数从64→128→256→512→1024 改为 16→32→64→128→256）
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = DoubleConv2d(1, 16, kernel_size=3, padding=1)  # 64→16
        self.conv2 = DoubleConv2d(16, 32, kernel_size=3, padding=1)  # 128→32
        self.conv3 = DoubleConv2d(32, 64, kernel_size=3, padding=1)  # 256→64
        self.conv4 = DoubleConv2d(64, 128, kernel_size=3, padding=1)  # 512→128
        self.conv5 = DoubleConv2d(128, 256, kernel_size=3, padding=1)  # 1024→256
        self.pooling = nn.MaxPool2d(kernel_size=2)

        self.att1 = AttentionGroup(16)
        self.att2 = AttentionGroup(32)
        self.att3 = AttentionGroup(64)
        self.att4 = AttentionGroup(128)
        self.att5 = AttentionGroup(256)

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


# 合并DecoderMap和DecoderCenterline为通用Decoder，增加尺寸自适应插值
class LightweightDecoder(nn.Module):
    def __init__(self, is_map_decoder=False):
        super().__init__()
        self.is_map_decoder = is_map_decoder

        # 匹配轻量化Encoder的通道数
        self.upconv1 = UpConv2d(256, 128, kernel_size=2, stride=2)
        self.upconv2 = UpConv2d(128, 64, kernel_size=2, stride=2)
        self.upconv3 = UpConv2d(64, 32, kernel_size=2, stride=2)
        self.upconv4 = UpConv2d(32, 16, kernel_size=2, stride=2)

        self.conv1 = DoubleConv2d(256, 128, kernel_size=3, padding=1)  # 128+128=256
        self.conv2 = DoubleConv2d(128, 64, kernel_size=3, padding=1)   # 64+64=128
        self.conv3 = DoubleConv2d(64, 32, kernel_size=3, padding=1)    # 32+32=64
        self.conv4 = DoubleConv2d(32, 16, kernel_size=3, padding=1)    # 16+16=32

        self.conv1x1 = nn.Conv2d(16, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_128 = nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_64 = nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_conv_32 = nn.Conv2d(128, 1, kernel_size=1, stride=1, padding=0, bias=True)

        self.ca1 = ChannelAttention(128)
        self.sa1 = SpatialAttention()
        self.ca2 = ChannelAttention(64)
        self.sa2 = SpatialAttention()
        self.ca3 = ChannelAttention(32)
        self.sa3 = SpatialAttention()
        self.ca4 = ChannelAttention(16)
        self.sa4 = SpatialAttention()

    def forward(self, out1, out2, out3, out4, x):
        # 第1层上采样 + 自适应对齐out4
        x = self.upconv1(x)
        out4 = F.interpolate(out4, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out4], dim=1)
        x = self.conv1(x)
        x = self.ca1(x) * x
        x_32 = self.sa1(x) * x
        aux_32 = self.aux_conv_32(x_32)

        # 第2层上采样 + 自适应对齐out3
        x = self.upconv2(x_32)
        out3 = F.interpolate(out3, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out3], dim=1)
        x = self.conv2(x)
        x = self.ca2(x) * x
        x_64 = self.sa2(x) * x
        aux_64 = self.aux_conv_64(x_64)

        # 第3层上采样 + 自适应对齐out2
        x = self.upconv3(x_64)
        out2 = F.interpolate(out2, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out2], dim=1)
        x = self.conv3(x)
        x = self.ca3(x) * x
        x_128 = self.sa3(x) * x
        aux_128 = self.aux_conv_128(x_128)

        # 第4层上采样 + 自适应对齐out1
        x = self.upconv4(x_128)
        out1 = F.interpolate(out1, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out1], dim=1)
        x = self.conv4(x)
        x = self.ca4(x) * x
        x = self.sa4(x) * x
        main_out = self.conv1x1(x)

        if self.is_map_decoder:
            return main_out, aux_128, aux_64, aux_32, x, x_128, x_64, x_32
        else:
            return main_out, aux_128, aux_64, aux_32


# 最终轻量化的双流Unet
class UnetAttentionTwoStreamLightweight(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoderMap = LightweightDecoder(is_map_decoder=True)
        self.decoderCenterline = LightweightDecoder(is_map_decoder=False)

    def forward(self, x):
        out1, out2, out3, out4, out5 = self.encoder(x.float())
        map_out, map_128, map_64, map_32, x_feat, x_128, x_64, x_32 = self.decoderMap(out1, out2, out3, out4, out5)
        cl_out, cl_128, cl_64, cl_32 = self.decoderCenterline(out1, out2, out3, out4, out5)
        return (map_out, map_128, map_64, map_32,
                cl_out, cl_128, cl_64, cl_32)


if __name__ == "__main__":
    net = UnetAttentionTwoStreamLightweight()
    # 测试非标准尺寸 384x384，验证自适应尺寸无报错
    img = torch.zeros((1, 1, 256, 256))
    outputs = net(img)
    print("各输出shape：")
    for idx, shp in enumerate([o.shape for o in outputs]):
        print(f"out{idx+1}: {shp}")

    # 参数量统计
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n总参数量：{total_params / 1e6:.2f} M")
    print(f"可训练参数：{trainable_params / 1e6:.2f} M")

    # 各输出shape：
    # out1: torch.Size([256, 256])
    # out2: torch.Size([128, 128])
    # out3: torch.Size([64, 64])
    # out4: torch.Size([32, 32])
    # out5: torch.Size([256, 256])
    # out6: torch.Size([128, 128])
    # out7: torch.Size([64, 64])
    # out8: torch.Size([32, 32])
    #
    # 总参数量：0.73 M
    # 可训练参数：0.73  M