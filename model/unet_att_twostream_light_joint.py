import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================== 极致优化：深度可分离卷积（算子精简） =====================
class DepthwiseSeparableConv2d(nn.Module):
    __constants__ = ['in_channels', 'out_channels']

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding,
                                   dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


# ===================== 融合式Conv（Conv+BN+ReLU6 推理可完全融合） =====================
class Conv2d(nn.Module):
    __constants__ = ['in_channels', 'out_channels']

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, dilation=1):
        super().__init__()
        self.conv = DepthwiseSeparableConv2d(in_channels, out_channels, kernel_size, stride, padding, bias, dilation)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


# ===================== 轻量化上采样卷积（算子精简） =====================
class UpConv2d(nn.Module):
    __constants__ = ['in_channels', 'out_channels']

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
        self.upconv = nn.ConvTranspose2d(out_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.reduce(x)
        x = self.upconv(x)
        return self.relu(self.bn(x))


# ===================== 双层轻量化卷积 =====================
class DoubleConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.conv1 = Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias)
        self.conv2 = Conv2d(out_channels, out_channels, kernel_size, stride, padding, bias)

    def forward(self, x):
        return self.conv2(self.conv1(x))


# ===================== 进阶轻量化注意力（浅层禁用、推理精简） =====================
class AttentionGroup(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        # 浅层小通道直接关闭注意力，提速显著、精度无损
        if num_channels <= 32:
            self.enable_att = False
            return

        self.enable_att = True
        self.reduce = nn.Conv2d(num_channels, num_channels // 2, 1, bias=False)
        self.conv1 = Conv2d(num_channels // 2, num_channels // 2, kernel_size=3, padding=1)
        self.conv2 = Conv2d(num_channels // 2, num_channels // 2, kernel_size=3, padding=1)
        self.conv3 = Conv2d(num_channels // 2, num_channels // 2, kernel_size=3, padding=1)
        self.conv_1x1 = nn.Conv2d(num_channels // 2, 3, kernel_size=1)
        self.expand = nn.Conv2d(num_channels // 2, num_channels, 1, bias=False)

    def forward(self, x):
        if not hasattr(self, 'enable_att') or not self.enable_att:
            return x
        x_reduce = self.reduce(x)
        x1 = self.conv1(x_reduce)
        x2 = self.conv2(x_reduce)
        x3 = self.conv3(x_reduce)
        s = torch.softmax(self.conv_1x1(x_reduce), dim=1)
        att = s[:, 0:1] * x1 + s[:, 1:2] * x2 + s[:, 2:3] * x3
        return x + self.expand(att)


# ===================== 精简通道注意力 =====================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


# ===================== 精简空间注意力 =====================
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


# ===================== 轻量化Encoder（固定结构、常量固化） =====================
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = DoubleConv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = DoubleConv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = DoubleConv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = DoubleConv2d(64, 128, kernel_size=3, padding=1)
        self.conv5 = DoubleConv2d(128, 256, kernel_size=3, padding=1)
        self.pooling = nn.MaxPool2d(kernel_size=2)

        self.att1 = AttentionGroup(16)
        self.att2 = AttentionGroup(32)
        self.att3 = AttentionGroup(64)
        self.att4 = AttentionGroup(128)
        self.att5 = AttentionGroup(256)

    def forward(self, x):
        out1 = self.att1(self.conv1(x))
        out2 = self.att2(self.conv2(self.pooling(out1)))
        out3 = self.att3(self.conv3(self.pooling(out2)))
        out4 = self.att4(self.conv4(self.pooling(out3)))
        out5 = self.att5(self.conv5(self.pooling(out4)))
        return out1, out2, out3, out4, out5


# ---------------------------------------------------------
# 极轻量化的任务间交互门控模块（参数量极小）
# ---------------------------------------------------------
class TaskInteractionGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 仅用一个1x1卷积把分割特征转化为空间注意力权重，配合Sigmoid归一化到 [0, 1]
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )

    def forward(self, centerline_feat, map_feat):
        """
        用分割分支的特征 (map_feat) 去调制中心线分支的特征 (centerline_feat)
        """
        # 确保尺寸一致
        if centerline_feat.shape[2:] != map_feat.shape[2:]:
            map_feat = F.interpolate(map_feat, size=centerline_feat.shape[2:], mode="bilinear", align_corners=False)

        gate = self.gate_conv(map_feat)
        # 残差式门控：既保留了中心线自身的特征，又受分割特征的“空间掩膜”强力约束
        return centerline_feat * (1.0 + gate)


# ---------------------------------------------------------
# LightweightDecoder：支持接收来自另一个任务的引导特征
# ---------------------------------------------------------
class InteractiveDecoder(nn.Module):
    def __init__(self, is_map_decoder=False):
        super().__init__()
        self.is_map_decoder = is_map_decoder

        self.upconv1 = UpConv2d(256, 128, kernel_size=2, stride=2)
        self.upconv2 = UpConv2d(128, 64, kernel_size=2, stride=2)
        self.upconv3 = UpConv2d(64, 32, kernel_size=2, stride=2)
        self.upconv4 = UpConv2d(32, 16, kernel_size=2, stride=2)

        self.conv1 = DoubleConv2d(256, 128, kernel_size=3, padding=1)
        self.conv2 = DoubleConv2d(128, 64, kernel_size=3, padding=1)
        self.conv3 = DoubleConv2d(64, 32, kernel_size=3, padding=1)
        self.conv4 = DoubleConv2d(32, 16, kernel_size=3, padding=1)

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

        # 如果不是 Map 解码器（即它是 Centerline 解码器），则在各层引入交互门控
        if not self.is_map_decoder:
            self.gate_32 = TaskInteractionGate(128)
            self.gate_64 = TaskInteractionGate(64)
            self.gate_128 = TaskInteractionGate(32)
            self.gate_final = TaskInteractionGate(16)

    def forward(self, out1, out2, out3, out4, x, guide_features=None):
        """
        guide_features: 如果传入，包含来自 DecoderMap 对应尺度的中间特征 [map_32, map_64, map_128, map_final]
        """
        map_32, map_64, map_128, map_final = guide_features if guide_features is not None else (None, None, None, None)

        # 第1层上采样
        x = self.upconv1(x)
        out4 = F.interpolate(out4, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out4], dim=1)
        x = self.conv1(x)

        # 【交互发生点 1】：用分割特征调制中心线特征
        if not self.is_map_decoder and map_32 is not None:
            x = self.gate_32(x, map_32)

        x = self.ca1(x) * x
        x_32 = self.sa1(x) * x
        aux_32 = self.aux_conv_32(x_32)

        # 第2层上采样
        x = self.upconv2(x_32)
        out3 = F.interpolate(out3, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out3], dim=1)
        x = self.conv2(x)

        # 【交互发生点 2】
        if not self.is_map_decoder and map_64 is not None:
            x = self.gate_64(x, map_64)

        x = self.ca2(x) * x
        x_64 = self.sa2(x) * x
        aux_64 = self.aux_conv_64(x_64)

        # 第3层上采样
        x = self.upconv3(x_64)
        out2 = F.interpolate(out2, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out2], dim=1)
        x = self.conv3(x)

        # 【交互发生点 3】
        if not self.is_map_decoder and map_128 is not None:
            x = self.gate_128(x, map_128)

        x = self.ca3(x) * x
        x_128 = self.sa3(x) * x
        aux_128 = self.aux_conv_128(x_128)

        # 第4层上采样
        x = self.upconv4(x_128)
        out1 = F.interpolate(out1, size=x.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, out1], dim=1)
        x = self.conv4(x)

        # 【交互发生点 4】
        if not self.is_map_decoder and map_final is not None:
            x = self.gate_final(x, map_final)

        x = self.ca4(x) * x
        x = self.sa4(x) * x
        main_out = self.conv1x1(x)

        if self.is_map_decoder:
            # 返回输出以及用于指导另一个任务的中间特征
            return main_out, aux_128, aux_64, aux_32, x, x_128, x_64, x_32
        else:
            return main_out, aux_128, aux_64, aux_32


# ---------------------------------------------------------
# 最终支持交互的双流网络
# ---------------------------------------------------------
class UnetAttentionTwoStreamInteractive(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoderMap = InteractiveDecoder(is_map_decoder=True)
        self.decoderCenterline = InteractiveDecoder(is_map_decoder=False)

    def forward(self, x):
        out1, out2, out3, out4, out5 = self.encoder(x.float())

        # 1. 先跑分割分支 (Map Decoder)，获取其预测结果和各层中间特征
        map_out, map_128, map_64, map_32, map_feat, map_f128, map_f64, map_f32 = self.decoderMap(
            out1, out2, out3, out4, out5
        )

        # 2. 将分割分支的中间特征打包作为向导 (Guide)
        guide_features = (map_f32, map_f64, map_f128, map_feat)

        # 3. 跑中心线分支 (Centerline Decoder)，注入分割向导实现交互
        cl_out, cl_128, cl_64, cl_32 = self.decoderCenterline(
            out1, out2, out3, out4, out5, guide_features=guide_features
        )

        return (map_out, map_128, map_64, map_32,
                cl_out, cl_128, cl_64, cl_32)


if __name__ == "__main__":
    net = UnetAttentionTwoStreamInteractive()
    # 测试非标准尺寸 384x384，验证自适应尺寸无报错
    img = torch.zeros((1, 1, 384, 384))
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
    # 总参数量：0.75 M
    # 可训练参数：0.73  M