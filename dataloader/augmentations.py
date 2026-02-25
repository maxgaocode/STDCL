# import numpy as np
# import torch


# def DataTransform(sample, config):

#     weak_aug = scaling(sample, config.augmentation.jitter_scale_ratio)
#     strong_aug = jitter(permutation(sample, max_segments=config.augmentation.max_seg), config.augmentation.jitter_ratio)

#     return weak_aug, strong_aug


# def jitter(x, sigma=0.8):
#     # https://arxiv.org/pdf/1706.00527.pdf
#     return x + np.random.normal(loc=0., scale=sigma, size=x.shape)


# def scaling(x, sigma=1.1):
#     # https://arxiv.org/pdf/1706.00527.pdf
#     factor = np.random.normal(loc=2., scale=sigma, size=(x.shape[0], x.shape[2]))
#     ai = []
#     for i in range(x.shape[1]):
#         xi = x[:, i, :]
#         ai.append(np.multiply(xi, factor[:, :])[:, np.newaxis, :])
#     return np.concatenate((ai), axis=1)


# def permutation(x, max_segments=5, seg_mode="random"):
#     orig_steps = np.arange(x.shape[2])

#     num_segs = np.random.randint(1, max_segments, size=(x.shape[0]))

#     ret = np.zeros_like(x)
#     for i, pat in enumerate(x):
#         if num_segs[i] > 1:
#             if seg_mode == "random":
#                 split_points = np.random.choice(x.shape[2] - 2, num_segs[i] - 1, replace=False)
#                 split_points.sort()
#                 splits = np.split(orig_steps, split_points)
#             else:
#                 splits = np.array_split(orig_steps, num_segs[i])
#             warp = np.concatenate(np.random.permutation(splits)).ravel()
#             ret[i] = pat[0,warp]
#         else:
#             ret[i] = pat
#     return torch.from_numpy(ret)

import torch
import torch.nn as nn 
import math
from typing import List
import torch.nn.functional as F
import torch.fft as fft
from einops import reduce, rearrange, repeat

def DataTransform(sample, config,args):
    # 统一为 torch.Tensor
    x = sample if isinstance(sample, torch.Tensor) else torch.as_tensor(sample)
    weak_aug = scaling(x, config.augmentation.jitter_scale_ratio)
    strong_aug = jitter(permutation(x, max_segments=config.augmentation.max_seg),
                        config.augmentation.jitter_ratio)
    aug1=args.gamma1*weak_aug +(1-args.gamma1)*strong_aug

    return aug1

def jitter(x, sigma=0.8):
    # 按元素加高斯噪声
    return x + torch.randn_like(x) * sigma

def scaling(x, sigma=1.1):
    # 保持与原逻辑一致：mean=2.0（如需更温和可改为 1.0）
    B, C, T = x.shape
    factor = torch.normal(mean=2.0, std=sigma, size=(B, 1, T), device=x.device, dtype=x.dtype)
    return x * factor

def permutation(x, max_segments=5, seg_mode="random"):
    # 对所有通道一起按相同时间重排；不要求等长分段
    assert x.dim() == 3, f"expect [B,C,T], got {x.shape}"
    B, C, T = x.shape
    out = []
    for b in range(B):
        k = int(torch.randint(1, max_segments + 1, (1,), device=x.device).item())
        if k <= 1 or T <= 1:
            out.append(x[b])
            continue

        if seg_mode == "random":
            # 随机切分：在 1..T-1 里取 k-1 个切点
            if (k - 1) > 0 and (T - 1) > 0:
                splits = torch.sort(torch.randperm(T - 1, device=x.device)[:k - 1] + 1).values
            else:
                splits = torch.tensor([], device=x.device, dtype=torch.long)
            bounds = torch.cat([
                torch.tensor([0], device=x.device),
                splits,
                torch.tensor([T], device=x.device)
            ])
        else:
            # 近似等长分段（允许不整除）
            bounds = torch.linspace(0, T, steps=k + 1, device=x.device).round().long()
            bounds[0] = 0
            bounds[-1] = T

        order = torch.randperm(k, device=x.device)
        chunks = [x[b, :, bounds[i]:bounds[i + 1]] for i in range(k)]
        out.append(torch.cat([chunks[j] for j in order], dim=-1))

    return torch.stack(out, dim=0)

############################

class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x



class series_decomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


def TrendSeasonMixaug(sample, config,args):
        """
        alpha : Beta distribution parameter
        mode  : 'global' | 'temporal' | 'variable'
       
        trend  : B × T × C
        season : B × T × C
        """
        #B, T, C = trend.shape

        # if self.mode == 'global':
        #     a = torch.distributions.Beta(self.alpha, self.alpha).sample((B, 1, 1)).to(trend.device)

        # elif self.mode == 'temporal':
        #     a = torch.distributions.Beta(self.alpha, self.alpha).sample((B, T, 1)).to(trend.device)

        # elif self.mode == 'variable':
        #     a = torch.distributions.Beta(self.alpha, self.alpha).sample((B, 1, C)).to(trend.device)

        # else:
        #     raise ValueError("mode must be global | temporal | variable")
        print('args.kernels')
        print(args.kernels)
        #TSdis= CoSTEncoder(input_dims=config.input_channels,output_dims=config.input_channels,
        #         kernels=args.kernels, length=args.length,  hidden_dims=64, depth=10,  mask_mode='binomial')

        TSdis=series_decomp(args.kernels)

        trend,season =TSdis(sample)

        x_aug = args.gamma1*trend +(1-args.gamma1)*season

        return x_aug



##############copy from COST    ###################


from einops import reduce, rearrange, repeat

import numpy as np

#from .dilated_conv import DilatedConvEncoder
##  copy from   COST  ##
class SamePadConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, groups=1):
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups
        )
        self.remove = 1 if self.receptive_field % 2 == 0 else 0
        
    def forward(self, x):
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, : -self.remove]
        return out


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, final=False):
        super().__init__()
        self.conv1 = SamePadConv(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = SamePadConv(out_channels, out_channels, kernel_size, dilation=dilation)
        self.projector = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels or final else None
    
    def forward(self, x):
        residual = x if self.projector is None else self.projector(x)
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        return x + residual


class DilatedConvEncoder(nn.Module):
    def __init__(self, in_channels, channels, kernel_size, extract_layers=None):
        super().__init__()

        if extract_layers is not None:
            assert len(channels) - 1 in extract_layers

        self.extract_layers = extract_layers
        self.net = nn.Sequential(*[
            ConvBlock(
                channels[i-1] if i > 0 else in_channels,
                channels[i],
                kernel_size=kernel_size,
                dilation=2**i,
                final=(i == len(channels)-1)
            )
            for i in range(len(channels))
        ])
        
    def forward(self, x):
        if self.extract_layers is not None:
            outputs = []
            for idx, mod in enumerate(self.net):
                x = mod(x)
                if idx in self.extract_layers:
                    outputs.append(x)
            return outputs
        return self.net(x)





################
def generate_continuous_mask(B, T, n=5, l=0.1):
    res = torch.full((B, T), True, dtype=torch.bool)
    if isinstance(n, float):
        n = int(n * T)
    n = max(min(n, T // 2), 1)
    
    if isinstance(l, float):
        l = int(l * T)
    l = max(l, 1)
    
    for i in range(B):
        for _ in range(n):
            t = np.random.randint(T-l+1)
            res[i, t:t+l] = False
    return res


def generate_binomial_mask(B, T, p=0.5):
    return torch.from_numpy(np.random.binomial(1, p, size=(B, T))).to(torch.bool)


class BandedFourierLayer(nn.Module):
    def __init__(self, in_channels, out_channels, band, num_bands, length=201):
        super().__init__()

        self.length = length
        self.total_freqs = (self.length // 2) + 1

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.band = band  # zero indexed
        self.num_bands = num_bands

        self.num_freqs = self.total_freqs // self.num_bands + (self.total_freqs % self.num_bands if self.band == self.num_bands - 1 else 0)

        self.start = self.band * (self.total_freqs // self.num_bands)
        self.end = self.start + self.num_freqs


        # case: from other frequencies
        self.weight = nn.Parameter(torch.empty((self.num_freqs, in_channels, out_channels), dtype=torch.cfloat))
        self.bias = nn.Parameter(torch.empty((self.num_freqs, out_channels), dtype=torch.cfloat))
        self.reset_parameters()

    def forward(self, input):
        # input - b t d
        b, t, _ = input.shape
        input_fft = fft.rfft(input, dim=1)
        output_fft = torch.zeros(b, t // 2 + 1, self.out_channels, device=input.device, dtype=torch.cfloat)
        output_fft[:, self.start:self.end] = self._forward(input_fft)
        return fft.irfft(output_fft, n=input.size(1), dim=1)

    def _forward(self, input):
        output = torch.einsum('bti,tio->bto', input[:, self.start:self.end], self.weight)
        return output + self.bias

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)


class CoSTEncoder(nn.Module):
    def __init__(self, input_dims, output_dims,
                 kernels: List[int],
                 length: int,
                 hidden_dims=64, depth=10,
                 mask_mode='binomial'):
        super().__init__()

        component_dims = output_dims // 2

        self.input_dims = input_dims
        self.output_dims = output_dims
        self.component_dims = component_dims
        self.hidden_dims = hidden_dims
        self.mask_mode = mask_mode
        self.input_fc = nn.Linear(input_dims, hidden_dims)
        #主干提取器 Dilated TCN
           #作用： 捕获长程 temporal dependency   输出   B × output_dims × T

        self.feature_extractor = DilatedConvEncoder(
            hidden_dims,
            [hidden_dims] * depth + [output_dims],
            kernel_size=3
        )

        self.repr_dropout = nn.Dropout(p=0.1)

        self.kernels = kernels
        #  Trend Feature Disentangler (tfd),由多个不同kernel size 的 1D 卷积组成
                #作用   大 kernel → 平滑 → 提取趋势
        self.tfd = nn.ModuleList(
            [nn.Conv1d(output_dims, component_dims, k, padding=k-1) for k in kernels]
        )
        #  Season Feature Disentangler (sfd)，由多个  band filtering 构成  

        self.sfd = nn.ModuleList(
            [BandedFourierLayer(output_dims, component_dims, b, 1, length=length) for b in range(1)]
        )

    def forward(self, x, tcn_output=False, mask='all_true'):  # x: B x T x input_dims
        #防止NaN传播
        x=x.float()
        nan_mask = ~x.isnan().any(axis=-1)
        x[~nan_mask] = 0
        x = self.input_fc(x)  # B x T x Ch

        # generate & apply mask
        if mask is None:
            if self.training:
                mask = self.mask_mode
            else:
                mask = 'all_true'

        if mask == 'binomial':
            mask = generate_binomial_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'continuous':
            mask = generate_continuous_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'all_true':
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
       

        mask &= nan_mask
        x[~mask] = 0

        # conv encoder
        x = x.transpose(1, 2)  # B x Ch x T
        x = self.feature_extractor(x)  # B x Co x T

        if tcn_output:
            return x.transpose(1, 2)

        trend = []
        for idx, mod in enumerate(self.tfd):
            out = mod(x)  # b d t
            if self.kernels[idx] != 1:
                out = out[..., :-(self.kernels[idx] - 1)]
            trend.append(out.transpose(1, 2))  # b t d
        trend = reduce(
            rearrange(trend, 'list b t d -> list b t d'),
            'list b t d -> b t d', 'mean'
        )

        x = x.transpose(1, 2)  # B x T x Co

        season = []
        for mod in self.sfd:
            out = mod(x)  # b t d
            season.append(out)
        season = season[0]

        return trend, self.repr_dropout(season)

