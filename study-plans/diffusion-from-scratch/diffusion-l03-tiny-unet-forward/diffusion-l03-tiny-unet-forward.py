import math
import torch
import torch.nn.functional as F

def tiny_unet_forward(x: torch.Tensor, timesteps: torch.Tensor, params: dict, num_groups: int) -> torch.Tensor:
    """
    Returns the network output of shape (B, C_out, H, W) with the dtype of x.
    """
    dtype = x.dtype
    device = x.device
    E = params['time_linear1_weight'].shape[1]
    half_E = E // 2

    # 1. Sinusoidal timestep embedding + MLP
    i = torch.arange(half_E, dtype=dtype, device=device)
    freqs = torch.pow(torch.tensor(10000.0, dtype=dtype, device=device), -2.0 * i / E)
    args = timesteps.to(dtype).unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)

    e = F.linear(emb, params['time_linear1_weight'], params['time_linear1_bias'])
    e = F.silu(e)
    e = F.linear(e, params['time_linear2_weight'], params['time_linear2_bias'])

    # Helper for time-conditioned residual blocks
    def res_block(h: torch.Tensor, prefix: str) -> torch.Tensor:
        out = F.group_norm(h, num_groups, params[f'{prefix}_norm1_weight'], params[f'{prefix}_norm1_bias'], eps=1e-5)
        out = F.silu(out)
        out = F.conv2d(out, params[f'{prefix}_conv1_weight'], params[f'{prefix}_conv1_bias'], padding=1)

        t_emb = F.linear(F.silu(e), params[f'{prefix}_time_weight'], params[f'{prefix}_time_bias'])
        out = out + t_emb[:, :, None, None]

        out = F.group_norm(out, num_groups, params[f'{prefix}_norm2_weight'], params[f'{prefix}_norm2_bias'], eps=1e-5)
        out = F.silu(out)
        out = F.conv2d(out, params[f'{prefix}_conv2_weight'], params[f'{prefix}_conv2_bias'], padding=1)

        if f'{prefix}_skip_weight' in params:
            skip = F.conv2d(h, params[f'{prefix}_skip_weight'], params[f'{prefix}_skip_bias'])
        else:
            skip = h

        return out + skip

    # 2. Encoder path
    h = F.conv2d(x, params['conv_in_weight'], params['conv_in_bias'], padding=1)
    h1 = res_block(h, 'down_res')

    # 3. Downsample + Bottleneck
    d = F.conv2d(h1, params['downsample_weight'], params['downsample_bias'], stride=2, padding=1)
    m = res_block(d, 'mid_res')

    # 4. Upsample + Skip connection + Decoder path
    u = F.interpolate(m, scale_factor=2, mode='nearest')
    u = F.conv2d(u, params['upsample_weight'], params['upsample_bias'], padding=1)

    cat = torch.cat([u, h1], dim=1)
    u_out = res_block(cat, 'up_res')

    # 5. Output projection
    out = F.group_norm(u_out, num_groups, params['out_norm_weight'], params['out_norm_bias'], eps=1e-5)
    out = F.silu(out)
    out = F.conv2d(out, params['conv_out_weight'], params['conv_out_bias'], padding=1)

    return out
    