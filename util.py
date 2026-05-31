import numpy as np
import torch

import torch.nn.functional as F

import matplotlib
from matplotlib import colors
from matplotlib.colors import ListedColormap
import torchvision.transforms as T


def heaviside_projection(rho_tilde: torch.Tensor,
                         beta: float = 8.0,
                         eta: float = 0.5,
                         eps: float = 1e-12) -> torch.Tensor:
    """
    Sigmund-style Heaviside projection.
    rho_tilde: any shape, assumed in [0,1] (typically filtered density)
    returns rho_bar in [0,1]
    """
    # make sure eta is tensor on same device/dtype
    eta_t = torch.as_tensor(eta, device=rho_tilde.device, dtype=rho_tilde.dtype)
    beta_t = torch.as_tensor(beta, device=rho_tilde.device, dtype=rho_tilde.dtype)

    num = torch.tanh(beta_t * eta_t) + torch.tanh(beta_t * (rho_tilde - eta_t))
    den = torch.tanh(beta_t * eta_t) + torch.tanh(beta_t * (1.0 - eta_t))
    
    return num / (den + eps)


def set_one_channel_vis(ax, title, cmap, vmin, vmax):
    ax.axis('off')
    ax.set_title(title, color='black', fontsize=10)
    vis = ax.imshow(np.zeros((128, 128)), cmap=cmap,
                norm=colors.Normalize(vmin=vmin, vmax=vmax, clip=True))
    return vis

def set_latent_vis(ax, title="Feature", vmin=-4, vmax=4):
    return set_one_channel_vis(ax, title, cmap='seismic', vmin=vmin, vmax=vmax)

def set_ccl_vis(ax, title="CCL"):
    viridis = matplotlib.colormaps['Blues']
    newcolors = viridis(np.linspace(0, 1, 256))
    pink = np.array([248 / 256, 24 / 256, 148 / 256, 1])
    newcolors[100:150, :] = pink
    newcmp = ListedColormap(newcolors)
    
    return set_one_channel_vis(ax, title, cmap=newcmp, vmin=0, vmax=1)

def set_img_vis(ax, title="Image"):
    ax.axis('off')
    ax.set_title(title, color='black', fontsize=10)
    vis = ax.imshow(np.zeros((128, 128, 3)))
    return vis

def linear_annealing(start, end, epoch, steps):
    ratio = (epoch + 1) / steps
    return start + ratio * (end - start)

def img_tensor_2_img_array(img_tensor):
    x = img_tensor.cpu().detach().numpy()[0]                     # -> (3, H, W)
    x = np.transpose(x, (1, 2, 0))  # -> (H, W, 3)
    x = (x * 255).clip(0, 255).astype(np.uint8)

    return x

def arrange_latent(latent):
    with torch.no_grad():
        _, _, H, W = latent.shape
        
        _latent = torch.zeros((H * 2, W * 2)).to(latent.device)
        _latent[:H, :W] = latent[0, 0]
        _latent[:H, W:] = latent[0, 1]
        _latent[H:, :W] = latent[0, 2]
        _latent[H:, W:] = latent[0, 3]

    return _latent
