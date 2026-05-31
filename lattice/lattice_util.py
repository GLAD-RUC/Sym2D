import numpy as np
import math
import torch

import torch.nn.functional as F

# ITA (2016), Table 2.1.1.1
def check_oblique_lattice(a, b, gamma):
    pass

def check_rectangular_lattice(a, b, gamma):
    assert np.abs(gamma - np.pi / 2) < 1e-6

def check_square_lattice(a, b, gamma):
    assert np.abs(a - b) < 1e-6
    assert np.abs(gamma - np.pi / 2) < 1e-6

def check_hexagonal_lattice(a, b, gamma):
    assert np.abs(a - b) < 1e-6
    assert np.abs(gamma - 2 * np.pi / 3) < 1e-6

def generate_grid(nelx, nely, grid_size=1):
    xv, yv = torch.meshgrid(torch.arange(0, nelx, grid_size), torch.arange(0, nely, grid_size), indexing='ij')
    # Shape: (2, nelx, nely)
    return torch.concat((xv[None, None, :, :], yv[None, None, :, :]), dim=1)

def get_natural_coord(x, y, a, b, gamma, x0, y0, phi):
    x, y = x - x0, y - y0
    
    _x = x * math.sin(phi + gamma) - y * math.cos(phi + gamma)
    _y = - x * math.sin(phi) + y * math.cos(phi)
    
    _x = _x / (a * math.sin(gamma))
    _y = _y / (b * math.sin(gamma))

    return _x, _y

def get_pixel_coord(_x, _y, a, b, gamma, x0, y0, phi):
    x = a * math.cos(phi) * _x + b * math.cos(phi + gamma) * _y
    y = a * math.sin(phi) * _x + b * math.sin(phi + gamma) * _y

    return x + x0, y + y0

def conformal_transform(coord, scale, angle, t_x, t_y):
    x, y = coord[None, :, [0]], coord[None, :, [1]]

    scale = scale[:, None, None, None, None]
    angle = angle[:, None, None, None, None]
    t_x, t_y = t_x[:, None, None, None, None], t_y[:, None, None, None, None]

    x = scale * x
    y = scale * y
    
    x = torch.cos(angle) * x - torch.sin(angle) * y
    y = torch.sin(angle) * x + torch.cos(angle) * y

    x = x + t_x
    y = y + t_y

    # (L, B, 2, nelx, nely)
    return torch.concat((x, y), dim=2)

def reflect_to_cell(x, y, a, b, c):
    r_x, r_y = x.clone(), y.clone()
    
    bias = a * x + b * y + c
    reflect_mask = bias > 0
    
    r_x[reflect_mask] = r_x[reflect_mask] - 2 * a * bias[reflect_mask] / (a ** 2 + b ** 2)
    r_y[reflect_mask] = r_y[reflect_mask] - 2 * b * bias[reflect_mask] / (a ** 2 + b ** 2)

    return r_x, r_y

def get_latent_mask(img, temp, c, thres=0.3, mask_thres=2.5):
    B, C, H, W = img.shape
    
    background = torch.tensor(c)[None, :, None, None] * torch.ones((1, 1, H, W))
    background = background.to(img.device)
    
    mask = torch.mean(torch.abs(img - background), dim=1, keepdim=True)
    mask = torch.clamp(mask, max=mask_thres)

    # print(torch.max(img))
    # print(torch.max(mask))

    # scale = torch.quantile(mask.flatten(2), 0.99, dim=2).view(B, 1, 1, 1)
    # mask = mask / scale
    # mask = mask / mask_thres
    mask = mask / mask_thres

    mask = F.sigmoid((mask - thres) / temp)

    return mask

