import numpy as np
import math
import os
import torch
from torch import nn

import torch.nn.functional as F
from lattice.lattice_util import generate_grid, conformal_transform, get_natural_coord, get_pixel_coord, get_latent_mask


class LatticeBase(nn.Module):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, init_type="normal",
                random_perturb=True):
        super().__init__()

        assert init_type in ["uniform", "normal"]
        
        self.nelx = nelx
        self.nely = nely
        self.num_channels = num_channels
        self.res = min(nelx, nely)
        
        self.l = l
        self.t = t
        self.n_min = n_min
        self.n_max = n_max
        
        self.a = a
        self.b = b
        self.gamma = gamma
        self.x0 = x0
        self.y0 = y0
        self.phi = phi

        self.grid_size = 1.
        img_grid = generate_grid(nelx, nely, self.grid_size)
        self.register_buffer("img_grid", img_grid)
        self.register_buffer("basis", self.get_basis(img_grid))
        
        log_n_min = math.log(self.n_min / self.res)
        log_n_max = math.log(self.n_max / self.res)
        scale = torch.exp(torch.linspace(log_n_min, log_n_max, self.l))
        scale = 1 / torch.ceil(1 / scale)

        if random_perturb:
            angle = torch.rand((self.l,)) * 2 * math.pi
            t_x = torch.rand((self.l,)) * self.nelx / n_min
            t_y = torch.rand((self.l,)) * self.nely / n_min
        
        self.register_buffer('scale', scale)
        self.register_buffer('angle', angle)
        self.register_buffer('t_x', t_x)
        self.register_buffer('t_y', t_y)

        rank = self.get_rank()
        
        self.register_buffer('primes', torch.tensor([1, 2654435761]))
        if init_type == "uniform":
            self.posenc = nn.Parameter(1e-4 * torch.rand([l, t, rank, num_channels], requires_grad=True) - 2e-4)
        elif init_type == "normal":
            self.posenc = nn.Parameter(torch.randn([l, t, rank, num_channels], requires_grad=True))
    
    def get_layer_coord(self, coord):
        cell_coord = self.get_asym_unit_coord(coord)
        layer_coord = conformal_transform(cell_coord, self.scale, self.angle, self.t_x, self.t_y)

        return layer_coord
    
    def hashgrid_encode(self, coord):
        device = self.img_grid.device
        eps = 1e-4

        # (L, B, 2, nelx, nely)
        layer_coord = self.get_layer_coord(coord).to(device)

        offset = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]).to(device)
        grid_index = (layer_coord + eps) // self.grid_size
        
        # (L, B, 2, nelx, nely), (R^2, 2) -> (L, R^2, B, 2, nelx, nely)
        grid_index = grid_index[:, None] # lbixy -> lobixy
        offset = offset[None, :, None, :, None, None] # oi -> lobixy
        grid_index = (grid_index + offset).to(dtype=torch.long)
        
        hash_id = torch.einsum("lobixy, i -> lobixy", grid_index, self.primes)
        # (L, R^2, B, 2, nelx, nely) -> (L, R^2, B, nelx, nely)
        x_id, y_id = hash_id[:, :, :, 0], hash_id[:, :, :, 1]
        hash_id = (x_id ^ y_id) % self.t
        l_index = torch.arange(self.l)[:, None, None, None, None] # l -> lobxy
        # (L, R^2, B, nelx, nely, rank, C)
        f = self.posenc[l_index, hash_id]

        # (L, B, 2, nelx, nely)
        x = grid_index * self.grid_size
        x11 = x[:, 0]
        # (L, B, nelx, nely, rank, C)
        f11, f21, f12, f22 = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
        
        # (L, B, nelx, nely)
        dx = (layer_coord[:, :, 0] -  x11[:, :, 0]) / self.grid_size
        dy = (layer_coord[:, :, 1] -  x11[:, :, 1]) / self.grid_size
        dx = dx[:, :, :, :, None, None] # lbxy -> lbxyrc
        dy = dy[:, :, :, :, None, None] # lbxy -> lbxyrc
        
        # (L, B, nelx, nely, rank, C)
        r1 = f11 * (1 - dx) + f21 * dx
        r2 = f12 * (1 - dx) + f22 * dx
        posemb = r1 * (1 - dy) + r2 * dy

        # (B, nelx, nely, rank, C)
        return torch.mean(posemb, dim=0) * math.sqrt(self.l) * (3 / 2)
    
    
    def get_natural_coord(self, coord):
        x, y = coord[:, [0]], coord[:, [1]]
        _x, _y = get_natural_coord(x, y, self.a, self.b, self.gamma, self.x0, self.y0, self.phi)
        return torch.concat((_x, _y), dim=1)

    def get_pixel_coord(self, _coord):
        _x, _y = _coord[:, [0]], _coord[:, [1]]
        x, y = get_pixel_coord(_x, _y, self.a, self.b, self.gamma, self.x0, self.y0, self.phi)
        return torch.concat((x, y), dim=1)
    
    def get_layer_coord(self, coord):
        cell_coord = self.get_asym_unit_coord(coord)
        layer_coord = conformal_transform(cell_coord, self.scale, self.angle, self.t_x, self.t_y)

        return layer_coord
    
    # (B, 2, nelx, nely) -> (B, 2, nelx, nely)
    def get_asym_unit_coord(self, coord):
        raise NotImplementedError
    
    def get_module_rank(self):
        raise NotImplementedError

    def get_rank(self):
        return self.get_module_rank()

    # (B, 2, nelx, nely) -> (B, nelx, nely, rank)
    def get_module_basis(self, coord):
        raise NotImplementedError
    
    def get_basis(self, coord):
        basis = self.get_module_basis(coord)
        Z = torch.einsum("bxyr -> bxy", basis ** 2)
        Z = Z[:, :, :, None] # bxy -> bxyr
        basis = basis / torch.sqrt(Z)

        return basis
    
    def forward(self, coord=None, transpose=True):
        if coord is None:
            coord = self.img_grid
            # (B, nelx, nely, rank)
            basis = self.basis
        
        else:
            basis = self.get_basis(coord)

        coef = self.hashgrid_encode(coord)

        # (B, nelx, nely, rank, C), (B, nelx, nely, rank) -> (B, C, nelx, nely)
        field = torch.einsum("bxyrc, bxyr -> bcxy", coef, basis)

        if transpose:
            return field.transpose(-2, -1).contiguous()

        else:
            return field
    
    def forward_filtered(self, h=1, radius=2,
        kernel="linear", sigma=None,
        coord=None, transpose=True, eps=1e-6
    ):
        if coord is None:
            coord = self.img_grid

        B, _, nelx, nely = coord.shape
        device, dtype = coord.device, coord.dtype

        
        # Construct physical offsets within radius, step size = h
        r_pix = max(1, int(math.ceil(radius / h)))
        t = torch.arange(-r_pix, r_pix + 1, device=device, dtype=dtype) * h
        ox, oy = torch.meshgrid(t, t, indexing="ij")

        d = torch.sqrt(ox * ox + oy * oy + eps)
        mask = d <= radius

        off = torch.stack([ox[mask], oy[mask]], dim=0)
        K = off.shape[1]
        dk = d[mask].view(K, 1, 1, 1)

        # Stack neighbor coordinates
        coord_nb = coord.unsqueeze(0) + off.t().view(K, 1, 2, 1, 1)

        
        # Query field at neighbor coordinates
        # transpose=False to keep (nelx,nely) layout
        field_nb = self.forward(
            coord_nb.reshape(K * B, 2, nelx, nely),
            transpose=False,
        )  # (K*B, C, nelx, nely)

        C = field_nb.shape[1]
        field_nb = field_nb.view(K, B, C, nelx, nely)

        # Compute kernel weights (depend only on physical distance)
        if sigma is None:
            sigma = radius / 3.0 if radius > 0 else 1.0

        if kernel == "gaussian":
            w = torch.exp(-0.5 * (dk / (sigma + eps)) ** 2)
        elif kernel == "linear":
            w = (radius - dk).clamp_min(0.0)
        else:
            raise ValueError(kernel)

        # Normalize weights
        w = w / w.sum(dim=0, keepdim=True).clamp_min(eps)

        # Aggregate: still physical layout (B,C,nelx,nely)
        field_f = (field_nb * w.view(K, 1, 1, 1, 1)).sum(dim=0)

        if transpose:
            # Convert to image layout if requested
            return field_f.transpose(-2, -1).contiguous()
        else:
            return field_f
    
    def get_mask(self, mask_nelx, mask_nely,
            temp, c, thres=0.3, mask_thres=2.5,
            h=1, radius=2,
            kernel="linear", sigma=None, 
            transpose=True, eps=1e-6,
            ret_latent_mask=True,
            x0=0, y0=0, delta_x=None, delta_y=None 
        ):
        device = self.img_grid.device

        if delta_x is None:
            x1 = x0 + self.nelx
        
        else:
            x1 = x0 + delta_x
        
        if delta_y is None:
            y1 = y0 + self.nely
        
        else:
            y1 = y0 + delta_y

        xs = torch.linspace(x0, x1, steps=mask_nelx + 1, device=device)[:-1]
        ys = torch.linspace(y0, y1, steps=mask_nely + 1, device=device)[:-1]
        xv, yv = torch.meshgrid(xs, ys, indexing="ij")
        coord = torch.stack([xv, yv], dim=0).unsqueeze(0)

        img = self.forward_filtered(h=h, radius=radius, kernel=kernel, sigma=sigma, 
                                       coord=coord, transpose=transpose, eps=eps)
        
        if ret_latent_mask:
            return get_latent_mask(img, temp=temp, c=c, thres=thres, mask_thres=mask_thres)

        else:
            return img
    
    def get_cell_mask(self, mask_nelx, mask_nely,
            temp, c, thres=0.3, mask_thres=2.5,
            num_cell_x=1, num_cell_y=1, 
            h=1, radius=2,
            kernel="linear", sigma=None,
            transpose=True, eps=1e-6,
            ret_latent_mask=True
        ):
        device = self.img_grid.device

        xs = torch.linspace(0.0, 1.0, steps=mask_nelx + 1, device=device)[:-1]
        ys = torch.linspace(0.0, 1.0, steps=mask_nely + 1, device=device)[:-1]

        xs = (num_cell_x * xs + eps) % 1
        ys = (num_cell_y * ys + eps) % 1
        
        xv, yv = torch.meshgrid(xs, ys, indexing="ij")
        _coord = torch.stack([xv, yv], dim=0).unsqueeze(0)
        coord = self.get_pixel_coord(_coord)

        cell_img = self.forward_filtered(h=h, radius=radius, kernel=kernel, sigma=sigma, 
                                        coord=coord, transpose=transpose, eps=eps)

        if ret_latent_mask:
            return get_latent_mask(cell_img, temp=temp, c=c, thres=thres, mask_thres=mask_thres)

        else:
            return cell_img
