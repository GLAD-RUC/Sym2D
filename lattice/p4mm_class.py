import numpy as np
import math
import random
import os
import torch
from torch import nn
import matplotlib.pyplot as plt

import torch.nn.functional as F
from lattice.lattice_base import LatticeBase
from lattice.lattice_util import check_square_lattice, reflect_to_cell

class p4mmClass(LatticeBase):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)
        
    def get_scaled_asym_unit_coord(self, coord, scale=1):
        eps = 1e-4
        
        _coord = self.get_natural_coord(coord)
        _cell_coord = (scale * _coord + eps) % 1
        _cell_coord =  torch.abs(_cell_coord - 0.5)

        _x, _y = _cell_coord[:, [0]], _cell_coord[:, [1]]
        _r_x, _r_y = reflect_to_cell(_x, _y, -1, 1, 0)
        cell_coord = self.get_pixel_coord(torch.concat((_r_x, _r_y), dim=1))
        
        return cell_coord



class p4Basis(p4mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_square_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=1)
    
    def get_module_rank(self):
        return 2

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        c_1 = torch.cos(2 * math.pi * _x)
        c_2 = torch.cos(2 * math.pi * _y)
        s_1 = torch.sin(2 * math.pi * _x)
        s_2 = torch.sin(2 * math.pi * _y)

        return torch.stack((ones, (c_1 - c_2) * s_1 * s_2), dim=3)


class p4mmBasis(p4mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_square_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=1)
    
    def get_module_rank(self):
        return 1

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)

        return torch.stack((ones, ), dim=3)


class p4gmBasis(p4mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_square_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=2)
    
    def get_module_rank(self):
        return 4

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        c_1 = torch.cos(2 * math.pi * _x)
        c_2 = torch.cos(2 * math.pi * _y)
        s_1 = torch.sin(2 * math.pi * _x)
        s_2 = torch.sin(2 * math.pi * _y)

        eta_1 = c_1 * c_2
        eta_2 = (c_1 - c_2) * s_1 * s_2

        return torch.stack((ones, eta_1, eta_2, eta_1 * eta_2), dim=3)
