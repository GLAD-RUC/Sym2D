import numpy as np
import math
import random
import os
import torch
from torch import nn
import matplotlib.pyplot as plt

import torch.nn.functional as F
from lattice.lattice_base import LatticeBase
from lattice.lattice_util import check_hexagonal_lattice, reflect_to_cell, get_natural_coord, get_pixel_coord


class p6mmClass(LatticeBase):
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
        cell_coord = self.get_pixel_coord(_cell_coord)

        x, y = cell_coord[:, [0]], cell_coord[:, [1]]
        _x, _y = get_natural_coord(x, y, self.a * scale, self.b * scale, math.pi / 2, 
                                    self.x0, self.y0, self.phi)
        
        _r_x, _r_y = reflect_to_cell(_x, _y, -math.sqrt(3), 1, 0)
        _r_x, _r_y = reflect_to_cell(_r_x, _r_y, 1 / math.sqrt(3), 1, - 1 / math.sqrt(3))
        _r_x, _r_y = reflect_to_cell(_r_x, _r_y, -1 / math.sqrt(3), 1, 0)
        _r_x, _r_y = reflect_to_cell(_r_x, _r_y, 1, 0, -0.5)

        x, y = get_pixel_coord(_r_x, _r_y, self.a * scale, self.b * scale, math.pi / 2, 
                                    self.x0, self.y0, self.phi)
        
        return torch.concat((x, y), dim=1)

class p3Basis(p6mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_hexagonal_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=1)
    
    def get_module_rank(self):
        return 4

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        phi_1 = torch.sin(2 * math.pi * _x) + torch.sin(2 * math.pi * (-_y)) + torch.sin(2 * math.pi * (_y - _x))
        phi_2 = torch.sin(2 * math.pi * (_x + _y)) + torch.sin(2 * math.pi * (_x - 2 * _y)) + torch.sin(2 * math.pi * (_y - 2 * _x))

        return torch.stack((ones, phi_1, phi_2, phi_1 * phi_2), dim=3)


class p3m1Basis(p6mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_hexagonal_lattice(a, b, gamma)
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
        phi_1 = torch.sin(2 * math.pi * _x) + torch.sin(2 * math.pi * (-_y)) + torch.sin(2 * math.pi * (_y - _x))

        return torch.stack((ones, phi_1), dim=3)


class p31mBasis(p6mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_hexagonal_lattice(a, b, gamma)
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
        phi_2 = torch.sin(2 * math.pi * (_x + _y)) + torch.sin(2 * math.pi * (_x - 2 * _y)) + torch.sin(2 * math.pi * (_y - 2 * _x))

        return torch.stack((ones, phi_2), dim=3)


class p6Basis(p6mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_hexagonal_lattice(a, b, gamma)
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
        phi_1 = torch.sin(2 * math.pi * _x) + torch.sin(2 * math.pi * (-_y)) + torch.sin(2 * math.pi * (_y - _x))
        phi_2 = torch.sin(2 * math.pi * (_x + _y)) + torch.sin(2 * math.pi * (_x - 2 * _y)) + torch.sin(2 * math.pi * (_y - 2 * _x))

        return torch.stack((ones, phi_1 * phi_2), dim=3)
    

class p6mmBasis(p6mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_hexagonal_lattice(a, b, gamma)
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

        return torch.stack((ones,), dim=3)
