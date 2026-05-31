import numpy as np
import math
import random
import os
import torch
from torch import nn
import matplotlib.pyplot as plt

import torch.nn.functional as F
from lattice.lattice_base import LatticeBase
from lattice.lattice_util import check_oblique_lattice, check_rectangular_lattice


class p2mmClass(LatticeBase):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_scaled_asym_unit_coord(self, coord, scale=(1, 1)):
        eps = 1e-4
        _coord = self.get_natural_coord(coord)
        
        if isinstance(scale, tuple) or isinstance(scale, list):
            # _cell_coord_x = (_coord[:, [0]] + eps) % scale[0]
            # _cell_coord_y = (_coord[:, [1]] + eps) % scale[1]

            _cell_coord_x = (scale[0] * _coord[:, [0]] + eps) % 1
            _cell_coord_y = (scale[1] * _coord[:, [1]] + eps) % 1

            _cell_coord = torch.concat((_cell_coord_x, _cell_coord_y), dim=1)
        
        elif isinstance(scale, float) or isinstance(scale, int):
            _cell_coord = (_coord + eps) % scale

        # _x, _y = _cell_coord[:, [0]], _cell_coord[:, [1]]
        # _r_x, _r_y = reflect_to_cell(_x, _y, 1, 0, -0.5)   
        # _r_x, _r_y = reflect_to_cell(_x, _y, 0, 1, -0.5)
        _cell_coord =  torch.abs(_cell_coord - 0.5)
        cell_coord = self.get_pixel_coord(_cell_coord)

        return cell_coord
    
# p2mm Class

class p1Basis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_oblique_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(1, 1))
    
    def get_module_rank(self):
        return 4

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        s_1 = torch.sin(2 * math.pi * _x)
        s_2 = torch.sin(2 * math.pi * _y)

        return torch.stack((ones, s_1, s_2, s_1 * s_2), dim=3)


class p2Basis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_oblique_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(1, 1))
    
    def get_module_rank(self):
        return 2

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        s_1 = torch.sin(2 * math.pi * _x)
        s_2 = torch.sin(2 * math.pi * _y)

        return torch.stack((ones, s_1 * s_2), dim=3)


class pmBasis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_rectangular_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(1, 1))
    
    def get_module_rank(self):
        return 2

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        s_2 = torch.sin(2 * math.pi * _y)

        return torch.stack((ones, s_2), dim=3)


class pgBasis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_rectangular_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(1, 2))
    
    def get_module_rank(self):
        return 4

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        c_2 = torch.cos(2 * math.pi * _y)
        s_1 = torch.sin(2 * math.pi * _x)
        s_2 = torch.sin(2 * math.pi * _y)

        return torch.stack((ones, s_1 * s_2, c_2 * s_1, c_2 * s_2), dim=3)


class cmBasis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_rectangular_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(2, 2))
    
    def get_module_rank(self):
        return 4

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        c_1 = torch.cos(2 * math.pi * _x)
        c_2 = torch.cos(2 * math.pi * _y)
        s_2 = torch.sin(2 * math.pi * _y)

        return torch.stack((ones, c_1 * c_2, c_1 * s_2, c_2 * s_2), dim=3)


class p2mmBasis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_rectangular_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(1, 1))
    
    def get_module_rank(self):
        return 1

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)

        return torch.stack((ones, ), dim=3)


class p2mgBasis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_rectangular_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(2, 1))
    
    def get_module_rank(self):
        return 2

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        s_1 = torch.sin(2 * math.pi * _x)
        s_2 = torch.sin(2 * math.pi * _y)

        return torch.stack((ones, s_1 * s_2), dim=3)


class p2ggBasis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_rectangular_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(2, 2))
    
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
        s_1_s_2 = s_1 * s_2

        return torch.stack((ones, c_1 * c_2, c_1 * s_1_s_2, c_2 * s_1_s_2), dim=3)
    

class c2mmBasis(p2mmClass):
    def __init__(self, nelx, nely, num_channels,
                a, b, gamma=math.pi / 2, x0=0., y0=0., phi=0.,
                l=16, t=2 ** 19, n_min=128, n_max=128, 
                init_type="normal", random_perturb=True):
        check_rectangular_lattice(a, b, gamma)
        super().__init__(nelx, nely, num_channels,
                        a, b, gamma, x0, y0, phi,
                        l, t, n_min, n_max, 
                        init_type, random_perturb)

    def get_asym_unit_coord(self, coord):
        return self.get_scaled_asym_unit_coord(coord, scale=(2, 2))
    
    def get_module_rank(self):
        return 2

    def get_module_basis(self, coord):
        _coord = self.get_natural_coord(coord)
        _x, _y = _coord[:, 0], _coord[:, 1]

        ones = torch.ones_like(_x)
        c_1 = torch.cos(2 * math.pi * _x)
        c_2 = torch.cos(2 * math.pi * _y)

        return torch.stack((ones, c_1 * c_2), dim=3)
