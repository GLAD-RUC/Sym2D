import pyamg
from pyamg import coarse_grid_solver
from pyamg.aggregation import smoothed_aggregation_solver
import numpy as np
import torch
import scipy
from scipy import sparse
from tqdm import tqdm
import math
import kornia as K
import matplotlib.pyplot as plt


# https://github.com/UW-ERSL/TOuNN/blob/main/FE.py
class FEABase:
    def __init__(self, mesh, matProp, device):
        self.nelx = mesh["nelx"]
        self.nely = mesh["nely"]
        self.lx = mesh["lx"]
        self.ly = mesh["ly"]
        self.numDOFPerNode = mesh["numDOFPerNode"]
        
        self.penal = matProp["penal"]
        self.Eeps = matProp["Eeps"]
        
        self.device = device

        self.KE = self.get_KE()
        self.initialize_2dgeometry()
    
    def get_KE(self):
        raise NotImplementedError

    def initialize_2dgeometry(self):
        self.numElems = self.nelx * self.nely
        self.ndof = self.numDOFPerNode * (self.nelx + 1) * (self.nely + 1)
        self.nodenrs = np.reshape(np.arange((self.nelx + 1) * (self.nely + 1)), (self.nely + 1, self.nelx + 1), order="F")
        
        if self.numDOFPerNode == 2:
            # 1: BL, 2: BR, 3: TR, 4: TL
            edofVec = np.reshape(2 * self.nodenrs[:-1, :-1] + 2, self.nelx * self.nely, order='F')
            offset = np.array([0, 1, 2 * self.nely + 2, 2 * self.nely + 3,
                2 * self.nely, 2 * self.nely + 1, -2, -1], dtype=int)
            
        elif self.numDOFPerNode == 1:
            edofVec = np.reshape(self.nodenrs[:-1, :-1] + 1,self.nelx * self.nely, order='F')
            offset = np.array([0, self.nely + 1, self.nely, -1], dtype=int)
        
        else:
            raise NotImplementedError
        
        self.edofMat = edofVec[:, None] + offset[None, :]
        self.iK = np.kron(self.edofMat, np.ones((4 * self.numDOFPerNode, 1))).flatten()
        self.jK = np.kron(self.edofMat, np.ones((1, 4 * self.numDOFPerNode))).flatten()
    
    def get_frhoe(self, x):
        return self.Eeps + (1 - self.Eeps) * x ** self.penal
    
    def get_dfrhoe(self, x):
        return self.penal * (1 - self.Eeps) * x ** (self.penal - 1)
    
    def get_K_full(self, x):
        sK = ((self.KE.flatten()[None, :]).T * self.get_frhoe(x.flatten(order='F'))[None, :]).flatten(order='F')
        K = sparse.coo_matrix((sK, (self.iK, self.jK)), shape=(self.ndof, self.ndof)).tocsr()

        return K
    
    def get_preconditioner(self, K):
        cgs = coarse_grid_solver('cg')
        ml = smoothed_aggregation_solver(K, coarse_solver=cgs)
        M = ml.aspreconditioner(cycle='V')

        return M
    
    def cg_solve(self, K, rhs, M, u_last, maxiter):
        us = []

        for i in range(rhs.shape[1]):
            if u_last is None:
                u, info = pyamg.krylov.cg(K, rhs[:, i], M=M, maxiter=maxiter, tol=1e-6)
            else:
                u, info = pyamg.krylov.cg(K, rhs[:, i], M=M, x0=u_last[:, i], maxiter=maxiter, tol=1e-6)
            
            us.append(u)

            if info != 0:
                print("CG not converged, info =", info)
        
        return np.stack(us, axis=1)
