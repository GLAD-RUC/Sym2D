import numpy as np
import torch
import math
from topology.fea_base import FEABase


class VTMBase(FEABase):
    def __init__(self, mesh, task,
        q0=1, k0=1, penal=2.5, pp=20, device=torch.device("cuda"), Eeps=1e-4):
        self.task = task
        self.q0 = q0
        self.k0 = k0
        self.pp = pp
        self.device = device

        self.t = None
        self.free = None
        matProp = {"penal": penal, "Eeps": Eeps}
        super().__init__(mesh, matProp, device)

        Ae = self.get_Ae()
        self.f0 = (Ae / 4) * np.array([1, 1, 1, 1])
        self.initialize_bc(task)
    
    def get_Ae(self):
        raise NotImplementedError
    
    def get_KE(self):
        raise NotImplementedError
    
    def initialize_bc(self, task):
        raise NotImplementedError
    
    def get_t(self):
        te = self.t[:, 0][self.edofMat].reshape(self.nelx * self.nely, 4)
        te_avg = np.mean(te, axis=1).reshape((self.nely, self.nelx), order="F")
        
        return te_avg
    
    def get_K_and_rhs(self, x):
        K = self.k0 * self.get_K_full(x)
        K_free = K[self.free, :][:, self.free]

        fe = (self.q0 * self.get_frhoe(x.flatten(order='F')))[:, None] * self.f0[None, :]
        fe = fe.reshape(self.nelx * self.nely, -1, order='F')
        f = np.zeros((self.ndof,))
        np.add.at(f, self.edofMat, fe)

        return 0.5 * (K_free + K_free.T), f[self.free, None]
    
    def get_adjoint_grad(self, x, K, M, maxiter):
        g = (np.sum(self.t ** self.pp) / self.ndof) ** (1 / self.pp)
        dgdt = g ** (1 - self.pp) * self.t ** (self.pp - 1) / self.ndof
        
        lamb = np.zeros((self.ndof, 1))
        lamb[self.free] = self.cg_solve(K, -dgdt[self.free], M, None, maxiter)

        le = lamb[:, 0][self.edofMat]
        te = self.t[:, 0][self.edofMat]
        dge1 = self.k0 * np.sum(le @ self.KE * te, axis=1).reshape((self.nely, self.nelx), order='F')
        dge2 = (self.q0 * (le @ self.f0[:, None])).reshape((self.nely, self.nelx), order='F')

        return g, self.get_dfrhoe(x) * (dge1 - dge2)
    
    def vtm_loss(self, density, maxiter=50):
        x = density.cpu().detach().numpy()
        K, rhs = self.get_K_and_rhs(x)
        
        if self.t is None:
            self.t = np.zeros((self.ndof, 1))
            t_last = None

        else:
            t_last = self.t[self.free]
        
        M = self.get_preconditioner(K)
        self.t[self.free] = self.cg_solve(K, rhs, M, t_last, maxiter)
        
        g, dg = self.get_adjoint_grad(x, K, M, maxiter)
        loss = torch.sum(density * torch.Tensor(dg).to(self.device))
        temp = self.get_t()

        return loss, g, temp


class ObliqueElemVTM(VTMBase):
    def __init__(self, nelx, nely, a, b, gamma, phi, task='cycle_a',
        q0=1, k0=1, penal=2.5, pp=20, device=torch.device("cuda"), Eeps=1e-4):
        
        mesh = mesh = {"nelx": nelx, "nely": nely, "lx": 2 * a, "ly": 2 * b, "numDOFPerNode": 1}
        self.gamma = gamma
        self.phi = phi
        
        super().__init__(mesh, task, q0, k0, penal, pp, device, Eeps)
    
    def get_Ae(self):
        a1 = np.array([self.lx * math.cos(self.phi), self.lx * math.sin(self.phi)], dtype=float)
        a2 = np.array([self.ly * math.cos(self.phi + self.gamma), self.ly * math.sin(self.phi + self.gamma)], dtype=float)

        # Element edge vectors
        e1 = a1 / float(self.nelx)
        e2 = a2 / float(self.nely)
        
        Ae = abs(e1[0] * e2[1] - e1[1] * e2[0])
        
        return Ae

    def get_KE(self):
        k = self.k0

        # Lattice vectors
        a1 = np.array([self.lx * math.cos(self.phi), self.lx * math.sin(self.phi)], dtype=float)
        a2 = np.array([self.ly * math.cos(self.phi + self.gamma), self.ly * math.sin(self.phi + self.gamma)], dtype=float)

        # Element edge vectors
        e1 = a1 / float(self.nelx)
        e2 = a2 / float(self.nely)

        # Node coordinates: BL, BR, TR, TL
        coords = np.array([
            [0.0, 0.0],                         # 1: BL
            [e1[0], e1[1]],                      # 2: BR
            [e1[0] + e2[0], e1[1] + e2[1]],      # 3: TR
            [e2[0], e2[1]]                       # 4: TL
        ], dtype=float)

        # 2x2 Gauss points on [-1,1]
        g = 1.0 / math.sqrt(3.0)
        gauss_pts = [-g, g]

        KE = np.zeros((4, 4), dtype=float)

        for xi in gauss_pts:
            for eta in gauss_pts:
                # dN/dxi, dN/deta for Q4 (node order: BL,BR,TR,TL)
                dN_dxi = np.array([
                    -(1.0 - eta) / 4.0,
                    (1.0 - eta) / 4.0,
                    (1.0 + eta) / 4.0,
                    -(1.0 + eta) / 4.0
                ], dtype=float)

                dN_deta = np.array([
                    -(1.0 - xi) / 4.0,
                    -(1.0 + xi) / 4.0,
                    (1.0 + xi) / 4.0,
                    (1.0 - xi) / 4.0
                ], dtype=float)

                # Jacobian J = coords^T @ dN, where dN = [[dN/dxi, dN/deta], ...]
                dN = np.stack([dN_dxi, dN_deta], axis=1)   # (4,2)
                J  = coords.T @ dN                         # (2,2)

                detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
                if detJ <= 0:
                    raise ValueError(
                        f"Non-positive detJ={detJ}. Check (lx,ly,gamma,phi) and orientation (expect sin(gamma)>0)."
                    )

                invJ = (1.0 / detJ) * np.array([
                    [ J[1, 1], -J[0, 1]],
                    [-J[1, 0],  J[0, 0]]
                ], dtype=float)

                # dN/dx, dN/dy for each node
                dN_dx = np.zeros(4, dtype=float)
                dN_dy = np.zeros(4, dtype=float)
                for a in range(4):
                    grad_ref = np.array([dN_dxi[a], dN_deta[a]], dtype=float)
                    grad_xy = invJ @ grad_ref
                    dN_dx[a] = grad_xy[0]
                    dN_dy[a] = grad_xy[1]

                # Build B matrix for scalar diffusion: (2x4)
                # grad(t) = B * t_e, where rows are [d/dx, d/dy]
                B = np.zeros((2, 4), dtype=float)
                B[0, :] = dN_dx
                B[1, :] = dN_dy

                # Constitutive: D = k * I (2x2)
                # KE += ∫ (∇N)^T D (∇N) dΩ = (B^T D B) detJ
                KE += (B.T @ (k * np.eye(2)) @ B) * detJ
        
        return KE

    def initialize_bc(self, task):
        dofs = np.arange(self.ndof)

        bc_cycle_a = dofs[0:((self.nelx + 1) // 2) * (self.nely + 1):(self.nely + 1)]
        bc_cycle_b = dofs[0:(self.nely + 1) // 2]

        if task == 'cycle_a':
            fixed = bc_cycle_a

        elif task == 'cycle_b':
            fixed = bc_cycle_b

        elif task == 'cycle_ab':
            fixed = np.union1d(bc_cycle_a, bc_cycle_b)

        free = np.setdiff1d(dofs, fixed)
        self.free = free
        self.fixed = fixed
