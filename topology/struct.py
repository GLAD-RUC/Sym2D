import numpy as np
import torch
from scipy import sparse
import math
from topology.fea_base import FEABase


# https://comet-fenics.readthedocs.io/en/latest/demo/periodic_homog_elas/periodic_homog_elas.html
# Xia et al. Design of materials using topology optimization and energy-based homogenization approach in Matlab
class ObliqueElemHomogenizeStructFEA(FEABase):
    def __init__(self, nelx, nely, a, b, gamma, phi, penal=4, device=torch.device("cuda"), Eeps=1e-6):
        self.device = device
        self.gamma = gamma
        self.phi = phi
        self.u = None
        
        mesh = {"nelx": nelx, "nely": nely, "lx": a, "ly": b, "numDOFPerNode": 2}
        matProp = {"penal": penal, "Eeps": Eeps}

        self.nu = 0.3
        self.E0 = 1
        
        super().__init__(mesh, matProp, device)
        self.initialize_bc()
    
    def get_KE(self):
        nu = float(self.nu)

        # Plane stress constitutive matrix (Voigt: [xx, yy, xy])
        D = (1.0 / (1.0 - nu**2)) * np.array([
            [1.0, nu,  0.0],
            [nu,  1.0, 0.0],
            [0.0, 0.0, (1.0 - nu) / 2.0]
        ], dtype=float)

        # Lattice vectors in global coordinates (include phi)
        a1 = np.array([self.lx * math.cos(self.phi), self.lx * math.sin(self.phi)], dtype=float)
        a2 = np.array([self.ly * math.cos(self.phi + self.gamma), self.ly * math.sin(self.phi + self.gamma)], dtype=float)

        # Element edge vectors
        e1 = a1 / float(self.nelx)
        e2 = a2 / float(self.nely)

        # Node coordinates: BL, BR, TR, TL
        coords = np.array([
            [0.0, 0.0],         # 1: BL
            [e1[0], e1[1]],     # 2: BR
            [e1[0] + e2[0], e1[1] + e2[1]],  # 3: TR
            [e2[0], e2[1]]      # 4: TL
        ], dtype=float)

        # 2x2 Gauss points on [-1,1]
        g = 1.0 / math.sqrt(3.0)
        gauss_pts = [-g, g]

        KE = np.zeros((8, 8), dtype=float)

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

                # Jacobian J = [dx/dxi  dx/deta; dy/dxi  dy/deta]
                # J = sum_a [x_a;y_a] * [dN_dxi_a, dN_deta_a]
                J = np.zeros((2, 2), dtype=float)
                dN = np.stack([dN_dxi, dN_deta], axis=1)  # (4,2): [ [dN1/dxi, dN1/deta], ... ]
                J  = coords.T @ dN                        # (2,4) @ (4,2) -> (2,2)

                detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
                if detJ <= 0:
                    raise ValueError(
                        f"Non-positive detJ={detJ}. Check (lx,ly,gamma,phi) and orientation (expect sin(gamma)>0)."
                    )

                invJ = (1.0 / detJ) * np.array([
                    [ J[1, 1], -J[0, 1]],
                    [-J[1, 0],  J[0, 0]]
                ], dtype=float)

                # dN/dx, dN/dy for each node: [dN/dx; dN/dy] = invJ * [dN/dxi; dN/deta]
                dN_dx = np.zeros(4, dtype=float)
                dN_dy = np.zeros(4, dtype=float)
                for a in range(4):
                    grad_ref = np.array([dN_dxi[a], dN_deta[a]], dtype=float)
                    grad_xy = invJ @ grad_ref
                    dN_dx[a] = grad_xy[0]
                    dN_dy[a] = grad_xy[1]

                # Build B matrix (3x8)
                B = np.zeros((3, 8), dtype=float)
                for a in range(4):
                    ia = 2 * a
                    B[0, ia]     = dN_dx[a]  # eps_xx
                    B[1, ia + 1] = dN_dy[a]  # eps_yy
                    B[2, ia]     = dN_dy[a]  # gamma_xy
                    B[2, ia + 1] = dN_dx[a]

                # For 2-point Gauss in each direction, weights are 1
                KE += (B.T @ D @ B) * detJ

        return KE
    
    def initialize_bc(self):
        e0 = np.eye(3)
        ufixed = np.zeros((8, 3))

        # Lattice vectors
        a1 = np.array([self.lx * math.cos(self.phi), self.lx * math.sin(self.phi)], dtype=float)
        a2 = np.array([self.ly * math.cos(self.phi + self.gamma), self.ly * math.sin(self.phi + self.gamma)], dtype=float)
        
        alldof = np.arange(0, self.ndof)
        n1 = np.concatenate([self.nodenrs[-1, [0, -1]], self.nodenrs[0, [-1, 0]]])
        d1 = np.vstack([2 * n1, 2 * n1 + 1]).flatten(order="F")
        n3 = np.concatenate([self.nodenrs[1:-1, 0], self.nodenrs[-1, 1:-1]])
        d3 = np.vstack([2 * n3, 2 * n3 + 1]).flatten(order="F")
        n4 = np.concatenate([self.nodenrs[1:-1, -1], self.nodenrs[0, 1:-1]])
        d4 = np.vstack([2 * n4, 2 * n4 + 1]).flatten(order="F")
        d2 = np.setdiff1d(alldof, np.concatenate([d1, d3, d4]))

        for j in range(3):
            A = np.array([[e0[0, j], e0[2, j] / 2.], [e0[2, j] / 2., e0[1, j]]])
            ufixed[2:4, j] = A @ a1
            ufixed[6:8, j] = A @ a2
            ufixed[4:6, j] = ufixed[2: 4, j] + ufixed[6: 8, j]
        
        wfixed = np.vstack([
            np.tile(ufixed[2: 4, :], (self.nely - 1, 1)),
            np.tile(ufixed[6: 8, :], (self.nelx - 1, 1))
        ])

        self.ufixed = ufixed
        self.wfixed = wfixed
        self.d1 = d1
        self.d2 = d2
        self.d3 = d3
        self.d4 = d4

    def get_K_and_rhs(self, x):
        K = self.E0 * self.get_K_full(x)
        K = 0.5 * (K + K.T)

        Kr11 = K[self.d2, :][:, self.d2]
        Kr12 = K[self.d2, :][:, self.d3] + K[self.d2, :][:, self.d4]
        Kr21 = K[self.d3, :][:, self.d2] + K[self.d4, :][:, self.d2]
        Kr22 = K[self.d3, :][:, self.d3] + K[self.d4, :][:, self.d3] + K[self.d3, :][:, self.d4] + K[self.d4, :][:, self.d4]
        Kr = sparse.bmat([[Kr11, Kr12], [Kr21, Kr22]], format="csr")

        r1 = np.vstack([K[self.d2, :][:, self.d1] @ self.ufixed,
                (K[self.d3, :][:, self.d1] + K[self.d4, :][:, self.d1]) @ self.ufixed])
        r2 = np.vstack([K[self.d2, :][:, self.d4] @ self.wfixed,
                        (K[self.d3, :][:, self.d4] + K[self.d4, :][:, self.d4]) @ self.wfixed])
        rhs = -(r1 + r2)
        
        return Kr, rhs
    
    def get_adjoint_grad(self, x):
        Q  = np.zeros((3,3))
        frhoe_Qe = [[None]*3 for _ in range(3)]
        dQ = [[None]*3 for _ in range(3)]

        frhoe, dfrhoe = self.E0 * self.get_frhoe(x), self.E0 * self.get_dfrhoe(x)

        for i in range(3):
            for j in range(3):
                ue1, ue2 = self.u[:, i][self.edofMat], self.u[:, j][self.edofMat] # (nele,8)
                qe  = np.sum((ue1 @ self.KE) * ue2, axis=1).reshape((self.nely, self.nelx), order='F')
                frhoe_Qe[i][j] = frhoe * qe
                Q[i,j] = np.sum(frhoe_Qe[i][j])
                dQ[i][j] = dfrhoe * qe

        c  = (Q[0,0] + Q[1,1] + Q[0,1] + Q[1,0])
        dc = - (dQ[0][0] + dQ[1][1] + dQ[0][1] + dQ[1][0])
        
        dx = self.lx / self.nelx
        dy = self.ly / self.nely
        Ae = math.sin(self.gamma) * dx * dy
        energy_density = (frhoe_Qe[0][0] + frhoe_Qe[1][1] + frhoe_Qe[0][1] + frhoe_Qe[1][0]) / (2 * Ae)

        return c, dc, energy_density
    
    def mech_loss(self, density, maxiter):
        x = density.cpu().detach().numpy()
        K, rhs = self.get_K_and_rhs(x)
        d2d3 = np.concatenate([self.d2, self.d3])
        
        if self.u is None:
            self.u = np.zeros((self.ndof,3))
            self.u[self.d1] = self.ufixed
            u_last = None

        else:
            u_last = self.u[d2d3]
        
        M = self.get_preconditioner(K)
        self.u[d2d3] = self.cg_solve(K, rhs, M, u_last, maxiter)
        self.u[self.d4] = self.u[self.d3] + self.wfixed
        
        c, dc, energy_density = self.get_adjoint_grad(x)
        loss = torch.sum(density * torch.Tensor(dc).to(self.device))

        return loss, c, energy_density
