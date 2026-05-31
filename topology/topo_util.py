import numpy as np
import torch
import math
import kornia as K
import matplotlib.pyplot as plt


def vol_loss(density, volfrac):
    volfrac_density = torch.mean(density)
    return (volfrac_density / volfrac - 1) ** 2, volfrac_density.item()


def ccl_loss(density, num_iterations=1000, threshold=0.3):
    nelx, nely = density.shape

    with torch.no_grad():
        x_ccl = torch.clone(density).reshape(1, 1, nely, nelx)
        x_ccl[x_ccl > threshold] = 1  # 0.1
        x_ccl[x_ccl <= threshold] = 0
        x_labels = K.contrib.connected_components(x_ccl, num_iterations=num_iterations) / (nelx * nely)

        mask_ids = torch.unique(x_labels)
        mask_idx = []
        for nums in range(torch.unique(x_labels).shape[0]):
            mask_idx.append((x_labels == mask_ids[nums]).sum())

        id_bg = x_labels == mask_ids[0]
        id_to = x_labels == mask_ids[-1]
        small_cc_mask = ~(id_bg + id_to)

        x_labels[x_labels == mask_ids[0]] = 0
        x_labels[x_labels == mask_ids[-1]] = 1
        x_labels[small_cc_mask] = 0.5

    x_ccl_loss = density.reshape(1, 1, nely, nelx)
    ccl_loss = 1.0 * ((x_ccl_loss[small_cc_mask]) ** 1).sum()  # 1 is good

    return ccl_loss, x_labels
