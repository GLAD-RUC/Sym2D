import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from util import set_img_vis, set_latent_vis, set_one_channel_vis, img_tensor_2_img_array, linear_annealing, arrange_latent
from base_model.sd_util import sds_loss, seed_everything
from topology.topo_util import vol_loss
from topology.vtm import ObliqueElemVTM
from PIL import Image

# os.environ["CUDA_LAUNCH_BLOCKING"]="1"
# torch.autograd.set_detect_anomaly(True)

device = torch.device('cuda')
seed = 42
seed_everything(seed)


def save_gray_image(density, out_path):
    img = (density * 255.0).round().astype(np.uint8)
    Image.fromarray(img, mode="L").save(out_path)

    return density


def design_paper_cutting(imgrep, guidance_sd, pos_prompt, neg_prompt,
            vtm, white, red,
            vol_frac=0.35, vol_penal=1e4, conn_penal=10, end_binary_ratio=0,
            lr=1e-2, start_guidance_scale=100, end_guidance_scale=7.5, 
            sds_steps=201, use_scheduler=True, 
            output_visualize=True, img_path="./work_dir/image.png"):
    
    if output_visualize:
        plt.ion()
        fig, axes = plt.subplots(1, 3, figsize=(14, 7))
        latent_vis = set_latent_vis(axes[0])
        mask_vis = set_one_channel_vis(axes[1], title="mask", cmap="gray_r", vmin=0, vmax=1)
        temp_vis = set_one_channel_vis(ax=axes[2], title="temperature", cmap='jet', vmin=0, vmax=10)
    
    optimizer = torch.optim.AdamW([
            {'params': imgrep.parameters()},
        ], lr=lr, betas=(0.9, 0.99), eps=1e-15)

    if use_scheduler:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sds_steps, eta_min=1e-3)
    
    imgrep.to(device)
    guidance_sd.get_text_embeds(pos_prompt, neg_prompt)

    white_latent = torch.tensor(white)[None, :, None, None] * torch.ones((1, 1, nely, nelx))
    red_latent = torch.tensor(red)[None, :, None, None] * torch.ones((1, 1, nely, nelx))
    white_latent = white_latent.to(device)
    red_latent = red_latent.to(device)

    for epoch in tqdm(range(sds_steps)):
        optimizer.zero_grad()

        img = imgrep()

        mask = imgrep.get_mask(imgrep.nelx, imgrep.nely, 
            temp=0.02, c=white, thres=0.2,
            h=1, radius=2,
            kernel="linear")
        
        cell22_density = imgrep.get_cell_mask(vtm.nelx, vtm.nely, 
            temp=0.02, c=white, thres=0.2,
            num_cell_x=2, num_cell_y=2, 
            h=1, radius=2,
            kernel="linear")

        cfg = linear_annealing(start_guidance_scale, end_guidance_scale, epoch, sds_steps)
        step_ratio = linear_annealing(0, 1, epoch, sds_steps)
        binary_ratio = linear_annealing(0, end_binary_ratio, epoch, sds_steps)

        binary_img = mask * red_latent + (1 - mask) * white_latent
        img = (1 - binary_ratio) * img + binary_ratio * binary_img
       
        _sds_loss = sds_loss(img, guidance_sd, cfg, step_ratio, as_latent=True)
        _vol_loss, vol = vol_loss(cell22_density[0, 0], vol_frac)
        _conn_loss, g, temp = vtm.vtm_loss(cell22_density[0, 0], maxiter=500)
        loss = _sds_loss + vol_penal * _vol_loss + conn_penal * _conn_loss


        loss.backward()
        optimizer.step()

        if use_scheduler:
            lr_scheduler.step()
        
        if output_visualize:
            _latent = arrange_latent(img)
            latent_vis.set_array(_latent.cpu().detach().numpy())
            mask_vis.set_array(mask[0, 0].cpu().detach().numpy())
            temp_vis.set_array(temp)
            temp_vis.set_alpha(cell22_density[0, 0].cpu().detach().numpy())
            
            if epoch % 20 == 0:
                with torch.no_grad():
                    mask = imgrep.get_mask(imgrep.nelx * 4, imgrep.nely * 4, 
                        temp=0.02, c=white, thres=0.2,
                        h=1, radius=2,
                        kernel="linear",
                        x0=-imgrep.nelx // 2, y0=-imgrep.nely // 2, delta_x=imgrep.nelx * 2, delta_y=imgrep.nely * 2
                    )

                    gray_r_mask = (mask[0, 0] < 0.5).float().detach().cpu().numpy()
                    save_gray_image(gray_r_mask, img_path)
                    

            plt.pause(0.01)
    
    if output_visualize: 
        plt.cla()


if __name__ == "__main__":
    num_channels = 4
    
    res = 128
    nelx = res
    nely = res

    white = [2.3552, 0.2278, 1.1926, -1.0590]
    red = [-2.5665, -2.5835,  1.3475, -1.6393]

    from base_model.sdxl import StableDiffusionXL

    guidance_sd = StableDiffusionXL(device=device, fp16=True, vsd=False, 
                    lora_path="./base_model/weight/pytorch_lora_weights.safetensors", lora_scale=0.3)
    lr = 1e-2

    a = 3 * nelx // 4
    b = 3 * nelx // 4
    gamma = 2 * math.pi / 3
    phi = math.pi / 6
    x0 = nelx // 2
    y0 = nely // 2

    pos_prompt = "red Chinese paper cutting, snow flakes"
    neg_prompt = ""

    from lattice.p6mm_class import p6mmBasis

    imgrep = p6mmBasis(nelx, nely, num_channels,
                a, b, gamma, x0, y0, phi,
                l=16, t=2 ** 19, n_min=res, n_max=res * 2,
                init_type="normal", random_perturb=True)
    vtm = ObliqueElemVTM(math.ceil(a) * 2, math.ceil(b) * 2, a, b, gamma, phi, task="cycle_ab", q0=1e-4, k0=1, penal=4, pp=20)

    design_paper_cutting(imgrep, guidance_sd, pos_prompt, neg_prompt,
            vtm, white=white, red=red,
            vol_frac=0.5, vol_penal=3e3, conn_penal=1e2, end_binary_ratio=0.5,
            lr=lr, start_guidance_scale=100, end_guidance_scale=7.5, 
            sds_steps=500, use_scheduler=True, 
            output_visualize=True, img_path=f"./work_dir/paper_cutting_{pos_prompt}.png")
