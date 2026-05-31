import math
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.nn.functional as F
from util import set_img_vis, set_latent_vis, set_one_channel_vis, \
    img_tensor_2_img_array, linear_annealing, arrange_latent, heaviside_projection

from base_model.sd_util import sds_loss, seed_everything
from topology.topo_util import vol_loss
from topology.vtm import ObliqueElemVTM
from topology.struct import ObliqueElemHomogenizeStructFEA

from PIL import Image

# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
# torch.autograd.set_detect_anomaly(True)

device = torch.device('cuda')
seed = 1234
seed_everything(seed)

def mask_img(soft_mask, img, white):
    binary_mask = (soft_mask >= 0.5).float()
    white_tensor = torch.tensor(white)[None, :, None, None].to(device) * torch.ones((1, 1, img.shape[-2], img.shape[-1])).to(device)
    masked_img = binary_mask * img + (1 - binary_mask) * white_tensor

    return masked_img
    

def design_topology(imgrep, guidance_sd, pos_prompt, neg_prompt,
            vtm, white, strcut_fea,
            vol_frac=0.35, vol_penal=5e3, conn_penal=10, sds_penal=0.2,
            lr=1e-2, start_guidance_scale=100, end_guidance_scale=7.5, 
            sds_steps=201, gen_start_ratio=0.9, use_scheduler=True, 
            output_visualize=True, img_path="./work_dir/image.png"):
    
    if output_visualize:
        plt.ion()
        fig, axes = plt.subplots(1, 5, figsize=(14, 7))
        img_vis = set_img_vis(axes[0])
        latent_vis = set_latent_vis(axes[1])
        mask_vis = set_one_channel_vis(axes[2], title="mask", cmap="gray_r", vmin=0, vmax=1)
        temp_vis = set_one_channel_vis(ax=axes[3], title="temperature", cmap='jet', vmin=0, vmax=10)
        energy_vis = set_one_channel_vis(ax=axes[4], title="bulk energy", cmap="magma", vmin=0, vmax=2)
    
    optimizer = torch.optim.AdamW([
            {'params': imgrep.parameters()},
        ], lr=lr, betas=(0.9, 0.99), eps=1e-15)

    if use_scheduler:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sds_steps, eta_min=1e-3)
    
    imgrep.to(device)
    guidance_sd.get_text_embeds(pos_prompt, neg_prompt)

    for epoch in tqdm(range(sds_steps)):
        optimizer.zero_grad()

        img = imgrep()
        mask_thres = 2.5
        
        mask = imgrep.get_mask(imgrep.nelx, imgrep.nely, 
            temp=0.1, c=white, thres=0.3, mask_thres=mask_thres,
            h=1, radius=3,
            kernel="linear")
        
        cell_density = imgrep.get_cell_mask(strcut_fea.nelx, strcut_fea.nely, 
            temp=0.1, c=white, thres=0.3, mask_thres=mask_thres,
            num_cell_x=1, num_cell_y=1, 
            h=1, radius=3,
            kernel="linear")
        
        cell2x2_density = imgrep.get_cell_mask(vtm.nelx, vtm.nely, 
            temp=0.1, c=white, thres=0.3, mask_thres=mask_thres,
            num_cell_x=2, num_cell_y=2, 
            h=1, radius=3,
            kernel="linear")

        beta = linear_annealing(1, 8, epoch, steps=sds_steps)
        cell_density = heaviside_projection(cell_density, beta=beta, eta=0.3)

        cfg = linear_annealing(start_guidance_scale, end_guidance_scale, epoch, sds_steps)
        step_ratio = linear_annealing(0, 1, epoch, sds_steps)
        
        _sds_loss = sds_loss(img, guidance_sd, cfg, step_ratio, as_latent=True)
        _vol_loss, vol = vol_loss(cell_density[0, 0], vol_frac)
        _conn_loss, g, temp = vtm.vtm_loss(cell2x2_density[0, 0], maxiter=500)
        _mech_loss, c, energy = strcut_fea.mech_loss(cell_density[0, 0], maxiter=500)
        loss = sds_penal * _sds_loss + vol_penal * _vol_loss + conn_penal * _conn_loss + _mech_loss

        loss.backward()
        optimizer.step()

        if use_scheduler:
            lr_scheduler.step()
        
        if output_visualize:
            _latent = arrange_latent(img)
            latent_vis.set_array(_latent.cpu().detach().numpy())
            mask_vis.set_array(mask[0, 0].cpu().detach().numpy())
            temp_vis.set_array(temp)
            temp_vis.set_alpha(cell2x2_density[0, 0].cpu().detach().numpy())
            energy_vis.set_array(energy)
            energy_vis.set_alpha(cell_density[0, 0].cpu().detach().numpy())
            
            if epoch % 20 == 0:
                with torch.no_grad():
                    latent = mask_img(mask, img, white)
                    out_img = guidance_sd.decode_latents(latent).to(torch.float32)
                    
                    out_mask = F.interpolate(mask, size=(out_img.shape[-2], out_img.shape[-1]),
                        mode="bilinear", align_corners=False)
                    out_img = mask_img(out_mask, out_img, white=(1, 1, 1))
                    img_vis.set_array(out_img[0].permute(1, 2, 0).cpu().detach().numpy())
                    out_img = img_tensor_2_img_array(out_img)
                    
                    Image.fromarray(out_img).save(img_path)

            plt.pause(0.01)
    
    latent = guidance_sd.denoise_latent_from_input(latents=latent, num_inference_steps=100, 
                    start_ratio=gen_start_ratio, guidance_scale=end_guidance_scale)
    latent = mask_img(mask, latent, white)
    out_img = guidance_sd.decode_latents(latent).to(torch.float32)
    
    out_mask = F.interpolate(mask, size=(out_img.shape[-2], out_img.shape[-1]),
        mode="bilinear", align_corners=False)
    out_img = mask_img(out_mask, out_img, white=(1, 1, 1))
    out_img = img_tensor_2_img_array(out_img)
    Image.fromarray(out_img).save(img_path)
    
    if output_visualize: 
        plt.cla()


if __name__ == "__main__":
    num_channels = 4
    
    res = 128
    nelx = res
    nely = res
    
    from base_model.sdxl import StableDiffusionXL
    white = [ 2.1738,  1.4434, -0.0317, -1.1631]
    # guidance_sd = StableDiffusionXL(device='cuda',fp16=True)
    guidance_sd = StableDiffusionXL(device=device, fp16=True,
                    lora_path="./base_model/weight/pytorch_lora_weights.safetensors", lora_scale=0.3)
    lr = 1e-2

    pos_prompt = "golden, Baroque style" + ", tessellation," + "pure white background"
    # pos_prompt = "Persian carpet style"  + ", tessellation," + "pure white background"
    neg_prompt = "lowres, bad anatomy, error, extra digit, fewer digits, worst quality, watermark, 3d, shadow, blur"

    a = nelx // 2
    b = nely // 2
    gamma = math.pi / 2
    phi = 0
    x0 = 0
    y0 = 0
    phi = 0

    from lattice.p2mm_class import p1Basis

    imgrep = p1Basis(nelx, nely, num_channels,
                a, b, gamma, x0, y0, phi,
                l=16, t=2 ** 19, n_min=res, n_max=res * 2,
                init_type="normal", random_perturb=True)
    struct_fea = ObliqueElemHomogenizeStructFEA(math.ceil(a), math.ceil(b), a, b, gamma, phi, 
        penal=10, Eeps=1e-6, device=device)
    vtm = ObliqueElemVTM(math.ceil(a), math.ceil(b), a, b, gamma, phi, 
        task="cycle_ab", q0=1e-4, k0=1, penal=5, pp=20, Eeps=1e-4, device=device)
    
    design_topology(imgrep, guidance_sd, pos_prompt, neg_prompt,
        vtm, white, struct_fea,
        vol_frac=0.45, vol_penal=3e4, conn_penal=1e2, sds_penal=0.3,
        lr=lr, start_guidance_scale=50, end_guidance_scale=7.5, 
        sds_steps=801, gen_start_ratio=0.5, use_scheduler=True, 
        output_visualize=True, img_path=f"./work_dir/topology_{pos_prompt}.png")
