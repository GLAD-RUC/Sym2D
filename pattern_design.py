import torch
import math
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from util import set_img_vis, set_latent_vis, img_tensor_2_img_array, linear_annealing, arrange_latent
from base_model.sd_util import sds_loss, seed_everything

from PIL import Image

# os.environ["CUDA_LAUNCH_BLOCKING"]="1"
# torch.autograd.set_detect_anomaly(True)

device = torch.device('cuda')
seed = 1234
seed_everything(seed)

def design_pattern(imgrep, guidance_sd, pos_prompt, neg_prompt,
            lr=1e-2, start_guidance_scale=100, end_guidance_scale=7.5, 
            sds_steps=201, gen_start_ratio=0.6, use_scheduler=True, 
            output_visualize=True, img_path="./work_dir/image.png"):
    
    if output_visualize:
        plt.ion()
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        img_vis = set_img_vis(axes[0])
        latent_vis = set_latent_vis(axes[1])
    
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
        
        anneal_cfg = linear_annealing(start_guidance_scale, end_guidance_scale, epoch, sds_steps)
        step_ratio = linear_annealing(0, gen_start_ratio, epoch, sds_steps)
        _sds_loss = sds_loss(img, guidance_sd, anneal_cfg, step_ratio, as_latent=True)
        
        loss = _sds_loss
        loss.backward()
        optimizer.step()

        if use_scheduler:
            lr_scheduler.step()
        
        if output_visualize:
            _latent = arrange_latent(img)
            latent_vis.set_array(_latent.cpu().detach().numpy())
            
            if epoch % 20 == 0:
                with torch.no_grad():
                    out_img = guidance_sd.decode_latents(img).to(torch.float32)
                    img_vis.set_array(out_img[0].permute(1, 2, 0).cpu().detach().numpy())

                    out_img = img_tensor_2_img_array(out_img)
                    Image.fromarray(out_img).save(img_path)

            plt.pause(0.01)
        
    latent = imgrep()
    latent = guidance_sd.denoise_latent_from_input(latents=latent, num_inference_steps=100, 
                start_ratio=gen_start_ratio, guidance_scale=end_guidance_scale)
    out_img = guidance_sd.decode_latents(latent).to(torch.float32)
    out_img = img_tensor_2_img_array(out_img)
    Image.fromarray(out_img).save(img_path)
    
    if output_visualize: 
        plt.cla()


if __name__ == "__main__":
    num_channels = 4

    res = 128
    nelx = res
    nely = res

    from base_model.sd import StableDiffusion

    guidance_sd = StableDiffusion(device='cuda', fp16=True)
    lr = 1e-2

    pos_prompt = "stained-glass mosaic fragments, simple polygon shards with thick lead outlines,"
    neg_prompt = "lowres, bad anatomy, error, extra digit, fewer digits, worst quality, watermark"
    
    a = nelx // 2
    b = nely // 2
    gamma = 2 * math.pi / 3
    phi = 0
    x0 = 0
    y0 = 0

    from lattice.p2mm_class import p1Basis

    imgrep = p1Basis(nelx, nely, num_channels,
                a, b, gamma, x0, y0, phi,
                l=16, t=2 ** 19, n_min=res, n_max=res * 2,
                init_type="normal", random_perturb=True)
    
    design_pattern(imgrep, guidance_sd, pos_prompt, neg_prompt,
        lr=lr, start_guidance_scale=100, end_guidance_scale=7.5, 
        sds_steps=800, gen_start_ratio=0.7, use_scheduler=True, 
        output_visualize=True, img_path=f"./work_dir/pattern_{pos_prompt}.png")
    