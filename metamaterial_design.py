from pathlib import Path
import numpy as np
from PIL import Image
import torch
from base_model.small_diffusion import SmallDiffusionSDSGuidance
from base_model.sd_util import seed_everything
import math


seed = 42
seed_everything(seed)

def save_gray_image(density, out_path):
    img = (density * 255.0).round().astype(np.uint8)
    Image.fromarray(img, mode="L").save(out_path)

    return density

def design_metamaterial(
    imgrep,
    ckpt_path,
    out_path,
    steps=300,
    lr=5e-2,
    device="cuda",
):

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    guidance = SmallDiffusionSDSGuidance(
        device=device,
        ckpt_path=ckpt_path,
        image_size=64,
        timesteps=1000,
        t_range=(0.02, 0.98),
    )
    
    imgrep = imgrep.to(device)
    optimizer = torch.optim.AdamW(imgrep.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-15)

    for i in range(steps):
        optimizer.zero_grad()
        pred = torch.tanh(imgrep())

        step_ratio = float(i) / float(max(steps - 1, 1))
        loss = guidance.sds_loss(pred, step_ratio=step_ratio)
        loss.backward()
        optimizer.step()

        if i % 50 == 0 or i == steps - 1:
            print(f"step {i:04d}/{steps} | loss={loss.item():.6f}")

    final_img = torch.tanh(imgrep()).detach()

    density = ((final_img.clamp(-1, 1) + 1.0) * 0.5)[0, 0]
    gray_r_density = (density < 0.5).float().detach().cpu().numpy()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    save_gray_image(gray_r_density, str(out_path))


if __name__ == "__main__":
    res = 128
    nelx = res
    nely = res
    
    a = nelx // 2
    b = nely // 2
    gamma = math.pi / 2
    phi = 0
    x0 = nelx // 2
    y0 = nely // 2
    phi = 0

    from lattice.p2mm_class import p1Basis

    imgrep = p1Basis(nelx, nely, 1,
                a, b, gamma, x0, y0, phi,
                l=16, t=2 ** 19, n_min=res, n_max=res * 2,
                init_type="normal", random_perturb=True)
    
    design_metamaterial(
        imgrep,
        ckpt_path="./base_model/weight/pytorch_diffusion_small.ckpt",
        out_path=f"./work_dir/metamaterial.png",
        steps=300,
        lr=1e-1,
        device="cuda"
    )
    
    
