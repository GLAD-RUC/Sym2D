import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from torchvision.utils import save_image
from PIL import Image
import math


class GrayScaleImageDataset(Dataset):
    def __init__(self, image_dir):
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx])
        return self.transform(image)


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None].float() * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class TimestepBlock(nn.Module):
    pass

class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x

def normalization(channels):
    groups = 32 if channels >= 32 else channels
    return nn.GroupNorm(groups, channels)


class ResBlock(TimestepBlock):
    def __init__(self, in_channels, emb_channels, out_channels=None):
        super().__init__()
        self.out_channels = out_channels or in_channels
        
        self.in_layers = nn.Sequential(
            normalization(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, self.out_channels, 3, padding=1)
        )
        
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, self.out_channels)
        )
        
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)
        )
        
        if self.out_channels == in_channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = nn.Conv2d(in_channels, self.out_channels, 1)

    def forward(self, x, emb):
        h = self.in_layers(x)
        
        emb_out = self.emb_layers(emb)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        h = h + emb_out
        
        h = self.out_layers(h)
        return self.skip_connection(x) + h


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
    def forward(self, x):
        return self.op(x)

class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.op(x)


class SimpleUNet(nn.Module):
    def __init__(self, c_in=1, c_out=1, model_channels=64, channel_mult=(1, 2, 2, 2)):
        super().__init__()
        
        # --- Time Embedding ---
        time_dim = model_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(model_channels),
            nn.Linear(model_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )
        
        self.down_blocks = nn.ModuleList([
            TimestepEmbedSequential(nn.Conv2d(c_in, model_channels, 3, padding=1))
        ])
        
        ch = model_channels
        input_block_chans = [ch]
        
        for level, mult in enumerate(channel_mult):
            out_ch = model_channels * mult
            for _ in range(2):
                self.down_blocks.append(
                    TimestepEmbedSequential(ResBlock(ch, time_dim, out_ch))
                )
                ch = out_ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                self.down_blocks.append(
                    TimestepEmbedSequential(Downsample(ch))
                )
                input_block_chans.append(ch)
                
        self.middle_block = TimestepEmbedSequential(
            ResBlock(ch, time_dim, ch),
            ResBlock(ch, time_dim, ch)
        )
        
        self.up_blocks = nn.ModuleList([])
        
        for level, mult in list(enumerate(channel_mult))[::-1]:
            out_ch = model_channels * mult
            for i in range(3):
                ich = input_block_chans.pop()
                self.up_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(ch + ich, time_dim, out_ch)
                    )
                )
                ch = out_ch
            if level != 0:
                self.up_blocks.append(
                    TimestepEmbedSequential(Upsample(ch))
                )
                
        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            nn.Conv2d(ch, c_out, 3, padding=1)
        )

    def forward(self, x, t):
        emb = self.time_mlp(t)
        
        hs = []
        h = x
        
        # 1. Down forward
        for module in self.down_blocks:
            h = module(h, emb)
            hs.append(h)
            
        # 2. Middle forward
        h = self.middle_block(h, emb)
        
        # 3. Up forward
        for module in self.up_blocks:
            if len(module) == 1 and isinstance(module[0], Upsample):
                h = module(h, emb)
            else:
                h = torch.cat([h, hs.pop()], dim=1)
                h = module(h, emb)
                
        # 4. Output
        return self.out(h)


class UnconditionalDDIM:
    def __init__(self, model, timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.model = model.to(device)
        self.timesteps = timesteps
        self.device = device
        
        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
    def get_loss(self, x_0):
        t = torch.randint(0, self.timesteps, (x_0.shape[0],), device=self.device).long()
        noise = torch.randn_like(x_0)
        
        alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        x_t = torch.sqrt(alpha_cumprod_t) * x_0 + torch.sqrt(1 - alpha_cumprod_t) * noise
        
        predicted_noise = self.model(x_t, t)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def ddim_sample(self, num_samples=16, shape=(1, 64, 64), ddim_steps=50, eta=0.0):
        self.model.eval()
        full_shape = (num_samples, *shape)
        x = torch.randn(full_shape, device=self.device)
        
        times = torch.linspace(-1, self.timesteps - 1, steps=ddim_steps + 1).long().to(self.device)
        times = list(reversed(times.tolist()))
        
        for i in range(len(times) - 1):
            t = times[i]
            t_prev = times[i + 1]
            t_tensor = torch.full((num_samples,), t, device=self.device, dtype=torch.long)
            
            pred_noise = self.model(x, t_tensor)
            
            alpha_bar_t = self.alphas_cumprod[t]
            alpha_bar_t_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=self.device)
            
            pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
            sigma = eta * torch.sqrt((1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev))
            dir_xt = torch.sqrt(1 - alpha_bar_t_prev - sigma**2) * pred_noise
            
            noise = torch.randn_like(x) if t_prev >= 0 else 0.
            x = torch.sqrt(alpha_bar_t_prev) * pred_x0 + dir_xt + sigma * noise
            
        self.model.train()
        x = (x.clamp(-1, 1) + 1) / 2
        return x


def save_checkpoint(model, optimizer, epoch, save_path):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpoint, save_path)
    

def load_checkpoint(model, optimizer, load_path, device):
    if os.path.exists(load_path):
        checkpoint = torch.load(load_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        return start_epoch
    else:
        return 0
    

class SmallDiffusionSDSGuidance(nn.Module):
    """SDS guidance for a custom 1-channel diffusion model (no VAE latent)."""
    def __init__(
        self,
        device,
        ckpt_path,
        image_size=64,
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        t_range=(0.02, 0.98),
    ):
        super().__init__()

        self.device = torch.device(device)
        self.image_size = image_size
        self.timesteps = timesteps

        self.unet = SimpleUNet(c_in=1, c_out=1).to(self.device)
        self.diffusion = UnconditionalDDIM(
            self.unet,
            timesteps=timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            device=str(self.device),
        )

        self._load_checkpoint(ckpt_path)

        self.unet.eval()
        self.unet.requires_grad_(False)

        self.alphas_cumprod = self.diffusion.alphas_cumprod
        self.min_step = int(self.timesteps * t_range[0])
        self.max_step = int(self.timesteps * t_range[1])

    def _load_checkpoint(self, ckpt_path):
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        self.unet.load_state_dict(state_dict)

    def _prepare_input(self, x):
        if x.dim() != 4 or x.shape[1] != 1:
            raise ValueError("Input must be [B, 1, H, W].")
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = F.interpolate(x, (self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return x

    def sds_loss(self, pred_x, step_ratio=None, grad_scale=1.0):
        """
        pred_x should be normalized to [-1, 1], shape [B, 1, H, W].
        Returns SDS loss whose gradient updates pred_x (not diffusion model).
        """
        pred_x = self._prepare_input(pred_x)
        batch_size = pred_x.shape[0]

        with torch.no_grad():
            if step_ratio is not None:
                dynamic_max_step = self.max_step - int((self.max_step - self.min_step) * step_ratio * 0.9)
                dynamic_max_step = max(dynamic_max_step, self.min_step)
                t = torch.randint(self.min_step, dynamic_max_step + 1, (batch_size,), device=self.device).long()
            else:
                t = torch.randint(self.min_step, self.max_step + 1, (batch_size,), device=self.device).long()

            alpha_bar_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
            noise = torch.randn_like(pred_x)
            x_t = torch.sqrt(alpha_bar_t) * pred_x + torch.sqrt(1.0 - alpha_bar_t) * noise

            pred_noise = self.unet(x_t, t)

            w = (1.0 - alpha_bar_t)
            grad = grad_scale * w * (pred_noise - noise)
            grad = torch.nan_to_num(grad).clamp(-1, 1)

        target = (pred_x - grad).detach()
        loss = 0.5 * F.mse_loss(pred_x.float(), target.float(), reduction="sum") / batch_size
        return loss

