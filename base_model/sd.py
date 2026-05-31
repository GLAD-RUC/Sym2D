from diffusers import (
    DDIMScheduler,
    StableDiffusionPipeline,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

class StableDiffusion(nn.Module):
    def __init__(
        self,
        device,
        fp16=True,
        vram_O=False,
        sd_version="2.1",
        hf_key=None,
        t_range=[0.02, 0.98],
        **kwargs,
    ):
        super().__init__()

        self.device = device
        self.sd_version = sd_version

        if hf_key is not None:
            print(f"[INFO] using hugging face custom model key: {hf_key}")
            model_key = hf_key
        elif self.sd_version == "2.1":
            model_key = "stabilityai/stable-diffusion-2-1-base"
        elif self.sd_version == "2.0":
            model_key = "stabilityai/stable-diffusion-2-base"
        elif self.sd_version == "1.5":
            model_key = "runwayml/stable-diffusion-v1-5"
        else:
            raise ValueError(
                f"Stable-diffusion version {self.sd_version} not supported."
            )

        self.fp16 = fp16
        self.dtype = torch.float16 if fp16 else torch.float32

        # Create model
        pipe = StableDiffusionPipeline.from_pretrained(
            model_key, torch_dtype=self.dtype
        )

        if vram_O:
            pipe.enable_sequential_cpu_offload()
            pipe.enable_vae_slicing()
            pipe.unet.to(memory_format=torch.channels_last)
            pipe.enable_attention_slicing(1)
            # pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)

        self.vae = pipe.vae
        self.tokenizer = pipe.tokenizer
        self.text_encoder = pipe.text_encoder
        self.unet = pipe.unet

        self.scheduler = DDIMScheduler.from_pretrained(
            model_key, subfolder="scheduler", torch_dtype=self.dtype
        )

        del pipe

        self.num_train_timesteps = self.scheduler.config.num_train_timesteps
        self.min_step = int(self.num_train_timesteps * t_range[0])
        self.max_step = int(self.num_train_timesteps * t_range[1])
        self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)
        self.alphas = self.scheduler.alphas_cumprod  # for convenience

        self.embeddings = {}

    @torch.no_grad()
    def get_text_embeds(self, prompts, negative_prompts):
        pos_embeds = self.encode_text(prompts)  # [1, 77, 768]
        neg_embeds = self.encode_text(negative_prompts)
        self.embeddings['pos'] = pos_embeds
        self.embeddings['neg'] = neg_embeds

    
    def encode_text(self, prompt):
        # prompt: [str]
        inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        embeddings = self.text_encoder(inputs.input_ids.to(self.device))[0]
        return embeddings
    
    def train_step(
        self,
        pred_rgb,
        step_ratio=None,
        guidance_scale=100,
        as_latent=False,
    ):
        
        batch_size = pred_rgb.shape[0]
        pred_rgb = pred_rgb.to(self.dtype)

        if as_latent:
            latents = pred_rgb
            
        else:
            # interp to 512x512 to be fed into vae
            pred_rgb_512 = F.interpolate(pred_rgb, (512, 512), mode="bilinear", align_corners=False)
            # encode image into latents with vae, requires grad!
            latents = self.encode_imgs(pred_rgb_512)

        with torch.no_grad():
            if step_ratio is not None:
                # dreamtime-like
                dynamic_max_step = self.max_step - int((self.max_step - self.min_step) * step_ratio * 0.9)
                t = torch.randint(self.min_step, dynamic_max_step + 1, (batch_size,), dtype=torch.long, device=self.device)
            else:
                t = torch.randint(self.min_step, self.max_step + 1, (batch_size,), dtype=torch.long, device=self.device)

            # w(t), sigma_t^2
            w = (1 - self.alphas[t]).view(batch_size, 1, 1, 1)

            # predict the noise residual with unet, NO grad!
            # add noise
            noise = torch.randn_like(latents)
            latents_noisy = self.scheduler.add_noise(latents, noise, t)
            # pred noise
            latent_model_input = torch.cat([latents_noisy] * 2)
            tt = torch.cat([t] * 2)

            embeddings = torch.cat([self.embeddings['pos'].expand(batch_size, -1, -1), self.embeddings['neg'].expand(batch_size, -1, -1)])

            noise_pred = self.unet(
                latent_model_input, tt, encoder_hidden_states=embeddings
            ).sample

            # perform guidance (high scale from paper!)
            noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_cond - noise_pred_uncond
            )

            grad = w * (noise_pred - noise)
            grad = torch.nan_to_num(grad)
            # Avoid NaN
            grad = grad.clamp(-1, 1)
    
        # denoised result
        target = (latents - grad).detach()
        
        loss = 0.5 * F.mse_loss(latents.float(), target, reduction='sum') / latents.shape[0]

        return loss

    def train_step2(self,
        pred_rgb,
        step_ratio=None,
        guidance_scale=100,
        as_latent=False,
        target_img=None,
        ):
        batch_size = pred_rgb.shape[0]
        pred_rgb = pred_rgb.to(self.dtype)
        if target_img is None:
            with torch.no_grad():
                if as_latent:
                    latents = F.interpolate(
                        pred_rgb, (32, 32), mode='bicubic', align_corners=False) * 2 - 1
                else:
                    pred_rgb_256 = F.interpolate(
                        pred_rgb, (256, 256), mode='bicubic', align_corners=False)
                    latents = self.encode_imgs(pred_rgb_256.to(self.dtype))

                step=int((1-step_ratio)*self.num_train_timesteps)
                t = torch.tensor(step, dtype=torch.long,
                                    device=self.device).unsqueeze(0)
                t_expand = t.repeat(batch_size)

                latents_noisy = latents

                scheduler = DDIMScheduler.from_config(
                    self.scheduler.config)
                scheduler.set_timesteps(50)

                @torch.no_grad()
                def pred_noise(latent_model_input, tt, uncond=False):
                    latent_model_input = torch.cat([latent_model_input] * 2)
                    tt = torch.cat([tt] * 2)
                    embeddings = torch.cat([self.embeddings['pos'].expand(batch_size, -1, -1), self.embeddings['neg'].expand(batch_size, -1, -1)])
                    noise_pred = self.unet(
                        latent_model_input, tt, encoder_hidden_states=embeddings
                    ).sample
                    # perform guidance (high scale from paper!)
                    noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (
                        noise_pred_cond - noise_pred_uncond
                    )
                    return noise_pred

                latents_noisy = self.scheduler.add_noise(
                    latents_noisy, torch.randn_like(latents), t[0])

                for tt in scheduler.timesteps:
                    if tt > t[0]:
                        continue
                    tt_expand = tt.repeat(batch_size).to(self.device)
                    noise_pred = pred_noise(latents_noisy, tt_expand)
                    latents_noisy = scheduler.step(noise_pred, tt, latents_noisy).prev_sample.to(
                        latents.dtype).clone().detach()
                pred_latents = latents_noisy
                target_img = self.decode_latents(pred_latents)
        
        real_target_img = F.interpolate(
            target_img, (pred_rgb.shape[-2], pred_rgb.shape[-1]), mode='bilinear', align_corners=False)
        loss = F.l1_loss(pred_rgb, real_target_img.to(
            pred_rgb), reduction='sum')/pred_rgb.shape[0]

        return loss, target_img

    def decode_latents(self, latents):
        if self.fp16:
            latents = latents.to(torch.float16)
        latents = 1 / self.vae.config.scaling_factor * latents

        imgs = self.vae.decode(latents).sample
        imgs = (imgs / 2 + 0.5).clamp(0, 1)

        return imgs

    def encode_imgs(self, imgs):
        # imgs: [B, 3, H, W]
        if self.fp16:
            imgs = imgs.to(torch.float16)
        imgs = 2 * imgs - 1

        posterior = self.vae.encode(imgs).latent_dist
        latents = posterior.sample() * self.vae.config.scaling_factor

        return latents

    def prompt_to_img(
        self,
        prompts,
        negative_prompts="",
        height=512,
        width=512,
        num_inference_steps=50,
        guidance_scale=7.5,
        latents=None,
    ):
        if isinstance(prompts, str):
            prompts = [prompts]

        if isinstance(negative_prompts, str):
            negative_prompts = [negative_prompts]

        # Prompts -> text embeds
        self.get_text_embeds(prompts, negative_prompts)
        
        # Text embeds -> img latents
        latents = self.produce_latents(
            height=height,
            width=width,
            latents=latents,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )  # [1, 4, 64, 64]

        # Img latents -> imgs
        imgs = self.decode_latents(latents)  # [1, 3, 512, 512]

        # Img to Numpy
        imgs = imgs.detach().cpu().permute(0, 2, 3, 1).numpy()
        imgs = (imgs * 255).round().astype("uint8")

        return imgs
    
    @torch.no_grad()
    def denoise_latent_from_input(
        self,
        latents,                  # [B, 4, H, W]
        num_inference_steps=50,
        start_ratio=0.6,
        guidance_scale=7.5
    ):
        

        device = self.device
        unet_dtype = self.unet.dtype
        latents = latents.to(device=device, dtype=unet_dtype)

        B, _, H, W = latents.shape

        device = latents.device
        batch_size = latents.shape[0]
        self.scheduler.set_timesteps(num_inference_steps)

        timesteps = self.scheduler.timesteps
        start_step = int(len(timesteps) * start_ratio)
        timesteps = timesteps[start_step:]
        embeddings = torch.cat([
            self.embeddings['neg'].expand(batch_size, -1, -1),
            self.embeddings['pos'].expand(batch_size, -1, -1),
        ])
        
        noise = torch.randn_like(latents)
        t_start = timesteps[0]
        latents = self.scheduler.add_noise(latents, noise, t_start)

        for t in timesteps:
            t_unet = t.to(device=self.device, dtype=self.unet.dtype)

            latent_model_input = torch.cat([latents] * 2)

            noise_pred = self.unet(
                latent_model_input, t, encoder_hidden_states=embeddings
            ).sample

            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_cond - noise_pred_uncond
            )

            latents = self.scheduler.step(
                noise_pred, t, latents
            ).prev_sample

        return latents
