from diffusers import (
    DDIMScheduler,
    DiffusionPipeline,
    StableDiffusionXLPipeline
)
import torch
import torch.nn as nn
import torch.nn.functional as F

class StableDiffusionXL(nn.Module): 
    def __init__(
        self,
        device,
        fp16=True,
        vram_O=False,
        sd_version="xl-base-1.0",
        hf_key=None,
        t_range=[0.02, 0.98],
        lora_path=None,
        lora_scale=1.0,
        **kwargs,
    ):
        super().__init__()

        self.device = device
        self.sd_version = sd_version
        
        model_key = "stabilityai/stable-diffusion-xl-base-1.0"
        
        self.fp16 = fp16
        self.dtype = torch.float16 if fp16 else torch.float32

        # Create model
        pipe = StableDiffusionXLPipeline.from_pretrained(model_key, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")

        if lora_path is not None:
            print(f"Loading LoRA weights from: {lora_path}")
            pipe.load_lora_weights(lora_path)
            pipe.fuse_lora(lora_scale=lora_scale)
            print(f"LoRA loaded with scale: {lora_scale}")
        else:
            print('No Lora\n')
        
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
        self.tokenizer_2 = pipe.tokenizer_2  # 新增：SDXL 的第二个 tokenizer
        self.text_encoder = pipe.text_encoder
        self.text_encoder_2 = pipe.text_encoder_2  # 新增：SDXL 的第二个 text encoder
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
        pos_embeds, neg_embeds, pooled_pos_embeds, pooled_neg_embeds = self.encode_prompt(
            prompts, device=self.device, num_images_per_prompt=1, 
            do_classifier_free_guidance=True, negative_prompt=negative_prompts
        )
        self.embeddings['pos'] = pos_embeds
        self.embeddings['neg'] = neg_embeds
        self.embeddings['pooled_pos'] = pooled_pos_embeds
        self.embeddings['pooled_neg'] = pooled_neg_embeds

    def encode_prompt(self, prompt, device, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt=None, prompt_2=None, negative_prompt_2=None):
        prompt = [prompt] if isinstance(prompt, str) else prompt
        if negative_prompt is not None:
            negative_prompt = [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
        
        batch_size = len(prompt)
        
        prompt_2 = prompt_2 or prompt
        negative_prompt_2 = negative_prompt_2 or negative_prompt
        tokenizers = [self.tokenizer, self.tokenizer_2]
        text_encoders = [self.text_encoder, self.text_encoder_2]
        
        prompt_embeds_list = []
        prompts = [prompt, prompt_2]
        
        for prompt_input, tokenizer, text_encoder in zip(prompts, tokenizers, text_encoders):
            text_inputs = tokenizer(
                prompt_input,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            
            prompt_embeds = text_encoder(text_inputs.input_ids.to(device), output_hidden_states=True)
            pooled_prompt_embeds = prompt_embeds[0]
            prompt_embeds = prompt_embeds.hidden_states[-2]
            prompt_embeds_list.append(prompt_embeds)
        
        prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)
        
        if do_classifier_free_guidance and negative_prompt is not None:
            negative_prompt_embeds_list = []
            uncond_tokens = [negative_prompt, negative_prompt_2]
            
            for negative_prompt_input, tokenizer, text_encoder in zip(uncond_tokens, tokenizers, text_encoders):
                uncond_input = tokenizer(
                    negative_prompt_input,
                    padding="max_length",
                    max_length=prompt_embeds.shape[1],
                    truncation=True,
                    return_tensors="pt",
                )
                
                negative_prompt_embeds = text_encoder(
                    uncond_input.input_ids.to(device),
                    output_hidden_states=True,
                )
                negative_pooled_prompt_embeds = negative_prompt_embeds[0]
                negative_prompt_embeds = negative_prompt_embeds.hidden_states[-2]
                negative_prompt_embeds_list.append(negative_prompt_embeds)
            
            negative_prompt_embeds = torch.concat(negative_prompt_embeds_list, dim=-1)
        else:
            negative_prompt_embeds = torch.zeros_like(prompt_embeds)
            negative_pooled_prompt_embeds = torch.zeros_like(pooled_prompt_embeds)
        
        return prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds
    
    def train_step(
        self,
        pred_rgb,
        step_ratio=None,
        guidance_scale=100,
        as_latent=False,
        original_size=(1024, 1024),
        crops_coords_top_left=(0, 0),
        target_size=(1024, 1024),
    ):
        
        batch_size = pred_rgb.shape[0]
        pred_rgb = pred_rgb.to(self.dtype)

        if as_latent:
            latents = pred_rgb
        else:
            # interp to 1024x1024 for SDXL
            pred_rgb_1024 = F.interpolate(pred_rgb, (1024, 1024), mode="bilinear", align_corners=False)
            # encode image into latents with vae, requires grad!
            latents = self.encode_imgs(pred_rgb_1024)

        with torch.no_grad():
            if step_ratio is not None:
                dynamic_max_step = self.max_step - int((self.max_step - self.min_step) * step_ratio * 0.9)
                t = torch.randint(self.min_step, dynamic_max_step + 1, (batch_size,), dtype=torch.long, device=self.device)
            else:
                t = torch.randint(self.min_step, self.max_step + 1, (batch_size,), dtype=torch.long, device=self.device)

            # w(t), sigma_t^2
            w = (1 - self.alphas[t]).view(batch_size, 1, 1, 1)

            # predict the noise residual with unet, No grad
            # add noise
            noise = torch.randn_like(latents)
            latents_noisy = self.scheduler.add_noise(latents, noise, t)
            # pred noise
            latent_model_input = torch.cat([latents_noisy] * 2)
            tt = torch.cat([t] * 2)

            embeddings = torch.cat([
                self.embeddings['neg'].expand(batch_size, -1, -1), 
                self.embeddings['pos'].expand(batch_size, -1, -1)
            ])
            
            add_text_embeds = torch.cat([
                self.embeddings['pooled_neg'].expand(batch_size, -1), 
                self.embeddings['pooled_pos'].expand(batch_size, -1)
            ])
            
            add_time_ids = self._get_add_time_ids(
                original_size, crops_coords_top_left, target_size, 
                dtype=embeddings.dtype
            )
            add_time_ids = torch.cat([add_time_ids] * 2, dim=0)
            add_time_ids = add_time_ids.to(device=self.device).repeat(batch_size, 1)
            
            added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}

            noise_pred = self.unet(
                latent_model_input, tt, encoder_hidden_states=embeddings,
                added_cond_kwargs=added_cond_kwargs
            ).sample

            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_cond - noise_pred_uncond
            )
            grad = w * (noise_pred - noise)            
            grad = torch.nan_to_num(grad)
            grad = grad.clamp(-1, 1)
                
        target = (latents - grad).detach()
        loss = 0.5 * F.mse_loss(latents.float(), target, reduction='sum') / latents.shape[0]

        return loss

    def _get_add_time_ids(self, original_size, crops_coords_top_left, target_size, dtype):
        add_time_ids = list(original_size + crops_coords_top_left + target_size)
        add_time_ids = torch.tensor([add_time_ids], dtype=dtype)
        return add_time_ids
    
    def upcast_vae(self):
        """
        from diffusers.models.attention_processor import (
            AttnProcessor2_0,
            FusedAttnProcessor2_0,
            XFormersAttnProcessor,
        )
        """
        dtype = self.vae.dtype
        self.vae.to(dtype=torch.float32)
        """
        use_torch_2_0_or_xformers = isinstance(
            self.vae.decoder.mid_block.attentions[0].processor,
            (
                AttnProcessor2_0,
                XFormersAttnProcessor,
                FusedAttnProcessor2_0,
            ),
        )
        """
        use_torch_2_0_or_xformers = True
        # if xformers or torch_2_0 is used attention block does not need
        # to be in float32 which can save lots of memory
        if use_torch_2_0_or_xformers:
            self.vae.post_quant_conv.to(dtype)
            self.vae.decoder.conv_in.to(dtype)
            self.vae.decoder.mid_block.to(dtype)
            
   
    def decode_latents(self, latents):
        if self.fp16:
            latents = latents.to(torch.float16)
            
        needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast

        if needs_upcasting:
            self.upcast_vae()
            latents = latents.to(next(iter(self.vae.post_quant_conv.parameters())).dtype)
        elif latents.dtype != self.vae.dtype:
            if torch.backends.mps.is_available():
                # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
                self.vae = self.vae.to(latents.dtype)

        # unscale/denormalize the latents
        # denormalize with the mean and std if available and not None
        has_latents_mean = hasattr(self.vae.config, "latents_mean") and self.vae.config.latents_mean is not None
        has_latents_std = hasattr(self.vae.config, "latents_std") and self.vae.config.latents_std is not None
        if has_latents_mean and has_latents_std:
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean).view(1, 4, 1, 1).to(latents.device, latents.dtype)
            )
            latents_std = (
                torch.tensor(self.vae.config.latents_std).view(1, 4, 1, 1).to(latents.device, latents.dtype)
            )
            latents = latents * latents_std / self.vae.config.scaling_factor + latents_mean
        else:
            latents = latents / self.vae.config.scaling_factor
            
        imgs = self.vae.decode(latents, return_dict=False)[0]
        imgs = (imgs / 2 + 0.5).clamp(0, 1)

        return imgs

    def encode_imgs(self, imgs):
        # imgs: [B, 3, H, W]
        # if self.fp16:
            # imgs = imgs.to(torch.float16)
        self.vae.to(torch.float32)
        imgs = imgs.to(torch.float32)
        imgs = 2 * imgs - 1

        posterior = self.vae.encode(imgs).latent_dist
        latents = posterior.sample() * self.vae.config.scaling_factor

        return latents

    def prompt_to_img(
        self,
        prompts,
        negative_prompts="",
        height=1024,
        width=1024,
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
        )

        # Img latents -> imgs
        imgs = self.decode_latents(latents)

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

        add_text_embeds = torch.cat([
            self.embeddings['pooled_neg'].expand(batch_size, -1),
            self.embeddings['pooled_pos'].expand(batch_size, -1),
        ])
        
        add_time_ids = self._get_add_time_ids(
            (H * 8, W * 8), (0, 0), (H * 8, W * 8), 
            dtype=embeddings.dtype
        )
        add_time_ids = torch.cat([add_time_ids] * 2, dim=0)
        add_time_ids = add_time_ids.to(device=self.device).repeat(batch_size, 1)
        added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}

        noise = torch.randn_like(latents)
        t_start = timesteps[0]
        latents = self.scheduler.add_noise(latents, noise, t_start)

        for t in timesteps:
            t_unet = t.to(device=self.device, dtype=self.unet.dtype)

            latent_model_input = torch.cat([latents] * 2)

            noise_pred = self.unet(
                latent_model_input,
                t_unet,
                encoder_hidden_states=embeddings,
                added_cond_kwargs=added_cond_kwargs,
            ).sample

            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_cond - noise_pred_uncond
            )

            latents = self.scheduler.step(
                noise_pred, t, latents
            ).prev_sample

        return latents

