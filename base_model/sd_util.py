import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import copy
import random
import os
from PIL import Image

def seed_everything(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True

def sds_loss(image, guidance_sd, guidance_scale=100, step_ratio=None,as_latent=False):
    loss = guidance_sd.train_step(image, guidance_scale=guidance_scale,step_ratio=step_ratio,as_latent=as_latent)
    return loss

def clip_loss(image, clip_model, text_feature):
    image = F.interpolate(image, (224, 224), mode="bilinear", align_corners=False)
    img_feature = clip_model.encode_image(image)

    return -torch.cosine_similarity(text_feature, img_feature, dim=-1).mean()
