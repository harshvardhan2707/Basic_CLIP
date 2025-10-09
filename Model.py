import torch
import torch.nn as nn
from Text_Encoder import TextEncoder
from Vision_Encoder import VisionEncoder
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, text_encoder_config, image_encoder_config):
        super().__init__()
        self.image_encoder = VisionEncoder(image_encoder_config.channels, image_encoder_config.patch_shape, image_encoder_config.image_shape, image_encoder_config.embedding_dim, image_encoder_config.num_heads, image_encoder_config.num_layers)
        self.text_encoder = TextEncoder(text_encoder_config.num_layers, text_encoder_config.embedding_dim, text_encoder_config.num_heads, text_encoder_config.mlp_ratio, text_encoder_config.vocab_size)
        self.T = nn.Parameter(torch.randn(1, 1))

    def forward(self, x):
        image_encod = self.image_encoder(x['images'])
        text_encod = self.text_encoder(x['tokens'], x['attention_masks'])
        image_encod = F.normalize(image_encod)
        text_encod = F.normalize(text_encod)
        logits = (image_encod @ text_encod.T) * torch.exp(self.T)
        return logits
        

