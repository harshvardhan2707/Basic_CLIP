from datasets.load import load_dataset
import torch
from torch.utils.data import DataLoader, Dataset
import os
import torch
from torchvision import transforms
from PIL import Image
import json
from transformers import AutoTokenizer
import random
import sys


class COCOCaptionsDataset(Dataset):
    def __init__(self, tokenizer, block_size, shape, split, images_path, json_path):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.shape = shape
        self.split = split
        self.images_path = images_path
        self.json_path = json_path
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        if(split=="train"):
            self.transform = transforms.Compose([
            transforms.Resize(shape),
            transforms.RandomRotation(10, fill=0),  
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
                shear=5,
                fill=0
            ),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
            ])
        else:
            self.transform = transforms.Compose([
            transforms.Resize(shape),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
            ])
        with open(json_path, 'r', encoding='utf-8') as f:
            self.captions_data = json.load(f)
        self.idx_map = []
        # breakpoint()
        self.keys = list(self.captions_data.keys())

        for fname in self.keys:
            choice = random.choice(self.captions_data[fname])
            tokens = self.tokenizer(choice, max_length = block_size, truncation=True, return_tensors="pt", padding='max_length')
            self.idx_map.append((fname, tokens ))
            # breakpoint()


    def __len__(self):
        return len(self.idx_map)
    
    def __getitem__(self, idx):
        img_name, token_ids = self.idx_map[idx]
        source_img_path = os.path.join(self.images_path, img_name)
        img = Image.open(source_img_path)
        if(img.mode in ("L", "I", "F")):
            img = img.convert("RGB")
        img = self.transform(img)
        return {'img': img.detach().clone().float(), 
                'token_ids': token_ids['input_ids'].detach().clone().squeeze(0).long(),
                'attention_masks': token_ids['attention_mask'].detach().clone().squeeze(0).long()
                }
        
def collate_fn(batch):
    imgs = torch.stack([b['img'] for b in batch], dim=0)
    tokens = torch.stack([b['token_ids'] for b in batch], dim=0)
    attention_masks = torch.stack([b['attention_masks'] for b in batch], dim=0)
    return {'images': imgs,'tokens': tokens,'attention_masks': attention_masks}

if __name__ == "__main__":

    tokenizer = AutoTokenizer.from_pretrained(f"{sys.argv[1]}")
    tokenizer.pad_token = tokenizer.eos_token
    F = tokenizer("Hello", max_length = 256, truncation=True, return_tensors="pt")
    block_size = 256
    batch_size = 32
    dataset= COCOCaptionsDataset(tokenizer = tokenizer, block_size = block_size, shape = (224,224), split = "train", images_path = f"{sys.argv[2]}", json_path = f"{sys.argv[3]}")
    # dataset = COCOCaptionsDataset(txt_dir = f"{input('Enter text corpus path:')}", tokenizer = tokenizer, block_size = block_size)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True, drop_last = True, collate_fn = collate_fn)
    for batch in dataloader:
        breakpoint()
    X = next(dataloader)