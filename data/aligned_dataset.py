import os.path
from data.base_dataset import BaseDataset
from data.image_folder import make_dataset
from data.text_folder import make_dataset_txt
from PIL import Image
import numpy as np
import copy
import torchvision.transforms as transforms
import random
import re
import torch
import clip

class AlignedDataset(BaseDataset):
    def initialize(self, opt):
        self.opt = opt
        self.root = opt.dataroot

        ### input A (label maps)
        dir_A = '_A'
        self.dir_A = os.path.join(opt.dataroot, (opt.phase + dir_A))
        self.A_paths = sorted(make_dataset(self.dir_A)) #获取所有train_A的png路径(896)

        ### input B (real images)
        dir_B = '_B'
        self.dir_B = os.path.join(opt.dataroot, opt.phase + dir_B)
        self.B_paths = sorted(make_dataset(self.dir_B))

        ### mask
        self.dir_C = os.path.join(opt.dataroot, "cond", opt.phase)
        self.C_paths = sorted(make_dataset(self.dir_C))

        ### text
        self.dir_D = os.path.join(opt.dataroot, "text", opt.phase)
        self.D_paths = sorted([
            os.path.join(self.dir_D, f)
            for f in os.listdir(self.dir_D)
            if os.path.isfile(os.path.join(self.dir_D, f))
        ])

        self.dataset_size = len(self.A_paths)
      
    def __getitem__(self, index):
        ### input A (label maps)
        A_path = self.A_paths[index]
        A = Image.open(A_path).convert("RGB")
        transform_A = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        A_tensor = transform_A(A)
        #A_tensor = A_tensor.squeeze(0)

        B_path = self.B_paths[index]
        B = Image.open(B_path).convert('RGB')
        transform_B = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        B_tensor = transform_B(B)

        C_path = self.C_paths[index]
        C = Image.open(C_path)
        transform_C = transforms.ToTensor()
        C_tensor = transform_C(C) #0/1

        txt_path = self.D_paths[index]
        with open(txt_path, 'r', encoding='utf-8') as f:
            txt_str = ",".join(line.strip() for line in f if line.strip())
        txt_embedding = Text_Encode(txt_str)

        input_dict = {'label': A_tensor,'image': B_tensor,'mask':C_tensor,'text':txt_embedding,'path': A_path}

        return input_dict

    def __len__(self):
        return len(self.A_paths) // self.opt.batchSize * self.opt.batchSize

    def name(self):
        return 'AlignedDataset'

def Text_Encode(txt_str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    text = clip.tokenize([txt_str]).to(device)
    with torch.no_grad():
        tensor = model.encode_text(text)
    return tensor.float()

def normalize_parameter(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)
