"""Read the official CIFAR-10 validation/test images with fixed preprocessing."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision.datasets import CIFAR10
from torchvision import transforms

ROOT=Path(__file__).resolve().parent

class ImageSubset(Dataset):
    def __init__(self,dataset,indices,transform):
        self.dataset,self.indices,self.transform=dataset,list(indices),transform
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        image,label=self.dataset[self.indices[index]]
        return self.transform(image),label

def evaluation_loader(config,split,data_dir):
    raw=CIFAR10(str(data_dir),train=split=='val',download=False)
    if split=='val':
        saved=json.loads((ROOT/'results/validation_split.json').read_text(encoding='utf-8'))
        digest=hashlib.sha256(np.asarray(raw.targets,dtype=np.int64).tobytes()).hexdigest()
        if digest!=saved['targets_sha256']:raise ValueError('CIFAR-10 training labels do not match the saved split')
        indices=saved['val_indices']
    else:
        indices=range(len(raw))
    image_size=config.get('image_size',32)
    operations=[]
    if image_size==224:
        operations.append(transforms.Resize((224,224),interpolation=transforms.InterpolationMode.BILINEAR,antialias=True))
        mean,std=(.485,.456,.406),(.229,.224,.225)
    else:
        mean,std=(.5,.5,.5),(.5,.5,.5)
    operations += [transforms.ToTensor(),transforms.Normalize(mean,std)]
    dataset=ImageSubset(raw,indices,transforms.Compose(operations))
    return DataLoader(dataset,batch_size=config['batch_size'],shuffle=False,num_workers=0,
                      pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(config['seed']+2))
