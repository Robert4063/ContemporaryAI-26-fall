"""Recompute validation/test accuracy and loss from six frozen model checkpoints."""
import argparse,hashlib,json,os,random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dataset import evaluation_loader
from models import build_model

ROOT=Path(__file__).resolve().parent
def read_json(path):return json.loads(path.read_text(encoding='utf-8'))
def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()
def set_seed(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)

def evaluate(model,loader,device):
    loss_sum=0.0;samples=correct=0
    model.eval()
    with torch.inference_mode():
        for images,labels in loader:
            images=images.to(device,non_blocking=True)
            labels=labels.to(device,non_blocking=True)
            logits=model(images)
            loss_sum+=F.cross_entropy(logits,labels,reduction='sum').item()
            correct+=(logits.argmax(1)==labels).sum().item()
            samples+=labels.numel()
    if not samples:raise ValueError('Empty evaluation set')
    return {'samples':samples,'accuracy':correct/samples,'loss':loss_sum/samples}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiments',nargs='+',choices=list('ABCDEF'),default=list('ABCDEF'))
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    p.add_argument('--split',choices=['both','val','test'],default='both')
    args=p.parse_args(argv)
    name=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if name=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA is unavailable; use --device cpu')
    device=torch.device(name)
    manifests=read_json(ROOT/'results/checkpoints.json')['runs']
    references=read_json(ROOT/'results/expected_metrics.json')['models']
    splits=['val','test'] if args.split=='both' else [args.split]
    print(f'Device: {device}; evaluation: FP32',flush=True)
    print('Group  Split   Samples  Accuracy       Loss  Match',flush=True)
    differences=[]
    for letter in args.experiments:
        path=ROOT/f'checkpoints/{letter}.pt'
        if not path.exists() or path.stat().st_size<1024:
            raise SystemExit(f'{letter}: missing LFS weights. Run git lfs pull.')
        if sha256(path)!=manifests[letter]['sha256']:raise SystemExit(f'{letter}: checkpoint checksum mismatch')
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        config=checkpoint['config'];set_seed(config['seed'])
        if config['model']!=references[letter]['model']:raise ValueError('Unexpected model architecture')
        model=build_model(config['model']).to(device).eval()
        model.load_state_dict(checkpoint['model'])
        for split in splits:
            loader=evaluation_loader(config,split,args.data_dir.resolve())
            actual=evaluate(model,loader,device);expected=references[letter][split]
            matches=(actual['samples']==expected['samples'] and actual['accuracy']==expected['accuracy']
                     and abs(actual['loss']-expected['loss'])<=1e-5)
            print(f"{letter:5}  {split:5}  {actual['samples']:7d}  {actual['accuracy']:8.2%}  {actual['loss']:9.6f}  {'PASS' if matches else 'DIFF'}",flush=True)
            if not matches:differences.append(letter+'/'+split)
        del loader,model,checkpoint
        if device.type=='cuda':torch.cuda.empty_cache()
    if differences:raise SystemExit('Result differences: '+', '.join(differences))
    print('PASS: recomputed results match the frozen experiment.',flush=True)
    return 0
if __name__=='__main__':main()
