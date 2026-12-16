"""Online supervised adaptation with paired data order and head initialization."""
import argparse
import contextlib
import json
import math
import os
import sys
import time as timer
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

RUN = Path('/data_2/suxin/runs/lw5_ood_transfer_20261110')
REPO = RUN / 'cryo_random_repo'
ASSETS = RUN / 'assets/lw5_79543'
os.environ['DINOV3_CODE_ROOT'] = str(REPO)
sys.path.insert(0, str(REPO))
from dinov3.data.transforms import make_classification_eval_transform
from dinov3.eval.bio_classification.common import create_linear_input
from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone


class Frames(Dataset):
    def __init__(self, rows, augment, seed):
        self.rows = rows
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.transform = make_classification_eval_transform(resize_size=256, crop_size=224)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(row['crop_path']) as source:
            image = source.convert('RGB')
            if self.augment:
                rng = np.random.default_rng([self.seed, self.epoch, idx])
                if rng.random() < .5:
                    image = TF.hflip(image)
                if rng.random() < .5:
                    image = TF.vflip(image)
                image = image.rotate(int(rng.integers(4)) * 90)
            x = self.transform(image)
        return x, np.float32(row['time']), int(row['label'])


class TimeHead(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim + 1, 256), nn.GELU(),
                                 nn.Dropout(.1), nn.Linear(256, classes))

    def forward(self, features, time):
        return self.mlp(torch.cat((self.norm(features), time[:, None].to(features)), dim=1))


class QVLoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.in_features = dim = base.in_features
        self.out_features = base.out_features
        if base.out_features != 3 * dim:
            raise ValueError('Expected contiguous Q, K, V projections')
        self.down = nn.ModuleList(nn.Linear(dim, 16, bias=False) for _ in range(2))
        self.up = nn.ModuleList(nn.Linear(16, dim, bias=False) for _ in range(2))
        self.dropout = nn.Dropout(.05)
        for up in self.up:
            nn.init.zeros_(up.weight)

    def forward(self, inputs):
        q, k, v = self.base(inputs).chunk(3, dim=-1)
        x = self.dropout(inputs)
        return torch.cat((q + 2 * self.up[0](self.down[0](x)), k,
                          v + 2 * self.up[1](self.down[1](x))), dim=-1)


class Model(nn.Module):
    def __init__(self, mode, classes, seed):
        super().__init__()
        self.mode = mode
        self.encoder = load_dinov3_backbone(str(ASSETS / 'teacher_checkpoint.pth'),
                                            str(ASSETS / 'config.yaml'),
                                            device=torch.device('cpu'), freeze=mode != 'full')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = TimeHead(self.encoder.embed_dim * 2, classes)
        if mode == 'lora':
            for block in self.encoder.blocks:
                block.attn.qkv = QVLoRA(block.attn.qkv)

    def train(self, mode=True):
        super().train(mode)
        if self.mode == 'frozen':
            self.encoder.eval()
        return self

    def forward(self, image, time):
        with torch.no_grad() if self.mode == 'frozen' else contextlib.nullcontext():
            tokens = self.encoder.get_intermediate_layers(image, n=1, reshape=False,
                                                          return_class_token=True)
            features = create_linear_input(tokens, use_n_blocks=1, use_avgpool=True)
            features = nn.functional.normalize(features, dim=1)
        return self.head(features, time)


def metrics(truth, probability, classes):
    pred = probability.argmax(1)
    precision, recall, f1, count = precision_recall_fscore_support(
        truth, pred, labels=list(range(classes)), zero_division=0)
    return dict(macro_f1=float(f1[count > 0].mean()), precision=precision.tolist(),
                recall=recall.tolist(), class_f1=[float(v) if n else None for v, n in zip(f1, count)],
                count=count.tolist(), confusion=confusion_matrix(truth, pred, labels=list(range(classes))).tolist(),
                cross_entropy=float(-np.log(probability[np.arange(len(truth)), truth].clip(1e-20)).mean()))


@torch.inference_mode()
def evaluate(model, loader, classes):
    model.eval()
    labels, probabilities = [], []
    for image, time, label in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(image.cuda(non_blocking=True), time.cuda(non_blocking=True))
        labels.append(label.numpy())
        probabilities.append(output.float().softmax(1).cpu().numpy())
    truth, probability = np.concatenate(labels), np.concatenate(probabilities)
    return metrics(truth, probability, classes), truth, probability


def publish(path, result):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('mode', choices=['frozen', 'lora', 'full'])
    p.add_argument('seed', type=int)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--final', action='store_true')
    p.add_argument('--batch', type=int, default=32)
    a = p.parse_args()
    if 64 % a.batch:
        p.error('microbatch must divide the effective batch size of 64')
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    manifest = json.loads(a.manifest.read_text())
    classes = len(manifest['classes'])
    train = [r for r in manifest['rows'] if r['split'] == 'train' or
             (a.final and r['split'] == 'validation')]
    evaluation = [r for r in manifest['rows'] if r['split'] == ('test' if a.final else 'validation')]
    dataset = Frames(train, True, a.seed)
    generator = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(dataset, a.batch, shuffle=True, generator=generator,
                        pin_memory=True, num_workers=2)
    eval_loader = DataLoader(Frames(evaluation, False, a.seed), a.batch, pin_memory=True, num_workers=2)
    model = Model(a.mode, classes, a.seed).cuda()
    groups = []
    for prefix, lr in [('head.', 3e-4), ('encoder.', 1e-4 if a.mode == 'lora' else 3e-5)]:
        params = [(n, p) for n, p in model.named_parameters() if n.startswith(prefix) and p.requires_grad]
        for decay in (False, True):
            group = [p for n, p in params if (p.ndim > 1 and not n.endswith('bias')) == decay]
            if group:
                groups.append(dict(params=group, lr=lr, weight_decay=.05 if decay else 0.))
    optimizer = torch.optim.AdamW(groups, fused=True)
    accumulation = 64 // a.batch
    updates = math.ceil(len(loader) / accumulation) * a.epochs
    warmup = max(1, round(.05 * updates))
    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, updates - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    params = [p for p in model.parameters() if p.requires_grad]
    audit = {}
    for name, param in model.named_parameters():
        if name.startswith('head.') and param.ndim > 1 and 'head' not in audit:
            audit['head'] = (name, param, param.detach().clone())
        if name.startswith('encoder.') and param.ndim == 2:
            if (a.mode == 'lora' and '.up.' in name and 'adapter' not in audit):
                audit['adapter'] = (name, param, param.detach().clone())
            elif name.endswith(('blocks.0.attn.qkv.weight', 'blocks.0.attn.qkv.base.weight')):
                audit['backbone'] = (name, param, param.detach().clone())
    history, best_key, best_epoch = [], (-math.inf, -math.inf), 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        dataset.epoch = epoch
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device='cuda')
        samples, accumulated = 0, 0
        started = timer.monotonic()
        for i, (image, time, label) in enumerate(loader, 1):
            image, time, label = [x.cuda(non_blocking=True) for x in (image, time, label)]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(image, time), label, reduction='sum')
            loss.backward()
            accumulated += len(label)
            total_loss += loss.detach()
            samples += len(label)
            if i % accumulation == 0 or i == len(loader):
                for param in params:
                    if param.grad is not None:
                        param.grad.div_(accumulated)
                nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                if epoch == 1 and i == accumulation:
                    changes = {k: not torch.equal(p.detach(), before)
                               for k, (_, p, before) in audit.items()}
                    expected = dict(head=True, backbone=a.mode == 'full')
                    if a.mode == 'lora':
                        expected['adapter'] = True
                    publish(a.out / 'parameter_update.json', dict(changed=changes,
                            parameters={k: v[0] for k, v in audit.items()}))
                    if changes != expected:
                        raise RuntimeError(f'Unexpected parameter updates: {changes}, expected {expected}')
                    audit.clear()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
            if i == 1 or i % 100 == 0:
                print(f'epoch={epoch} batch={i}/{len(loader)} samples={samples} elapsed={timer.monotonic()-started:.1f}s',
                      flush=True)
        record = dict(epoch=epoch, train_ce=float(total_loss / samples), train_frames=samples)
        if not a.final:
            record.update(evaluate(model, eval_loader, classes)[0])
            key = (record['macro_f1'], -record['cross_entropy'])
            if key > best_key:
                best_key, best_epoch = key, epoch
        history.append(record)
        print(json.dumps(record), flush=True)
        publish(a.out / 'progress.json', dict(history=history, best_epoch=best_epoch))
        if not a.final and epoch - best_epoch >= 15:
            break
    result = dict(mode=a.mode, seed=a.seed, trainable=sum(p.numel() for p in params), history=history,
                  best_epoch=best_epoch, classes=manifest['classes'], checkpoint=str(ASSETS))
    if a.final:
        result['test'], truth, probability = evaluate(model, eval_loader, classes)
        np.savez_compressed(a.out / 'predictions.npz', truth=truth, probability=probability,
                            sample_id=[r['sample_id'] for r in evaluation])
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if n in trainable},
                   a.out / 'trainable.pth')
    publish(a.out / 'result.json', result)


if __name__ == '__main__':
    main()
