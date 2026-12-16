#!/usr/bin/env python3
"""Predeclared partial supervised fine tuning for QPI CCy.

The published QPI test split stays fixed. Ten percent of its training portion
is used only for epoch selection, never for the final test fit. This is an
adaptation experiment and must be reported separately from frozen transfer.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


ROOT = Path('/home/suxin/usb_device/fig4_ood_20261113')
QPI = ROOT / 'MorphoGenie/QPI/ProcessedDatasets'
OUT = ROOT / 'eval/qpi_fig4_20261116/sft_ccy'
REPO = Path('/data_2/suxin/runs/lw5_ood_transfer_20261110/cryo_random_repo')
ASSETS = Path('/data_2/suxin/runs/lw5_ood_transfer_20261110/assets/lw5_79543')
os.environ['DINOV3_CODE_ROOT'] = str(REPO)
sys.path.insert(0, str(REPO))
from dinov3.data.transforms import make_classification_eval_transform
from dinov3.eval.bio_classification.common import create_linear_input
from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone


class Cells(Dataset):
    def __init__(self, paths, labels, indices, transform):
        self.paths, self.labels, self.indices, self.transform = paths, labels, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = self.indices[j]
        with Image.open(QPI / self.paths[i]) as image:
            return self.transform(image.convert('RGB')), int(self.labels[i])


class Classifier(nn.Module):
    def __init__(self, backbone, n_classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim * 2, n_classes)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        tokens = self.backbone.get_intermediate_layers(x, n=1,
                       reshape=False, return_class_token=True)
        feature = create_linear_input(tokens, use_n_blocks=1, use_avgpool=True)
        return self.head(nn.functional.normalize(feature, dim=1))


@torch.no_grad()
def evaluate(model, loader, device, n_classes):
    model.eval()
    ys, predictions = [], []
    for image, y in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(image.to(device, non_blocking=True))
        ys.extend(y.numpy().tolist())
        predictions.extend(logits.argmax(1).cpu().numpy().tolist())
    labels = list(range(n_classes))
    return dict(macro_f1=float(f1_score(ys, predictions, labels=labels, average='macro', zero_division=0)),
                accuracy=float(accuracy_score(ys, predictions)),
                recall=recall_score(ys, predictions, labels=labels, average=None, zero_division=0).tolist(),
                truth=ys, prediction=predictions)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    np.random.seed(17)
    random.seed(17)
    torch.set_num_threads(2)
    device = 'cuda:0'
    with np.load(ROOT / 'eval/qpi_fig4_20261116/features/BioPanorama_to_CCy.npz') as z:
        paths = z['paths'].astype(str)
        raw_labels = z['labels'].astype(str)
    class_names = sorted(set(raw_labels))
    labels = np.array([class_names.index(y) for y in raw_labels], dtype=np.int64)
    all_idx = np.arange(len(paths))
    outer_train, outer_test = train_test_split(all_idx, test_size=0.3, random_state=1)
    fit_idx, val_idx = train_test_split(outer_train, test_size=0.1, random_state=17,
                                       stratify=labels[outer_train])
    transform = make_classification_eval_transform(resize_size=256, crop_size=224)
    def loader(indices, shuffle):
        return DataLoader(Cells(paths, labels, np.asarray(indices), transform),
                          batch_size=24, shuffle=shuffle, num_workers=2,
                          pin_memory=True, persistent_workers=True)
    fit_loader, val_loader, test_loader = loader(fit_idx, True), loader(val_idx, False), loader(outer_test, False)
    backbone = load_dinov3_backbone(str(ASSETS / 'teacher_checkpoint.pth'),
                                    str(ASSETS / 'config.yaml'), device=torch.device(device), freeze=True)
    for param in backbone.parameters():
        param.requires_grad_(False)
    for block in backbone.blocks[-4:]:
        for param in block.parameters():
            param.requires_grad_(True)
    for name in ('norm', 'cls_norm', 'patch_norm'):
        module = getattr(backbone, name, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad_(True)
    model = Classifier(backbone, len(class_names)).to(device)
    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{'params': backbone_params, 'lr': 1e-5},
                                   {'params': model.head.parameters(), 'lr': 1e-3}], weight_decay=0.05)
    setup = dict(task='CCy', method='last four blocks plus final norm and supervised linear head',
                 checkpoint='BioPanorama lw5 step79543', outer_split='70/30 seed1 (released code)',
                 inner_validation='10% of outer train, stratified seed17',
                 epochs=12, batch_size=24, lr_backbone=1e-5, lr_head=1e-3,
                 optimizer='AdamW weight_decay=0.05', epoch_selection='validation macro-F1',
                 classes=class_names, train_count=len(fit_idx), validation_count=len(val_idx),
                 test_count=len(outer_test), predeclared_before_test=True)
    (OUT / 'protocol.json').write_text(json.dumps(setup, indent=2) + '\n')
    best_val = -1.0
    best_epoch = None
    history = []
    start = time.time()
    for epoch in range(1, 13):
        model.train()
        total_loss = 0.0
        for images, y in fit_loader:
            images = images.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
        val = evaluate(model, val_loader, device, len(class_names))
        row = dict(epoch=epoch, train_loss=total_loss/len(fit_idx),
                   val_macro_f1=val['macro_f1'], val_accuracy=val['accuracy'], elapsed=time.time()-start)
        history.append(row)
        (OUT / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(json.dumps(row), flush=True)
        if val['macro_f1'] > best_val:
            best_val = val['macro_f1']
            best_epoch = epoch
            state = {k: v.detach().cpu() for k,v in model.state_dict().items()
                     if k.startswith('head.') or any(k.startswith(f'backbone.blocks.{i}.')
                     for i in range(len(backbone.blocks)-4, len(backbone.blocks))) or
                     k.startswith('backbone.norm.') or k.startswith('backbone.cls_norm.') or
                     k.startswith('backbone.patch_norm.')}
            torch.save(state, OUT / 'best_adaptation_state.pth')
    best_state = torch.load(OUT / 'best_adaptation_state.pth', map_location=device, weights_only=True)
    model.load_state_dict(best_state, strict=False)
    test = evaluate(model, test_loader, device, len(class_names))
    result = dict(best_epoch=best_epoch, best_validation_macro_f1=best_val,
                  test_macro_f1=test['macro_f1'], test_accuracy=test['accuracy'],
                  test_recall=dict(zip(class_names, test['recall'])),
                  test_truth=test['truth'], test_prediction=test['prediction'],
                  protocol=setup)
    (OUT / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print('FINAL', json.dumps({k:v for k,v in result.items() if k not in ('test_truth','test_prediction','protocol')}), flush=True)


if __name__ == '__main__':
    main()
