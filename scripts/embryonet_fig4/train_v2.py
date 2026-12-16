"""Paper-convention (v2) supervised adaptation for EmbryoNet Fig. 4f/g.

Changes from v1 (train.py): backbone input normalization is read from the checkpoint's
training config (crops.rgb_mean/std) instead of ImageNet defaults; the final fit follows
the development LR schedule (--schedule-epochs) and stops at the selected epoch; test
predictions are saved both single view and as the mean over the eight flip/rotation views
used by the released EmbryoNet classifier.
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time as timer
from pathlib import Path

import numpy as np
import yaml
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

HPLUS = Path('/home/suxin/usb_device/biodino_eval_weights/suxin_hplus4880_20261113')
BACKBONES = {
    'l_lw5_79543': (ASSETS / 'teacher_checkpoint.pth', ASSETS / 'config.yaml'),
    'hplus_hr_22447': (HPLUS / 'biodino_hplus_zxr_HR_E4880_21471_g384_512_ck22447.pth',
                       HPLUS / 'biodino_hplus_zxr_HR_E4880_21471_g384_512_ck22447.config.yaml'),
}
BACKBONE = 'l_lw5_79543'


def norm_for(name):
    crops = yaml.safe_load(BACKBONES[name][1].read_text())['crops']
    return dict(mean=tuple(crops['rgb_mean']), std=tuple(crops['rgb_std']))


NORM = norm_for(BACKBONE)


def eight_views(x):
    # Same order as the released EmbryoNet generateFlippedImages()/prepare_image():
    # identity, flip(0)=vertical, flip(1)=horizontal, flip(-1), rotate CW, rotate CCW,
    # flip(CCW, 1), rotate(flip(x, 1), CCW). Tensors are N,C,H,W.
    v, h = (-2,), (-1,)
    ccw = torch.rot90(x, 1, (-2, -1))
    return [x, x.flip(v), x.flip(h), x.flip((-2, -1)), torch.rot90(x, -1, (-2, -1)), ccw,
            ccw.flip(h), torch.rot90(x.flip(h), 1, (-2, -1))]


class Frames(Dataset):
    def __init__(self, rows, augment, seed, full256=False):
        self.rows = rows
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        if full256:  # whole 256 x 256 box crop, no center crop (16 x 16 patch tokens)
            from torchvision import transforms
            self.transform = transforms.Compose([transforms.ToTensor(),
                                                 transforms.Normalize(NORM['mean'], NORM['std'])])
        else:
            self.transform = make_classification_eval_transform(resize_size=256, crop_size=224,
                                                                mean=NORM['mean'], std=NORM['std'])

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


class TimeEmbedding(nn.Module):
    def __init__(self, dim, frequencies=8):
        super().__init__()
        self.register_buffer('freq', math.pi * 2.0 ** torch.arange(frequencies), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(2 * frequencies + 1, 128), nn.GELU(), nn.Linear(128, dim))

    def forward(self, t):
        t = t.float()[:, None]
        angles = t * self.freq
        return self.mlp(torch.cat((t, angles.sin(), angles.cos()), dim=1))


class TimeTokenHead(nn.Module):
    """Multi-layer patch tokens + CLS, time FiLM, attention (or mean) pooling."""
    @staticmethod
    def layers_for(depth):  # half, three quarters and last block (L: 11,17,23; H+: 15,23,31)
        return (depth // 2 - 1, 3 * depth // 4 - 1, depth - 1)

    def __init__(self, embed_dim, classes, depth, pool='attn', dim=384, queries=4, dropout=.1):
        super().__init__()
        self.pool = pool
        self.LAYERS = self.layers_for(depth)
        self.layer_norms = nn.ModuleList(nn.LayerNorm(embed_dim) for _ in self.LAYERS)
        self.proj = nn.Sequential(nn.Linear(embed_dim * len(self.LAYERS), dim), nn.LayerNorm(dim))
        self.cls_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, dim))
        self.time = TimeEmbedding(dim)
        self.film = nn.Linear(dim, 4 * dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        pooled = dim
        if pool == 'attn':
            self.queries = nn.Parameter(torch.randn(queries, dim) * .02)
            self.query_time = nn.Linear(dim, dim)
            self.attn = nn.MultiheadAttention(dim, 8, dropout=dropout, batch_first=True)
            pooled = queries * dim
        self.classifier = nn.Sequential(nn.LayerNorm(pooled + 2 * dim), nn.Linear(pooled + 2 * dim, 256),
                                        nn.GELU(), nn.Dropout(dropout), nn.Linear(256, classes))

    def forward(self, layers, time):
        patches = torch.cat([ln(p.float()) for ln, (p, _) in zip(self.layer_norms, layers)], dim=-1)
        tokens = self.proj(patches)
        cls = self.cls_proj(layers[-1][1].float())
        e = self.time(time)
        g_tok, b_tok, g_cls, b_cls = self.film(e).chunk(4, dim=-1)
        tokens = tokens * (1 + g_tok[:, None]) + b_tok[:, None]
        cls = cls * (1 + g_cls) + b_cls
        if self.pool == 'attn':
            q = (self.queries[None] + self.query_time(e)[:, None]).expand(len(tokens), -1, -1)
            pooled = self.attn(q, tokens, tokens, need_weights=False)[0].flatten(1)
        else:
            pooled = tokens.mean(1)
        return self.classifier(torch.cat((pooled, cls, e), dim=1))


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


# mode -> (backbone, pool, head lr, dropout, head weight decay)
TOKEN_MODES = {
    'frozen_attn': ('l_lw5_79543', 'attn', 3e-4, .1, .05),
    'frozen_meanfilm': ('l_lw5_79543', 'mean', 3e-4, .1, .05),
    'frozen_attn_reg': ('l_lw5_79543', 'attn', 1e-4, .3, .1),
    'hplus_frozen_attn': ('hplus_hr_22447', 'attn', 3e-4, .1, .05),
    'hplus_frozen_meanfilm': ('hplus_hr_22447', 'mean', 3e-4, .1, .05),
}


class Model(nn.Module):
    def __init__(self, mode, classes, seed):
        super().__init__()
        self.mode = mode
        backbone = TOKEN_MODES[mode][0] if mode in TOKEN_MODES else 'l_lw5_79543'
        ckpt, cfg = BACKBONES[backbone]
        self.encoder = load_dinov3_backbone(str(ckpt), str(cfg), device=torch.device('cpu'),
                                            freeze=mode != 'full')
        self.tokens = mode in TOKEN_MODES
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if self.tokens:
                _, pool, _, dropout, _ = TOKEN_MODES[mode]
                self.head = TimeTokenHead(self.encoder.embed_dim, classes, len(self.encoder.blocks),
                                          pool=pool, dropout=dropout)
            else:
                self.head = TimeHead(self.encoder.embed_dim * 2, classes)
        if mode == 'lora':
            for block in self.encoder.blocks:
                block.attn.qkv = QVLoRA(block.attn.qkv)

    def train(self, mode=True):
        super().train(mode)
        if self.mode.startswith('frozen') or self.mode in TOKEN_MODES:  # every frozen backbone stays in eval
            self.encoder.eval()
        return self

    def forward(self, image, time):
        if self.tokens:
            with torch.no_grad():
                layers = self.encoder.get_intermediate_layers(image, n=list(self.head.LAYERS),
                                                              reshape=False, return_class_token=True)
            return self.head(layers, time)
        with torch.no_grad() if self.mode.startswith('frozen') else contextlib.nullcontext():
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
def evaluate(model, loader, classes, tta=False):
    model.eval()
    labels, probabilities, averaged = [], [], []
    for image, time, label in loader:
        image, time = image.cuda(non_blocking=True), time.cuda(non_blocking=True)
        views = eight_views(image) if tta else [image]
        probs = []
        for view in views:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                probs.append(model(view, time).float().softmax(1))
        labels.append(label.numpy())
        probabilities.append(probs[0].cpu().numpy())
        averaged.append(torch.stack(probs).mean(0).cpu().numpy())
    truth, probability, tta_probability = map(np.concatenate, (labels, probabilities, averaged))
    return metrics(truth, probability, classes), truth, probability, tta_probability


def publish(path, result):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('mode', choices=['frozen', 'lora', 'full', *TOKEN_MODES])
    p.add_argument('seed', type=int)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--final', action='store_true')
    p.add_argument('--selection', type=Path, default=None,
                   help='validation result.json; final fit runs ahead, saves each epoch and is '
                        'evaluated at that file\'s best_epoch once it exists (identical to '
                        'stopping there because the schedule length is fixed by --schedule-epochs)')
    p.add_argument('--schedule-epochs', type=int, default=None,
                   help='length of the cosine schedule; defaults to --epochs')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--train-fraction', type=float, default=None,
                   help='label-budget run: train on this fraction of training EMBRYOS (stratified), '
                        'select the epoch on the internal validation split, then test that epoch')
    p.add_argument('--subset-seed', type=int, default=0)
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
    subset = None
    if a.train_fraction is not None:
        if a.final:
            p.error('--train-fraction runs select on validation and test that epoch; do not pass --final')
        embryos = {}
        for r in train:
            key = (r['group'], r['embryo'])
            e = embryos.setdefault(key, dict(treatment='Normal' if '/Normal/' in '/' + r['position'] + '/'
                                             else 'Nodal', dies=False, frames=0))
            e['dies'] |= r['label_name'] == 'BOOM'
            e['frames'] += 1
        strata = {}
        for key, e in sorted(embryos.items()):
            strata.setdefault((e['treatment'], e['dies']), []).append(key)
        rng = np.random.default_rng(a.subset_seed)
        chosen = set()
        for stratum, keys in sorted(strata.items()):
            n = max(1, round(a.train_fraction * len(keys)))
            chosen |= {keys[i] for i in rng.choice(len(keys), min(n, len(keys)), replace=False)}
        train = [r for r in train if (r['group'], r['embryo']) in chosen]
        test_rows = [r for r in manifest['rows'] if r['split'] == 'test']
        subset = dict(fraction=a.train_fraction, subset_seed=a.subset_seed, embryos=len(chosen),
                      of_embryos=len(embryos), frames=len(train),
                      strata={f'{k[0]}_{"dies" if k[1] else "survives"}': len(v) for k, v in strata.items()},
                      chosen=sorted('#'.join(k) for k in chosen))
        a.out.mkdir(parents=True, exist_ok=True)
        publish(a.out / 'subset.json', subset)
        print('label budget', {k: v for k, v in subset.items() if k != 'chosen'}, flush=True)
    full256 = a.mode in TOKEN_MODES
    global NORM
    NORM = norm_for(TOKEN_MODES[a.mode][0] if full256 else BACKBONE)
    dataset = Frames(train, True, a.seed, full256)
    generator = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(dataset, a.batch, shuffle=True, generator=generator,
                        pin_memory=True, num_workers=2)
    eval_loader = DataLoader(Frames(evaluation, False, a.seed, full256), a.batch, pin_memory=True, num_workers=2)
    model = Model(a.mode, classes, a.seed).cuda()
    groups = []
    head_lr, head_wd = (TOKEN_MODES[a.mode][2], TOKEN_MODES[a.mode][4]) if full256 else (3e-4, .05)
    for prefix, lr, wd in [('head.', head_lr, head_wd), ('encoder.', 1e-4 if a.mode == 'lora' else 3e-5, .05)]:
        params = [(n, p) for n, p in model.named_parameters() if n.startswith(prefix) and p.requires_grad]
        for decay in (False, True):
            group = [p for n, p in params if (p.ndim > 1 and not n.endswith('bias')) == decay]
            if group:
                groups.append(dict(params=group, lr=lr, weight_decay=wd if decay else 0.))
    optimizer = torch.optim.AdamW(groups, fused=True)
    accumulation = 64 // a.batch
    updates = math.ceil(len(loader) / accumulation) * (a.schedule_epochs or a.epochs)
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
    def selected_epoch():
        try:
            return int(json.loads(a.selection.read_text())['best_epoch'])
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            return None
    for epoch in range(1, a.epochs + 1):
        if a.final and a.selection and (target := selected_epoch()) is not None and epoch > target:
            break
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
                if subset is not None:
                    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                               a.out / 'best_epoch.pth')
        history.append(record)
        print(json.dumps(record), flush=True)
        publish(a.out / 'progress.json', dict(history=history, best_epoch=best_epoch))
        if not a.final and epoch - best_epoch >= a.patience:
            break
        if a.final and a.selection:
            torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                       a.out / f'epoch_{epoch:03d}.pth')
            if (target := selected_epoch()) is not None and epoch >= target:
                break
    if a.final and a.selection:
        while (target := selected_epoch()) is None:
            timer.sleep(60)
        state = torch.load(a.out / f'epoch_{target:03d}.pth', map_location='cpu')
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or set(state) != {n for n, p in model.named_parameters() if p.requires_grad}:
            raise RuntimeError('Saved epoch state does not match the trainable parameters')
        history, best_epoch = history[:target], target
        print('evaluating selected epoch', target, 'of', len(history), flush=True)
    result = dict(mode=a.mode, seed=a.seed, trainable=sum(p.numel() for p in params), history=history,
                  best_epoch=best_epoch, classes=manifest['classes'],
                  checkpoint=str(BACKBONES[TOKEN_MODES[a.mode][0]][0] if full256 else ASSETS),
                  head_config=TOKEN_MODES.get(a.mode), patience=a.patience,
                  normalization=NORM, schedule_epochs=a.schedule_epochs or a.epochs,
                  input='256x256 full box' if full256 else 'resize 256, center crop 224')
    if subset is not None:
        state = torch.load(a.out / 'best_epoch.pth', map_location='cpu')
        _, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f'unexpected keys {unexpected[:3]}')
        eval_loader = DataLoader(Frames(test_rows, False, a.seed, full256), a.batch, pin_memory=True, num_workers=2)
        evaluation = test_rows
        result['label_budget'] = {k: v for k, v in subset.items() if k != 'chosen'}
    if a.final or subset is not None:
        result['test'], truth, probability, tta = evaluate(model, eval_loader, classes, tta=True)
        result['test_8view'] = metrics(truth, tta, classes)
        np.savez_compressed(a.out / 'predictions.npz', truth=truth, probability=probability, tta=tta,
                            sample_id=[r['sample_id'] for r in evaluation])
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if n in trainable},
                   a.out / 'trainable.pth')
        for path in a.out.glob('epoch_*.pth'):
            path.unlink()
    publish(a.out / 'result.json', result)


if __name__ == '__main__':
    main()
