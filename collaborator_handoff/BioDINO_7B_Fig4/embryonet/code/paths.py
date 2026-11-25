"""Host paths for the EmbryoNet Fig. 4 handoff (the only thing that differs from our runs).

Every path is read from an environment variable. Each script also accepts the matching
command-line flag (``--data-root DIR`` etc.); ``apply_cli()`` moves those flags into the
environment *before* the script's own argparse runs, so the original command-line interface
of every script is unchanged.

    flag                env var                  meaning
    --data-root         EMBRYONET_DATA_ROOT      dir with the KonDATA BagIt TARs (32/33/34/35)
    --archive-manifest  EMBRYONET_ARCHIVE_MANIFEST  KonDATA package list (doi/title/bytes/md5);
                                                 default: <data-root>/medaka_only_manifest.json,
                                                 else ../data/medaka_only_manifest.json (shipped)
    --crops             EMBRYONET_CROPS          output dir of the 256x256 crop PNGs
    --work              EMBRYONET_WORK           work dir (= our campaign/v2_paper): manifests,
                                                 results/<species>/<mode>/...
    --dinov3-repo       DINOV3_REPO              dinov3 repo root providing
                                                 dinov3.eval.bio_segmentation.model_utils
    --backbone-ckpt     BIODINO7B_CKPT           collaborator 7B checkpoint (file or DCP dir)
    --backbone-config   BIODINO7B_CONFIG         training config YAML of that checkpoint

Optional, only to rerun our own backbones: L_LW5_CKPT / L_LW5_CONFIG, HPLUS_CKPT / HPLUS_CONFIG.

Our values (suxin): data-root /home/suxin/usb_device/biodino_fig4_datasets/EmbryoNet,
crops /data_2/suxin/runs/embryonet_fig4_crops, work
/home/suxin/usb_device/biodino_fig4_datasets/campaign/v2_paper, dinov3-repo
/data_2/suxin/runs/lw5_ood_transfer_20261110/cryo_random_repo.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHIPPED_DATA = HERE.parent / 'data'
SHIPPED_REFERENCE = HERE.parent / 'reference'

FLAGS = {
    '--data-root': 'EMBRYONET_DATA_ROOT',
    '--archive-manifest': 'EMBRYONET_ARCHIVE_MANIFEST',
    '--crops': 'EMBRYONET_CROPS',
    '--work': 'EMBRYONET_WORK',
    '--dinov3-repo': 'DINOV3_REPO',
    '--backbone-ckpt': 'BIODINO7B_CKPT',
    '--backbone-config': 'BIODINO7B_CONFIG',
}


def apply_cli(argv=None):
    """Move ``--flag value`` / ``--flag=value`` path flags from argv into os.environ."""
    argv = sys.argv if argv is None else argv
    out, i = [argv[0]], 1
    while i < len(argv):
        arg = argv[i]
        key = arg.split('=', 1)[0]
        if key in FLAGS:
            if '=' in arg:
                value = arg.split('=', 1)[1]
                i += 1
            else:
                if i + 1 >= len(argv):
                    raise SystemExit(f'{key} needs a value')
                value = argv[i + 1]
                i += 2
            os.environ[FLAGS[key]] = str(Path(value).expanduser().resolve())
            continue
        out.append(arg)
        i += 1
    argv[:] = out


def _require(var):
    value = os.environ.get(var)
    if not value:
        flag = next(k for k, v in FLAGS.items() if v == var)
        raise SystemExit(f'Set {var} (or pass {flag})')
    return Path(value)


def data_root():
    return _require('EMBRYONET_DATA_ROOT')


def archive_manifest():
    if os.environ.get('EMBRYONET_ARCHIVE_MANIFEST'):
        return Path(os.environ['EMBRYONET_ARCHIVE_MANIFEST'])
    local = data_root() / 'medaka_only_manifest.json'
    return local if local.is_file() else SHIPPED_DATA / 'medaka_only_manifest.json'


def crops():
    return _require('EMBRYONET_CROPS')


def work():
    return _require('EMBRYONET_WORK')


def dinov3_repo():
    value = os.environ.get('DINOV3_REPO')
    return Path(value) if value else None


def backbone_paths(name):
    """(checkpoint, config) for a backbone key; resolved lazily so unused keys need no files."""
    env = {'biodino7b': ('BIODINO7B_CKPT', 'BIODINO7B_CONFIG'),
           'l_lw5_79543': ('L_LW5_CKPT', 'L_LW5_CONFIG'),
           'hplus_hr_22447': ('HPLUS_CKPT', 'HPLUS_CONFIG')}[name]
    missing = [v for v in env if not os.environ.get(v)]
    if missing:
        raise SystemExit(f'Backbone {name!r} needs {" and ".join(missing)}')
    return Path(os.environ[env[0]]), Path(os.environ[env[1]])
