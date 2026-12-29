import argparse
import os
import random
import time
from collections.abc import Mapping
from pathlib import Path


DATASETS = {
    "UVT2000": "/path/to/datasets/UVT2000",
    "UAV2400_Test": "/path/to/datasets/UAV2400/test",
    "UVT20K_Test": "/path/to/datasets/UVT20K/Test",
    "Un-VT5000": "/path/to/datasets/Un-VT5000",
    "Un-VT1000": "/path/to/datasets/Un-VT1000",
    "Un-VT821": "/path/to/datasets/Un-VT821",
    "VT5000": "/path/to/datasets/VT5000/Test",
    "VT1000": "/path/to/datasets/VT1000",
    "VT821": "/path/to/datasets/VT821",
}
IMAGE_SUFFIXES = {".jpg", ".png"}


def parse_args():
    parser = argparse.ArgumentParser(description="Produce RGB-T SOD prediction maps.")
    parser.add_argument("--gpu", type=str, default="0", help="single GPU id")
    parser.add_argument("--seed", type=int, default=42, help="reproducibility seed")
    parser.add_argument("--testsize", type=int, default=384, help="network input size")
    parser.add_argument("--repo_dir", "--repo-dir", dest="repo_dir", type=str, default="/path/to/dinov3", help="local DINOv3 repo dir")
    parser.add_argument("--dino_ckpt", "--dino-ckpt", dest="dino_ckpt", type=str, default="/path/to/pretrained/dinov3_vitb16_pretrain.pth", help="DINOv3 ViT-B/16 checkpoint")
    parser.add_argument("--pool_m", type=int, default=64, help="prototype retrieval thermal pool size")
    parser.add_argument("--topk_fuse", type=int, default=8, help="top-k thermal tokens per RGB token in fusion")
    parser.add_argument("--fuse_heads", type=int, default=8, help="attention heads for prototype retrieval fusion")
    parser.add_argument("--proj_dim", type=int, default=256, help="shared projection dimension for fg/bg retrieval")
    parser.add_argument("--m_fg", type=int, default=32, help="foreground thermal candidates per retrieval layer")
    parser.add_argument("--m_bg", type=int, default=32, help="background thermal candidates per retrieval layer")
    parser.add_argument("--per-level-prior", dest="per_level_prior", action="store_true", help="use each level RGB feature for prototype prior")
    parser.add_argument("--dpt-resscale", "--dpt_resscale", dest="dpt_resscale", action="store_true", help="enable DPT RCU learnable residual scaling")
    parser.add_argument("--g-contrast-only", "--g_contrast_only", dest="g_contrast_only", action="store_true", help="gate g on thermal retrieval contrast only (drop RGB feature input)")
    parser.add_argument("--adapter-all", "--adapter_all", dest="adapter_all", action="store_true", help="inject adapters into all backbone blocks")
    parser.add_argument("--backbone-eval", "--backbone_eval", dest="backbone_eval", action="store_true", help="keep frozen DINOv3 backbones in eval mode")
    parser.add_argument("--decoder", type=str, default="segdino", choices=["segdino", "dpt"], help="decoder head")
    parser.add_argument("--dpt-channels", "--dpt_channels", dest="dpt_channels", type=int, default=128, help="DPT decoder feature channels")
    parser.add_argument("--dpt-norm", "--dpt_norm", dest="dpt_norm", action="store_true", help="use GroupNorm in DPT residual units")
    parser.add_argument("--dpt-depthwise", "--dpt_depthwise", dest="dpt_depthwise", action="store_true", help="use depthwise separable DPT residual convs")
    parser.add_argument("--deep-sup", "--deep_sup", dest="deep_sup", action="store_true", help="enable DPT side-output modules")
    parser.add_argument("--ablate-fusion", action="store_true", help="RGB-only inference: disable thermal injection via set_ablate")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./weights/ATR_DINOv3_B.pth",
        help="trained model checkpoint",
    )
    parser.add_argument(
        "--save-root",
        type=str,
        default="./predictions/",
        help="directory used to save saliency maps",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS.keys()),
        choices=list(DATASETS.keys()),
        help="datasets to run",
    )
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_checkpoint(model, checkpoint_path):
    import torch

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, Mapping):
        state_dict = checkpoint.get(
            "state_dict", checkpoint.get("model_state_dict", checkpoint.get("model", checkpoint))
        )
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"Unsupported checkpoint payload: {type(state_dict).__name__}")
    state_dict = {
        key[len("module.") :] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict, strict=True)


def index_files_by_stem(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    indexed = {}
    for file_path in root.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_SUFFIXES:
            if file_path.stem in indexed:
                raise RuntimeError(f"Duplicate sample stem in {root}: {file_path.stem}")
            indexed[file_path.stem] = file_path
    return indexed


def validate_dataset_triplets(image_root, gt_root, depth_root):
    indexed = {
        "RGB": index_files_by_stem(image_root),
        "GT": index_files_by_stem(gt_root),
        "T": index_files_by_stem(depth_root),
    }
    stems = set(indexed["RGB"])
    if not stems:
        raise RuntimeError(f"No RGB test samples found in {image_root}")
    errors = []
    for modality in ("GT", "T"):
        missing = sorted(stems - set(indexed[modality]))
        extra = sorted(set(indexed[modality]) - stems)
        if missing or extra:
            errors.append(
                f"{modality}: missing={missing[:5]} ({len(missing)} total), "
                f"extra={extra[:5]} ({len(extra)} total)"
            )
    if errors:
        raise RuntimeError("Dataset modalities are not paired by stem: " + "; ".join(errors))
    return len(stems)


def dataset_roots(dataset_name):
    root = Path(DATASETS[dataset_name])
    return root / "RGB", root / "GT", root / "T"


def main():
    args = parse_args()
    if args.testsize <= 0 or args.testsize % 16 != 0:
        raise ValueError("--testsize must be a positive multiple of patch size 16.")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_seed(args.seed)

    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F

    from Code.lib.model_dino_base_ProtoRetr import ATR
    from Code.utils.data import test_dataset

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = ATR(
        dino_repo_dir=args.repo_dir,
        dino_checkpoint=args.dino_ckpt,
        pool_m=args.pool_m,
        topk_fuse=args.topk_fuse,
        fuse_heads=args.fuse_heads,
        proj_dim=args.proj_dim,
        m_fg=args.m_fg,
        m_bg=args.m_bg,
        per_level_prior=args.per_level_prior,
        adapter_all=args.adapter_all,
        backbone_eval=args.backbone_eval,
        decoder=args.decoder,
        dpt_channels=args.dpt_channels,
        dpt_norm=args.dpt_norm,
        dpt_depthwise=args.dpt_depthwise,
        deep_sup=args.deep_sup,
        dpt_resscale=args.dpt_resscale,
        g_contrast_only=args.g_contrast_only,
    ).to(device)
    load_checkpoint(model, args.checkpoint)
    if args.ablate_fusion:
        model.set_ablate(True)
    model.eval()

    save_root = Path(args.save_root)
    print(f"Checkpoint: {args.checkpoint}")
    print(
        f"Fusion: PrototypeRetrieval(pool_m={args.pool_m}, "
        f"topk={args.topk_fuse}, heads={args.fuse_heads})"
    )
    print(f"GPU: {args.gpu} | device: {device} | seed: {args.seed}")
    print(f"Save root: {save_root.resolve()}")

    with torch.no_grad():
        for dataset_name in args.datasets:
            image_root, gt_root, depth_root = dataset_roots(dataset_name)
            sample_count = validate_dataset_triplets(image_root, gt_root, depth_root)
            save_path = save_root / dataset_name
            save_path.mkdir(parents=True, exist_ok=True)

            loader = test_dataset(
                str(image_root) + "/",
                str(gt_root) + "/",
                str(depth_root) + "/",
                args.testsize,
            )
            if loader.size != sample_count:
                raise RuntimeError(
                    f"Loader size mismatch for {dataset_name}: "
                    f"paired={sample_count}, loader={loader.size}"
                )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start_time = time.time()

            for idx in range(loader.size):
                image, gt, depth, name, _ = loader.load_data()
                gt = np.asarray(gt, np.float32)
                image = image.to(device, non_blocking=True)
                depth = depth.to(device, non_blocking=True)

                pred, _ = model(image, depth)
                pred = F.interpolate(pred, size=gt.shape, mode="bilinear", align_corners=False)
                pred = pred.sigmoid().detach().cpu().numpy().squeeze()
                pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

                out_file = save_path / name
                written = cv2.imwrite(str(out_file), np.round(pred * 255).astype(np.uint8))
                if not written:
                    raise OSError(f"Failed to write prediction map: {out_file}")
                if idx % 100 == 0 or idx + 1 == loader.size:
                    print(f"[{dataset_name}] {idx + 1:5d}/{loader.size:5d} -> {out_file}")

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.time() - start_time
            print(
                f"[{dataset_name}] Done. End-to-end FPS "
                f"(load+H2D+forward+postprocess+write): "
                f"{loader.size / elapsed:.3f}, time: {elapsed:.2f}s"
            )


if __name__ == "__main__":
    main()
