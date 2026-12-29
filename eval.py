import argparse
import multiprocessing as mp
import os
import random
import time
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import convolve
from scipy.ndimage import distance_transform_edt as bwdist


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

EPS = np.spacing(1)
TYPE = np.float64


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RGB-T SOD maps and model efficiency.")
    parser.add_argument("--gpu", type=str, default="0", help="single GPU id for efficiency FPS")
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
    parser.add_argument("--adapter-all", "--adapter_all", dest="adapter_all", action="store_true")
    parser.add_argument("--backbone-eval", "--backbone_eval", dest="backbone_eval", action="store_true")
    parser.add_argument("--decoder", choices=["segdino", "dpt"], default="segdino")
    parser.add_argument("--dpt-channels", "--dpt_channels", dest="dpt_channels", type=int, default=128)
    parser.add_argument("--dpt-norm", "--dpt_norm", dest="dpt_norm", action="store_true")
    parser.add_argument("--dpt-depthwise", "--dpt_depthwise", dest="dpt_depthwise", action="store_true")
    parser.add_argument("--deep-sup", "--deep_sup", dest="deep_sup", action="store_true")
    parser.add_argument("--ablate-fusion", action="store_true", help="RGB-only efficiency model: disable thermal injection via set_ablate")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./weights/ATR_DINOv3_B.pth",
        help="trained model checkpoint used for efficiency measurement",
    )
    parser.add_argument(
        "--pred-root",
        type=str,
        default="./predictions/",
        help="root directory containing dataset prediction folders",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/evaluation.txt",
        help="txt file used to save printed results",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS.keys()),
        choices=list(DATASETS.keys()),
        help="datasets to evaluate",
    )
    parser.add_argument("--fps-warmup", type=int, default=20, help="warmup forward passes")
    parser.add_argument("--fps-iters", type=int, default=100, help="timed forward passes")
    parser.add_argument(
        "--fps-repeats",
        type=int,
        default=5,
        help="independent timed runs used for median/variation reporting",
    )
    parser.add_argument(
        "--metric-workers",
        type=int,
        default=min(8, max(1, (os.cpu_count() or 2) // 2)),
        help="CPU workers for PySODMetrics-compatible metric computation",
    )
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def list_files(root):
    root = Path(root)
    files = []
    for suffix in ("*.jpg", "*.png", "*.jpeg", "*.bmp"):
        files.extend(root.glob(suffix))
    return sorted(files)


def pred_name_from_image(image_path):
    return image_path.with_suffix(".png").name


def files_by_stem(root):
    indexed = {}
    for file_path in list_files(root):
        if file_path.stem in indexed:
            raise RuntimeError(f"Duplicate sample stem in {root}: {file_path.stem}")
        indexed[file_path.stem] = file_path
    return indexed


def read_uint8_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8).copy()


def resize_like(pred, gt):
    if pred.shape == gt.shape:
        return pred
    return cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)


def prepare_data(pred, gt):
    gt = gt > 128
    pred = pred.astype(TYPE) / 255
    if pred.max() != pred.min():
        pred = (pred - pred.min()) / (pred.max() - pred.min())
    return pred, gt


def adaptive_threshold(pred):
    return min(2 * pred.mean(), 1)


def safe_divide(numerator, denominator):
    denominator = np.array(denominator, dtype=TYPE)
    np.divide(numerator, denominator, out=denominator, where=denominator != 0)
    return denominator


def confusion_from_binary(binary, gt):
    fg = np.count_nonzero(gt)
    bg = gt.size - fg
    tp = np.count_nonzero(binary[gt])
    fp = np.count_nonzero(binary[~gt])
    fn = fg - tp
    tn = bg - fp
    return tp, fp, tn, fn


def dynamic_confusion(pred, gt):
    pred_uint8 = (pred * 255).astype(np.uint8)
    bins = np.linspace(0, 256, 257)
    tp_hist, _ = np.histogram(pred_uint8[gt], bins=bins)
    fp_hist, _ = np.histogram(pred_uint8[~gt], bins=bins)
    tp = np.cumsum(np.flip(tp_hist))
    fp = np.cumsum(np.flip(fp_hist))
    fg = np.count_nonzero(gt)
    bg = gt.size - fg
    fn = fg - tp
    tn = bg - fp
    return tp, fp, tn, fn


def precision(tp, fp, tn, fn):
    return safe_divide(tp, tp + fp)


def recall(tp, fp, tn, fn):
    return safe_divide(tp, tp + fn)


def fmeasure(tp, fp, tn, fn, beta=0.3):
    p = precision(tp, fp, tn, fn)
    r = recall(tp, fp, tn, fn)
    return safe_divide((beta + 1) * p * r, beta * p + r)


def iou(tp, fp, tn, fn):
    return safe_divide(tp, tp + fp + fn)


def dice(tp, fp, tn, fn):
    return safe_divide(2 * tp, tp + fn + tp + fp)


def specificity(tp, fp, tn, fn):
    return safe_divide(tn, tn + fp)


def e_measure_with_confusion(tp, fp, tn, fn, gt_size):
    gt_fg = tp + fn
    pred_fg = tp + fp
    pred_bg = gt_size - pred_fg

    if np.asarray(gt_fg).size == 1 and gt_fg == 0:
        enhanced_sum = pred_bg
    elif np.asarray(gt_fg).size == 1 and gt_fg == gt_size:
        enhanced_sum = pred_fg
    else:
        bg_fg = gt_fg - tp
        bg_bg = pred_bg - bg_fg
        parts = (tp, fp, bg_fg, bg_bg)
        mean_pred = pred_fg / gt_size
        mean_gt = gt_fg / gt_size
        combos = (
            (1 - mean_pred, 1 - mean_gt),
            (1 - mean_pred, 0 - mean_gt),
            (0 - mean_pred, 1 - mean_gt),
            (0 - mean_pred, 0 - mean_gt),
        )
        enhanced_sum = 0
        for part, combo in zip(parts, combos):
            align = 2 * (combo[0] * combo[1]) / (combo[0] ** 2 + combo[1] ** 2 + EPS)
            enhanced_sum = enhanced_sum + ((align + 1) ** 2 / 4) * part
    return enhanced_sum / (gt_size - 1 + EPS)


def e_measure_curves(pred, gt):
    tp, fp, tn, fn = dynamic_confusion(pred, gt)
    curve = e_measure_with_confusion(tp, fp, tn, fn, gt.size)
    adp_binary = pred >= adaptive_threshold(pred)
    adp_tp, adp_fp, adp_tn, adp_fn = confusion_from_binary(adp_binary, gt)
    adp = e_measure_with_confusion(adp_tp, adp_fp, adp_tn, adp_fn, gt.size)
    return curve, adp


def s_object(region):
    mean = np.mean(region)
    if region.size > 1:
        std = np.std(region, ddof=1)
    else:
        std = 0
    return 2 * mean / (np.power(mean, 2) + 1 + std + EPS)


def ssim(pred, gt):
    h, w = pred.shape
    n = h * w
    x = np.mean(pred)
    y = np.mean(gt)
    sigma_x = np.sum((pred - x) ** 2) / (n - 1 + EPS)
    sigma_y = np.sum((gt - y) ** 2) / (n - 1 + EPS)
    sigma_xy = np.sum((pred - x) * (gt - y)) / (n - 1 + EPS)
    alpha = 4 * x * y * sigma_xy
    beta = (x**2 + y**2) * (sigma_x + sigma_y)
    if alpha != 0:
        return alpha / (beta + EPS)
    if alpha == 0 and beta == 0:
        return 1
    return 0


def s_region(pred, gt):
    h, w = gt.shape
    area = h * w
    if np.count_nonzero(gt) == 0:
        cy, cx = np.round(h / 2), np.round(w / 2)
    else:
        cy, cx = np.argwhere(gt).mean(axis=0).round()
    cy, cx = int(cy) + 1, int(cx) + 1

    w_lt = cx * cy / area
    w_rt = cy * (w - cx) / area
    w_lb = (h - cy) * cx / area
    w_rb = 1 - w_lt - w_rt - w_lb
    return (
        ssim(pred[0:cy, 0:cx], gt[0:cy, 0:cx]) * w_lt
        + ssim(pred[0:cy, cx:w], gt[0:cy, cx:w]) * w_rt
        + ssim(pred[cy:h, 0:cx], gt[cy:h, 0:cx]) * w_lb
        + ssim(pred[cy:h, cx:w], gt[cy:h, cx:w]) * w_rb
    )


def s_measure(pred, gt, alpha=0.5):
    y = np.mean(gt)
    if y == 0:
        return 1 - np.mean(pred)
    if y == 1:
        return np.mean(pred)
    fg_score = s_object(pred[gt]) * y
    bg_score = s_object((1 - pred)[~gt]) * (1 - y)
    object_score = fg_score + bg_score
    region_score = s_region(pred, gt)
    return np.maximum(0, object_score * alpha + region_score * (1 - alpha))


def matlab_style_gauss2d(shape=(7, 7), sigma=5):
    m, n = [(ss - 1) / 2 for ss in shape]
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    sumh = h.sum()
    if sumh != 0:
        h /= sumh
    return h


def weighted_f_measure(pred, gt, beta=1):
    if np.all(~gt):
        return 0
    dst, idx = bwdist(gt == 0, return_indices=True)
    error = np.abs(pred - gt)
    et = np.copy(error)
    et[gt == 0] = et[idx[0][gt == 0], idx[1][gt == 0]]
    ea = convolve(et, weights=matlab_style_gauss2d((7, 7), sigma=5), mode="constant", cval=0)
    min_error = np.where(gt & (ea < error), ea, error)
    weights = np.where(gt == 0, 2 - np.exp(np.log(0.5) / 5 * dst), np.ones_like(gt))
    ew = min_error * weights
    tpw = np.sum(gt) - np.sum(ew[gt == 1])
    fpw = np.sum(ew[gt == 0])
    r = 1 - np.mean(ew[gt == 1])
    p = tpw / (tpw + fpw + EPS)
    return (1 + beta) * r * p / (r + beta * p + EPS)


def evaluate_one_sample(task):
    image_path, gt_path, pred_path = task
    gt = read_uint8_gray(gt_path)
    pred = resize_like(read_uint8_gray(pred_path), gt)
    pred, gt = prepare_data(pred, gt)

    dyn = dynamic_confusion(pred, gt)
    adp = confusion_from_binary(pred >= adaptive_threshold(pred), gt)
    e_curve, adp_e = e_measure_curves(pred, gt)

    return {
        "mae": float(np.mean(np.abs(pred - gt))),
        "sm": float(s_measure(pred, gt)),
        "wfm": float(weighted_f_measure(pred, gt)),
        "fm_curve": fmeasure(*dyn),
        "em_curve": e_curve,
        "adpfm": float(fmeasure(*adp)),
        "adpem": float(adp_e),
    }


def build_tasks(dataset_name, pred_root):
    dataset_root = Path(DATASETS[dataset_name])
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    image_files = list_files(dataset_root / "RGB")
    if not image_files:
        raise RuntimeError(f"No RGB images found in {dataset_root / 'RGB'}")
    gt_root = dataset_root / "GT"
    pred_dir = Path(pred_root) / dataset_name
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")
    gt_by_stem = files_by_stem(gt_root)
    pred_by_stem = files_by_stem(pred_dir)
    tasks = []
    for image_path in image_files:
        gt_path = gt_by_stem.get(image_path.stem)
        pred_path = pred_by_stem.get(image_path.stem)
        if pred_path is None:
            raise FileNotFoundError(f"Missing prediction map for image: {image_path}")
        if gt_path is None:
            raise FileNotFoundError(f"Missing GT map for image: {image_path}")
        tasks.append((image_path, gt_path, pred_path))
    return tasks


def summarize_records(records):
    if not records:
        raise RuntimeError("Cannot summarize an empty evaluation set.")
    scalars = [
        "mae",
        "sm",
        "wfm",
        "adpfm",
        "adpem",
    ]
    curves = ["fm", "em"]
    summary = {name: float(np.mean([record[name] for record in records], dtype=TYPE)) for name in scalars}
    for name in curves:
        curve = np.mean(np.array([record[f"{name}_curve"] for record in records], dtype=TYPE), axis=0)
        summary[f"max{name}"] = float(curve.max())
        summary[f"avg{name}"] = float(curve.mean())
    summary["N"] = len(records)
    return summary


def evaluate_dataset(dataset_name, pred_root, metric_workers):
    tasks = build_tasks(dataset_name, pred_root)
    print(f"[{dataset_name}] evaluating {len(tasks)} maps with {metric_workers} CPU workers")
    start = time.time()
    if metric_workers <= 1:
        records = []
        for idx, task in enumerate(tasks, start=1):
            records.append(evaluate_one_sample(task))
            if idx % 500 == 0 or idx == len(tasks):
                print(f"[{dataset_name}] {idx}/{len(tasks)}")
    else:
        records = []
        with mp.get_context("fork").Pool(processes=metric_workers) as pool:
            for idx, record in enumerate(pool.imap(evaluate_one_sample, tasks, chunksize=16), start=1):
                records.append(record)
                if idx % 500 == 0 or idx == len(tasks):
                    print(f"[{dataset_name}] {idx}/{len(tasks)}")
    summary = summarize_records(records)
    summary["seconds"] = time.time() - start
    return summary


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


def conv_macs(module, input_tensor, output_tensor):
    kernel_h, kernel_w = module.kernel_size
    groups = module.groups

    if module.transposed:
        input_tensor = input_tensor[0]
        batch, in_channels, in_h, in_w = input_tensor.shape
        return (
            batch
            * in_channels
            * in_h
            * in_w
            * (module.out_channels // groups)
            * kernel_h
            * kernel_w
        )

    batch, _, out_h, out_w = output_tensor.shape
    return (
        batch
        * module.out_channels
        * out_h
        * out_w
        * (module.in_channels // groups)
        * kernel_h
        * kernel_w
    )


def linear_macs(module, input_tensor, output_tensor):
    return output_tensor.numel() * module.in_features


def _first_block_mlp_hidden_dim(backbone):
    blocks = getattr(backbone, "blocks", None)
    if not blocks:
        return None
    mlp = getattr(blocks[0], "mlp", None)
    if mlp is None:
        return None
    if hasattr(mlp, "fc1"):
        return mlp.fc1.out_features
    if hasattr(mlp, "w1"):
        return mlp.w1.out_features
    return None


def dinov3_vit_macs(backbone, input_size):
    """Explicit DINOv3 ViT MACs; profiler hooks often miss SDPA attention."""
    patch_size = getattr(backbone, "patch_size", None)
    embed_dim = getattr(backbone, "embed_dim", None)
    depth = getattr(backbone, "n_blocks", None)
    num_heads = getattr(backbone, "num_heads", None)
    if None in (patch_size, embed_dim, depth, num_heads):
        return None

    patch_h = input_size // patch_size
    patch_w = input_size // patch_size
    patch_tokens = patch_h * patch_w
    prefix_tokens = 1 + getattr(backbone, "n_storage_tokens", 0)
    tokens = patch_tokens + prefix_tokens
    mlp_hidden_dim = _first_block_mlp_hidden_dim(backbone)
    if mlp_hidden_dim is None:
        return None

    patch_embed_macs = patch_tokens * embed_dim * 3 * patch_size * patch_size
    qkv_macs = tokens * embed_dim * 3 * embed_dim
    attn_proj_macs = tokens * embed_dim * embed_dim
    attention_macs = 2 * tokens * tokens * embed_dim
    mlp_macs = 2 * tokens * embed_dim * mlp_hidden_dim
    block_macs = qkv_macs + attn_proj_macs + attention_macs + mlp_macs

    return float(patch_embed_macs + depth * block_macs)


def proto_retr_module_macs(model, input_size, device):
    import torch
    import torch.nn as nn

    macs = {"adapters": 0.0, "fusion_linear_conv": 0.0, "decoder": 0.0}
    handles = []
    conv_types = (nn.Conv2d, nn.ConvTranspose2d)

    def add_linear_macs(module, inputs, output, category):
        macs[category] += linear_macs(module, inputs, output)

    def add_conv_macs(module, inputs, output, category):
        macs[category] += conv_macs(module, inputs, output)

    for name, module in model.named_modules():
        if ".adapter." in name:
            category = "adapters"
        elif name.startswith("fusion."):
            category = "fusion_linear_conv"
        elif name.startswith("decode_head."):
            category = "decoder"
        else:
            continue

        if isinstance(module, nn.Linear):
            handles.append(
                module.register_forward_hook(
                    lambda mod, inputs, output, key=category: add_linear_macs(
                        mod, inputs, output, key
                    )
                )
            )
        elif isinstance(module, conv_types):
            handles.append(
                module.register_forward_hook(
                    lambda mod, inputs, output, key=category: add_conv_macs(
                        mod, inputs, output, key
                    )
                )
            )

    rgb = torch.randn(1, 3, input_size, input_size, device=device)
    thermal = torch.randn(1, 3, input_size, input_size, device=device)
    with torch.inference_mode():
        model(rgb, thermal)
    for handle in handles:
        handle.remove()
    return macs


def proto_retr_matmul_macs(model, input_size):
    patch_h = input_size // model.patch_size
    patch_w = input_size // model.patch_size
    tokens = patch_h * patch_w
    dim = model.rgb_dino.embed_dim
    levels = len(model.fusion.cross)
    pool_m = min(model.fusion.pool_m, tokens)
    topk = min(model.fusion.cross[0].topk, pool_m)

    prototype = 2 * tokens * dim
    cross_logits = levels * tokens * pool_m * dim
    cross_weighted_sum = levels * tokens * topk * dim
    return float(prototype + cross_logits + cross_weighted_sum)


def backbone_macs(backbone, input_size):
    explicit_macs = dinov3_vit_macs(backbone, input_size)
    if explicit_macs is not None:
        return explicit_macs
    return float(backbone.flops()) if hasattr(backbone, "flops") else 0.0


def model_macs(model, input_size, device):
    rgb_macs = backbone_macs(model.rgb_dino, input_size)
    thermal_macs = backbone_macs(model.t_dino, input_size)
    module_macs = proto_retr_module_macs(model, input_size, device)
    fusion_matmul = proto_retr_matmul_macs(model, input_size)
    total = (
        rgb_macs
        + thermal_macs
        + module_macs["adapters"]
        + module_macs["fusion_linear_conv"]
        + fusion_matmul
        + module_macs["decoder"]
    )
    return {
        "rgb_backbone": float(rgb_macs),
        "thermal_backbone": float(thermal_macs),
        "adapters": float(module_macs["adapters"]),
        "fusion_linear_conv": float(module_macs["fusion_linear_conv"]),
        "fusion_matmul": fusion_matmul,
        "decoder": float(module_macs["decoder"]),
        "total": float(total),
    }


def format_macs_detail(macs_detail):
    return (
        f"RGB backbone {macs_detail['rgb_backbone'] / 1e9:.3f} G, "
        f"thermal backbone {macs_detail['thermal_backbone'] / 1e9:.3f} G, "
        f"adapters {macs_detail['adapters'] / 1e9:.3f} G, "
        f"fusion linear/conv {macs_detail['fusion_linear_conv'] / 1e9:.3f} G, "
        f"fusion matmul {macs_detail['fusion_matmul'] / 1e9:.3f} G, "
        f"decoder {macs_detail['decoder'] / 1e9:.3f} G"
    )


def measure_fps(model, input_size, warmup, iters, repeats, device):
    import torch

    rgb = torch.randn(1, 3, input_size, input_size, device=device)
    thermal = torch.rand(1, 3, input_size, input_size, device=device)
    model.eval()

    latency_runs_ms = []
    with torch.no_grad():
        for _ in range(warmup):
            model(rgb, thermal)

        for _ in range(repeats):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(iters):
                model(rgb, thermal)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            latency_runs_ms.append(1000.0 * elapsed / iters)

    latency_runs_ms = np.asarray(latency_runs_ms, dtype=np.float64)
    median_latency_ms = float(np.median(latency_runs_ms))
    return {
        "fps": 1000.0 / median_latency_ms,
        "latency_ms": median_latency_ms,
        "latency_mean_ms": float(latency_runs_ms.mean()),
        "latency_std_ms": float(latency_runs_ms.std()),
        "latency_min_ms": float(latency_runs_ms.min()),
        "latency_max_ms": float(latency_runs_ms.max()),
        "warmup": warmup,
        "iters": iters,
        "repeats": repeats,
    }


def efficiency_report(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import torch

    from Code.lib.model_dino_base_ProtoRetr import ATR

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

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )
    parameter_summary = model.trainable_parameter_summary()
    if parameter_summary["total_params"] != total_params:
        raise RuntimeError("Total parameter count disagrees with the model summary.")
    if parameter_summary["trainable_params"] != trainable_params:
        raise RuntimeError("Trainable parameter count disagrees with the model summary.")
    macs_detail = model_macs(model, args.testsize, device)
    macs = macs_detail["total"]
    timing = measure_fps(
        model,
        args.testsize,
        args.fps_warmup,
        args.fps_iters,
        args.fps_repeats,
        device,
    )
    return {
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "input_size": args.testsize,
        "fusion": {
            "pool_m": args.pool_m,
            "topk_fuse": args.topk_fuse,
            "fuse_heads": args.fuse_heads,
        },
        "total_params": total_params,
        "trainable_params": trainable_params,
        "parameter_summary": parameter_summary,
        "MACs": macs,
        "MACs_detail": macs_detail,
        "GFLOPs_MAC_convention": macs / 1e9,
        "GFLOPs_2op_convention": 2.0 * macs / 1e9,
        "timing": timing,
    }


def format_results(dataset_results, efficiency):
    metric_order = [
        "mae",
        "maxfm",
        "avgfm",
        "adpfm",
        "maxem",
        "avgem",
        "adpem",
        "sm",
        "wfm",
    ]
    lines = []
    lines.append("RGB-T SOD Evaluation Results (PySODEvalToolkit/PySODMetrics-compatible)")
    lines.append("=" * 80)
    header = "Dataset      N     " + "  ".join(f"{name:>7s}" for name in metric_order)
    lines.append(header)
    lines.append("-" * len(header))
    for dataset_name, result in dataset_results.items():
        values = "  ".join(f"{result[name]:7.4f}" for name in metric_order)
        lines.append(f"{dataset_name:<12s}{int(result['N']):5d}  {values}")
    lines.append("")
    lines.append("Efficiency")
    lines.append("-" * 80)
    lines.append(
        f"Device: {efficiency['device']} ({efficiency['device_name']})"
    )
    lines.append(
        "Runtime: PyTorch {} | CUDA {} | cuDNN {} | "
        "TF32 matmul={} cudnn={}".format(
            efficiency["torch_version"],
            efficiency["cuda_version"],
            efficiency["cudnn_version"],
            efficiency["matmul_allow_tf32"],
            efficiency["cudnn_allow_tf32"],
        )
    )
    fusion = efficiency["fusion"]
    lines.append(
        "Fusion: PrototypeRetrieval(pool_m={}, topk={}, heads={})".format(
            fusion["pool_m"], fusion["topk_fuse"], fusion["fuse_heads"]
        )
    )
    lines.append(
        f"Total params: {efficiency['total_params'] / 1e6:.3f} M "
        f"({efficiency['total_params']:,})"
    )
    lines.append(
        f"Trainable params: {efficiency['trainable_params'] / 1e6:.3f} M "
        f"({efficiency['trainable_params']:,})"
    )
    parameter_summary = efficiency["parameter_summary"]
    lines.append(
        "Trainable breakdown: adapters {:.3f} M, decoder {:.3f} M, "
        "fusion {:.3f} M, backbone norms {:.3f} M; ratio {:.3f}%".format(
            parameter_summary["adapter_params"] / 1e6,
            parameter_summary["decoder_params"] / 1e6,
            parameter_summary["fusion_params"] / 1e6,
            parameter_summary["norm_trainable_params"] / 1e6,
            100.0 * parameter_summary["trainable_ratio"],
        )
    )
    size = efficiency["input_size"]
    lines.append(
        f"Estimated dense MACs @{size}x{size}: "
        f"{efficiency['MACs'] / 1e9:.3f} G"
    )
    lines.append(f"MACs breakdown: {format_macs_detail(efficiency['MACs_detail'])}")
    lines.append(
        f"Legacy 1-MAC=1-op value @{size}x{size}: "
        f"{efficiency['GFLOPs_MAC_convention']:.3f} GOp"
    )
    lines.append(
        f"Estimated dense GFLOPs @{size}x{size} (1 MAC = 2 FLOPs): "
        f"{efficiency['GFLOPs_2op_convention']:.3f} G"
    )
    timing = efficiency["timing"]
    lines.append(
        f"Model-only latency @{size}x{size}, batch=1: "
        f"{timing['latency_ms']:.3f} ms (median)"
    )
    lines.append(
        f"Model-only FPS @{size}x{size}, batch=1: {timing['fps']:.3f}"
    )
    lines.append(
        "Latency variation: mean={:.3f} ms, std={:.3f} ms, "
        "min={:.3f} ms, max={:.3f} ms; warmup={}, "
        "iters/run={}, repeats={}".format(
            timing["latency_mean_ms"],
            timing["latency_std_ms"],
            timing["latency_min_ms"],
            timing["latency_max_ms"],
            timing["warmup"],
            timing["iters"],
            timing["repeats"],
        )
    )
    lines.append("")
    lines.append("Notes")
    lines.append("- SOD metrics are computed on CPU with NumPy/SciPy to match PySODEvalToolkit/PySODMetrics.")
    lines.append(
        "- Model-only timing covers model(rgb, thermal) in FP32 with inputs "
        "already on the device; it excludes loading, resize, host-to-device "
        "transfer, post-processing, and image writing."
    )
    lines.append(
        "- Timing uses synchronized wall-clock measurements and reports the "
        "median across repeated runs. Use an otherwise idle, thermally stable "
        "GPU for a publishable number."
    )
    lines.append(
        "- DINOv3 construction and checkpoint loading happen before timing. "
        "Train/test/eval use the same ATR constructor and local torch.hub loader."
    )
    lines.append(
        "- Total parameters include both DINOv3 backbone instances and all frozen and "
        "trainable modules; trainable parameters follow requires_grad exactly "
        "as in train.py and are cross-checked against the model summary."
    )
    lines.append(
        "- The strict FLOP line uses 2 floating-point operations per MAC; the "
        "legacy 1-MAC=1-op value is retained only for comparison with papers "
        "and tools that use that convention."
    )
    lines.append(
        "- Dense MACs estimate DINOv3 qkv/proj/SDPA/MLP, adapters, "
        "PrototypeRetrieval linear/conv/matmul, and decoder. Norms, activations, RoPE, softmax, "
        "top-k, interpolation, and memory traffic are excluded."
    )
    return "\n".join(lines)


def main():
    args = parse_args()
    if args.testsize <= 0 or args.testsize % 16 != 0:
        raise ValueError("--testsize must be a positive multiple of patch size 16.")
    if args.fps_warmup < 0 or args.fps_iters <= 0 or args.fps_repeats <= 0:
        raise ValueError(
            "--fps-warmup must be non-negative; --fps-iters and "
            "--fps-repeats must be positive."
        )
    if args.metric_workers <= 0:
        raise ValueError("--metric-workers must be positive.")
    set_seed(args.seed)

    dataset_results = {}
    for dataset_name in args.datasets:
        dataset_results[dataset_name] = evaluate_dataset(dataset_name, args.pred_root, args.metric_workers)
    efficiency = efficiency_report(args)
    text = format_results(dataset_results, efficiency)
    print(text)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved results to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
