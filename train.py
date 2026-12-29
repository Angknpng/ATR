import argparse
import logging
import math
import os
import random
from datetime import datetime


def _early_gpu_id():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu_id", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    args, _ = parser.parse_known_args()
    return args.gpu_id


# Set visible GPUs before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = _early_gpu_id()

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import Code.utils.misc as utils
import Code.utils.samplers as samplers
from Code.lib.model_dino_base_ProtoRetr import ATR
from Code.utils.data import SalObjDataset, test_dataset
from Code.utils.default import _C as cfg
from Code.utils.options import opt
from Code.utils.utils import clip_gradient
from smooth_loss import get_saliency_smoothness
from ssim_loss import ssim_loss_term

cudnn.benchmark = True

cfg = cfg
utils.init_distributed_mode(cfg.TRAIN)
device = torch.device(cfg.TRAIN.device)
seed = cfg.TRAIN.seed + utils.get_rank()
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

LAMBDA_G = getattr(opt, "lambda_g", 0.5)
LAMBDA_BAL = getattr(opt, "lambda_bal", 0.05)
model = ATR(
    dino_repo_dir=opt.repo_dir,
    dino_checkpoint=opt.dino_ckpt,
    fuse_heads=getattr(opt, "fuse_heads", 8),
    topk_fuse=getattr(opt, "topk_fuse", 8),
    proj_dim=getattr(opt, "proj_dim", 256),
    m_fg=getattr(opt, "m_fg", 32),
    m_bg=getattr(opt, "m_bg", 32),
    tau_null=getattr(opt, "tau_null", 0.7),
    per_level_prior=getattr(opt, "per_level_prior", False),
    g_contrast_only=getattr(opt, "g_contrast_only", False),
    adapter_all=getattr(opt, "adapter_all", False),
    backbone_eval=getattr(opt, "backbone_eval", False),
    decoder=getattr(opt, "decoder", "segdino"),
    dpt_channels=getattr(opt, "dpt_channels", 128),
    dpt_norm=getattr(opt, "dpt_norm", False),
    dpt_depthwise=getattr(opt, "dpt_depthwise", False),
    dpt_resscale=getattr(opt, "dpt_resscale", False),
    deep_sup=getattr(opt, "deep_sup", False),
)
if opt.load is not None:
    model.load_pre(opt.load)
    print("[Setup] load request: {}".format(opt.load), flush=True)

model.to(device)
if getattr(opt, "ablate_fusion", False):
    model.set_ablate(True)
    model.t_dino.requires_grad_(False)
    for p in model.fusion.blocks.parameters():
        p.requires_grad_(False)
n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)


def _use_weight_decay(name, param):
    if not param.requires_grad:
        return False
    if param.ndim <= 1 or name.endswith(".bias"):
        return False
    no_decay_keywords = ("pos_embed", "cls_token", "register_tokens", "mask_token", "norm")
    return not any(keyword in name for keyword in no_decay_keywords)


def build_adamw_param_groups(model, weight_decay):
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _use_weight_decay(name, param):
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def cosine_warmup_lr(epoch, total_epochs, base_lr, min_lr, warmup_epochs):
    min_lr = min(min_lr, base_lr)
    warmup_epochs = max(int(warmup_epochs), 0)
    total_epochs = max(int(total_epochs), 1)
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return base_lr * epoch / warmup_epochs
    cosine_epochs = max(total_epochs - warmup_epochs, 1)
    progress = min(max((epoch - warmup_epochs) / cosine_epochs, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


param_groups = build_adamw_param_groups(model, opt.weight_decay)
optimizer = torch.optim.AdamW(param_groups, lr=opt.lr)

train_image_root = opt.rgb_label_root
train_gt_root = opt.gt_label_root
train_depth_root = opt.depth_label_root
val_image_root = opt.val_rgb_root
val_gt_root = opt.val_gt_root
val_depth_root = opt.val_depth_root
save_path = opt.save_path
os.makedirs(save_path, exist_ok=True)

if utils.is_main_process():
    print("[Setup] Loading datasets...", flush=True)
dataset_train = SalObjDataset(train_image_root, train_gt_root, train_depth_root,
                              trainsize=opt.trainsize,
                              t_jitter=opt.t_jitter,
                              t_jitter_rot=opt.t_jitter_rot,
                              t_jitter_trans=opt.t_jitter_trans,
                              t_jitter_p=opt.t_jitter_p,
                              gt_peper=not getattr(opt, "no_gt_peper", False))
dataset_test = test_dataset(val_image_root, val_gt_root, val_depth_root, opt.trainsize)

if cfg.TRAIN.distributed:
    sampler_train = samplers.DistributedSampler(dataset_train)
else:
    sampler_train = torch.utils.data.RandomSampler(dataset_train)

batch_sampler_train = torch.utils.data.BatchSampler(
    sampler_train, opt.batchsize, drop_last=True)
train_loader = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                          num_workers=16, pin_memory=True)
total_step = len(train_loader)

if cfg.TRAIN.distributed:
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[cfg.TRAIN.gpu], find_unused_parameters=False)

if utils.is_main_process():
    logging.basicConfig(
        filename=os.path.join(save_path, "log.log"),
        format="[%(asctime)s][%(levelname)s] %(message)s",
        level=logging.INFO,
        filemode="a",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
else:
    logging.getLogger().disabled = True


def log_event(message):
    if utils.is_main_process():
        print(message, flush=True)
        logging.info(message)


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


log_event("=" * 88)
log_event("[Setup] DINOv3-RGBT-SOD training")
log_event("[Setup] distributed={} | world_size={} | rank={} | local_rank={} | visible_gpus={}".format(
    cfg.TRAIN.distributed,
    utils.get_world_size(),
    utils.get_rank(),
    getattr(cfg.TRAIN, "gpu", 0),
    os.environ.get("CUDA_VISIBLE_DEVICES", ""),
))
log_event("[Setup] backbone=DINOv3 ViT-B/16 | repo_dir={} | dino_ckpt={}".format(
    opt.repo_dir, opt.dino_ckpt))
log_event("[Setup] decoder={} | dpt_channels={} | dpt_norm={} | dpt_depthwise={} | dpt_resscale={}".format(
    getattr(opt, "decoder", "segdino"), getattr(opt, "dpt_channels", 128),
    getattr(opt, "dpt_norm", False), getattr(opt, "dpt_depthwise", False),
    getattr(opt, "dpt_resscale", False)))
log_event("[Setup] fusion=PrototypeRetrievalFgBg | lambda_g={} | proj_dim={} | m_fg={} | m_bg={} | topk={} | heads={} | g_contrast_only={}".format(
    LAMBDA_G, getattr(opt, "proj_dim", 256), getattr(opt, "m_fg", 32),
    getattr(opt, "m_bg", 32), getattr(opt, "topk_fuse", 8),
    getattr(opt, "fuse_heads", 8), getattr(opt, "g_contrast_only", False)))
log_event("[Setup] train_rgb={} | train_t={} | train_gt={}".format(
    train_image_root, train_depth_root, train_gt_root))
log_event("[Setup] val_rgb={} | val_t={} | val_gt={}".format(
    val_image_root, val_depth_root, val_gt_root))
decay_param_count = sum(p.numel() for p in optimizer.param_groups[0]["params"])
no_decay_param_count = sum(p.numel() for p in optimizer.param_groups[1]["params"])
log_event("[Setup] epochs={} | batch_size_per_rank={} | train_size={} | base_lr={:.2e} | min_lr={:.2e} | warmup_epoch={} | weight_decay={:.2e} | clip={} | seed={}".format(
    opt.epoch - 1, opt.batchsize, opt.trainsize, opt.lr, opt.min_lr, opt.warmup_epoch, opt.weight_decay, opt.clip, seed))
log_event("[Setup] scheduler=linear_warmup_cosine | decay_params={:,} | no_decay_params={:,}".format(
    decay_param_count, no_decay_param_count))
log_event("[Setup] main_loss={} | t_jitter={} | t_jitter_rot={} | t_jitter_trans={} | t_jitter_p={}".format(
    opt.main_loss, opt.t_jitter, opt.t_jitter_rot, opt.t_jitter_trans, opt.t_jitter_p))
log_event("[Setup] lambda_ssim={} | smooth_s1={} | deep_sup={} | lambda_deep={}".format(
    getattr(opt, "lambda_ssim", 0.0), getattr(opt, "smooth_s1", 10.0),
    getattr(opt, "deep_sup", False), getattr(opt, "lambda_deep", 0.5)))
log_event("[Setup] per_level_prior={} | gt_peper={}".format(
    getattr(opt, "per_level_prior", False), not getattr(opt, "no_gt_peper", False)))
log_event("[Setup] train_samples={} | steps_per_epoch={} | val_samples={} | trainable_params={:,}".format(
    len(dataset_train), total_step, dataset_test.size, n_parameters))
log_event("[Setup] save_path={}".format(save_path))

step = 0
best_mae = 1
best_epoch = 0


def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


class SoftDiceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(SoftDiceLoss, self).__init__()

    def forward(self, logits, targets):
        num = targets.size(0)
        smooth = 1
        probs = torch.sigmoid(logits)
        m1 = probs.view(num, -1)
        m2 = targets.view(num, -1)
        intersection = m1 * m2
        score = 2. * (intersection.sum(1) + smooth) / (m1.sum(1) + m2.sum(1) + smooth)
        return 1 - score.sum() / num


dice = SoftDiceLoss()


def atr_saliency_loss(out, aux, gts, opt, lambda_g, lambda_bal):
    """Return the training objective and its unweighted components for logging.

    The checkpoint recipe differs from Eq. (13). It uses weighted BCE + IoU
    for the coarse prior and side outputs. The final prediction uses the
    configured classification/structure term, Dice, smoothness and optional
    SSIM. The injection gate has a separate balance penalty.
    """
    out_prob = torch.sigmoid(out)
    smooth_loss = get_saliency_smoothness(
        out_prob, gts, s1=getattr(opt, "smooth_s1", 10.0))
    if opt.main_loss == "structure":
        cls_loss = structure_loss(out, gts)
    else:
        cls_loss = F.binary_cross_entropy_with_logits(out, gts)
    dice_loss = dice(out, gts)
    ssim_loss = out.new_tensor(0.0)
    if getattr(opt, "lambda_ssim", 0.0) > 0:
        ssim_loss = ssim_loss_term(out_prob, gts)
    main_loss = (
        cls_loss
        + smooth_loss
        + dice_loss
        + getattr(opt, "lambda_ssim", 0.0) * ssim_loss
    )
    m_c = F.interpolate(
        aux["g_map"],
        size=gts.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    g_loss = structure_loss(m_c, gts)
    bal_loss = aux["balance_loss"]
    deep_loss = out.new_tensor(0.0)
    for side in aux.get("deep_outs", []):
        side_gt = F.interpolate(
            gts,
            size=side.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        deep_loss = deep_loss + structure_loss(side, side_gt)
    loss = (
        main_loss
        + lambda_g * g_loss
        + lambda_bal * bal_loss
        + getattr(opt, "lambda_deep", 0.5) * deep_loss
    )
    return loss, {
        "cls": cls_loss,
        "smooth": smooth_loss,
        "dice": dice_loss,
        "ssim": ssim_loss,
        "deep": deep_loss,
        "g": g_loss,
        "bal": bal_loss,
    }


def train(train_loader, model, optimizer, epoch, save_path):
    global step
    model.train()
    loss_all = 0.0
    epoch_step = 0
    if cfg.TRAIN.distributed:
        sampler_train.set_epoch(epoch)

    try:
        for i, (images, gts, depths) in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            images = images.to(device, non_blocking=True)
            gts = gts.to(device, non_blocking=True)
            depths = depths.to(device, non_blocking=True)

            out, aux = model(images, depths)
            loss, terms = atr_saliency_loss(
                out, aux, gts, opt, LAMBDA_G, LAMBDA_BAL
            )
            loss.backward()

            clip_gradient(optimizer, opt.clip)
            optimizer.step()
            step += 1
            epoch_step += 1
            loss_all += float(loss.detach())

            if i % 50 == 0 or i == total_step or i == 1:
                lr = optimizer.param_groups[0]["lr"]
                log_event(
                    "[Train] epoch={:03d}/{:03d} step={:04d}/{:04d} lr={:.2e} "
                    "loss={:.4f} cls={:.4f} smooth={:.4f} dice={:.4f} ssim={:.4f} "
                    "deep={:.4f} g={:.4f} bal={:.4f} "
                    "g_mean={:.3f} str_fg={:.3f} str_bg={:.3f} a_fg={:.3f} a_bg={:.3f}".format(
                        epoch, opt.epoch - 1, i, total_step, lr,
                        float(loss.detach()), float(terms["cls"].detach()),
                        float(terms["smooth"].detach()), float(terms["dice"].detach()),
                        float(terms["ssim"].detach()), float(terms["deep"].detach()),
                        float(terms["g"].detach()), float(terms["bal"].detach()),
                        float(aux["g_mean"]), float(aux["ratio_fg"]), float(aux["ratio_bg"]),
                        float(aux["alpha_fg"]), float(aux["alpha_bg"])))

        avg_loss = loss_all / max(epoch_step, 1)
        log_event("[Train] epoch={:03d}/{:03d} avg_loss={:.4f}".format(
            epoch, opt.epoch - 1, avg_loss))

        if utils.is_main_process() and epoch % 10 == 0 and epoch >= 40:
            model_to_save = unwrap_model(model)
            ckpt_path = os.path.join(save_path, "ATR_epoch_{}.pth".format(epoch))
            torch.save(model_to_save.state_dict(), ckpt_path)
            log_event("[Checkpoint] saved epoch checkpoint: {}".format(ckpt_path))

    except KeyboardInterrupt:
        log_event("[Interrupt] saving checkpoint before exit")
        os.makedirs(save_path, exist_ok=True)
        if utils.is_main_process():
            model_to_save = unwrap_model(model)
            ckpt_path = os.path.join(save_path, "ATR_epoch_{}.pth".format(epoch + 1))
            torch.save(model_to_save.state_dict(), ckpt_path)
            log_event("[Checkpoint] saved interrupt checkpoint: {}".format(ckpt_path))
        raise


# test function
def val(ds, model, epoch, save_path):
    global best_mae, best_epoch
    model.eval()
    rank = utils.get_rank()
    world = max(utils.get_world_size(), 1)
    local_sum = 0.0
    local_cnt = 0

    with torch.no_grad():
        for idx in range(rank, ds.size, world):
            image = ds.transform(ds.rgb_loader(ds.images[idx])).unsqueeze(0)
            depth = ds.depths_transform(ds.rgb_loader(ds.depths[idx])).unsqueeze(0)
            gt = np.asarray(ds.binary_loader(ds.gts[idx]), np.float32)
            gt /= gt.max() + 1e-8

            image = image.to(device, non_blocking=True)
            depth = depth.to(device, non_blocking=True)
            out, _ = model(image, depth)
            res = F.interpolate(out, size=gt.shape, mode="bilinear", align_corners=False)
            res = res.sigmoid().cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            local_sum += np.abs(res - gt).mean()
            local_cnt += 1

    stats = torch.tensor([local_sum, float(local_cnt)], dtype=torch.float64, device=device)
    if cfg.TRAIN.distributed:
        torch.distributed.all_reduce(stats)

    mae = float((stats[0] / stats[1].clamp_min(1.0)).item())
    improved = epoch == 1 or mae < best_mae
    if improved:
        best_mae = mae
        best_epoch = epoch
        if utils.is_main_process():
            model_to_save = unwrap_model(model)
            ckpt_path = os.path.join(save_path, "ATR_epoch_best.pth")
            torch.save(model_to_save.state_dict(), ckpt_path)
            log_event("[Checkpoint] saved best checkpoint: {}".format(ckpt_path))

    log_event("[Val] epoch={:03d}/{:03d} mae={:.6f} best_mae={:.6f} best_epoch={:03d}".format(
        epoch, opt.epoch - 1, mae, best_mae, best_epoch))


if __name__ == "__main__":
    log_event("[Run] start training at {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    total_epochs = opt.epoch - 1
    for epoch in range(1, opt.epoch):
        current_lr = cosine_warmup_lr(epoch, total_epochs, opt.lr, opt.min_lr, opt.warmup_epoch)
        set_optimizer_lr(optimizer, current_lr)
        train(train_loader, model, optimizer, epoch, save_path)
        if epoch == 1 or (epoch >= 40 and epoch % 5 == 0):
            val(dataset_test, unwrap_model(model), epoch, save_path)
    log_event("[Run] training finished at {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
