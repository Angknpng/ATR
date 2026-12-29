import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--local_rank', '--local-rank', type=int, default=0, help='local rank')
parser.add_argument('--epoch',       type=int,   default=151,   help='epoch number')
parser.add_argument('--lr',          type=float, default=2e-4,  help='base learning rate')
parser.add_argument('--dino_lr',     type=float, default=1e-6,  help='deprecated; ignored because DINOv3 uses the main learning rate')
parser.add_argument('--batchsize',   type=int,   default=32,    help='training batch size')
parser.add_argument('--trainsize',   type=int,   default=384,   help='training dataset size')
parser.add_argument('--clip',        type=float, default=0.5,   help='gradient clipping margin')
parser.add_argument('--lw',          type=float, default=0.001, help='weight')
parser.add_argument('--weight_decay', type=float, default=1e-4, help='AdamW weight decay for decay-safe parameters')
parser.add_argument('--warmup_epoch', type=int,   default=5,    help='linear learning-rate warmup epochs')
parser.add_argument('--min_lr',       type=float, default=1e-6,  help='minimum learning rate for cosine schedule')
parser.add_argument('--decay_rate',  type=float, default=0.1,   help='deprecated; ignored because training uses warmup + cosine schedule')
parser.add_argument('--decay_epoch', type=int,   default=40,    help='deprecated; ignored because training uses warmup + cosine schedule')
parser.add_argument('--lambda_g',    type=float, default=0.5,   help='foreground prototype guidance loss weight')
parser.add_argument('--lambda_bal',  type=float, default=0.05,  help='anti-collapse weight on g->0 (null) direction')
parser.add_argument('--main_loss',   type=str,   default='bce', choices=['bce', 'structure'],
                    help='main saliency loss: bce keeps BCE+smooth+dice baseline; structure uses weighted BCE+IoU')
parser.add_argument('--t_jitter',     action='store_true', help='enable thermal-only misalignment jitter')
parser.add_argument('--t_jitter_rot', type=float, default=5.0, help='max absolute thermal jitter rotation in degrees')
parser.add_argument('--t_jitter_trans', type=float, default=0.03, help='thermal jitter translation as fraction of side length')
parser.add_argument('--t_jitter_p',   type=float, default=0.5, help='probability of applying thermal jitter when enabled')
parser.add_argument('--no_gt_peper', action='store_true', help='disable salt-pepper noise on GT (cleaner boundary supervision)')
parser.add_argument('--proj_dim',    type=int,   default=256,   help='shared projection dimension for fg/bg retrieval')
parser.add_argument('--m_fg',        type=int,   default=32,    help='foreground thermal candidates per retrieval layer')
parser.add_argument('--m_bg',        type=int,   default=32,    help='background thermal candidates per retrieval layer')
parser.add_argument('--tau_null',    type=float, default=0.7,   help='allowed mean null weight (1-g); soft lower bound mean(g)=1-tau_null')
parser.add_argument('--pool_m',      type=int,   default=64,    help='deprecated compatibility alias for old prototype retrieval pool size')
parser.add_argument('--topk_fuse',   type=int,   default=8,     help='top-k thermal tokens per RGB token in fusion')
parser.add_argument('--fuse_heads',  type=int,   default=8,     help='attention heads for prototype retrieval fusion')
parser.add_argument('--per_level_prior', action='store_true', help='use each level RGB feature (via shared g_head) for prototype prior instead of shared deep prior')
parser.add_argument('--g_contrast_only', action='store_true', help='condition injection strength g on the thermal retrieval contrast (s_fg-s_bg) ONLY, dropping the direct RGB feature input (default off = RGB+contrast, i.e. sad)')
parser.add_argument('--decoder', type=str, default='segdino', choices=['segdino', 'dpt'], help='decoder head: segdino baseline or DPT-style progressive decoder')
parser.add_argument('--dpt_channels', type=int, default=128, help='DPT decoder feature channels')
parser.add_argument('--dpt_norm', action='store_true', help='use GroupNorm inside DPT decoder residual units')
parser.add_argument('--dpt_resscale', action='store_true',
                    help='segdino_v2 SAD-style learnable per-channel residual scaling (LayerScale, init 1.0) in DPT residual units')
parser.add_argument('--dpt_depthwise', action='store_true', help='use depthwise separable 3x3 convs inside DPT decoder residual units')
parser.add_argument('--lambda_ssim', type=float, default=0.0, help='weight for main-output SSIM loss term')
parser.add_argument('--smooth_s1', type=float, default=10.0, help='first-order saliency smoothness weight')
parser.add_argument('--deep_sup', action='store_true', help='enable native-resolution DPT decoder side supervision')
parser.add_argument('--lambda_deep', type=float, default=0.5, help='total weight for DPT side-output deep supervision')

#pretrained backbone parameters path
parser.add_argument('--load',        type=str,   default=None,  help='train from checkpoints')
parser.add_argument('--gpu_id',      type=str,   default='1',   help='train use gpu')
parser.add_argument('--repo_dir',    type=str,   default='/path/to/dinov3', help='local DINOv3 repo dir for torch.hub.load')
parser.add_argument('--dino_ckpt',   type=str,   default='/path/to/pretrained/dinov3_vitb16_pretrain.pth', help='DINOv3 ViT-B/16 pretrained checkpoint path')
parser.add_argument('--adapter_all', action='store_true', help='use modality-specific adapters in every shared-backbone block')
parser.add_argument('--backbone_eval', action='store_true', help='set frozen shared DINOv3 backbone to eval() during training to disable RoPE coord rescale (train/val consistency)')
parser.add_argument('--ablate_fusion', action='store_true', help='RGB-only ablation: disable thermal injection (set_ablate) and freeze fusion blocks')

#dataset path of different task.
parser.add_argument('--rgb_label_root',      type=str, default='/path/to/datasets/UVT20K/Train/RGB/',           help='the training rgb images root')
parser.add_argument('--depth_label_root',    type=str, default='/path/to/datasets/UVT20K/Train/T/',         help='the training thermal images root')
parser.add_argument('--gt_label_root',       type=str, default='/path/to/datasets/UVT20K/Train/GT/',            help='the training gt images root')

#Evaluate dataset path during training, we use VT5000-Test or VT5000-Test-unalign or NJUD or ECSSD for deifferent task.
parser.add_argument('--val_rgb_root',        type=str, default='/path/to/datasets/UVT20K/Test/RGB/',      help='the test rgb images root')
parser.add_argument('--val_depth_root',      type=str, default='/path/to/datasets/UVT20K/Test/T/',    help='the test depth images root')
parser.add_argument('--val_gt_root',         type=str, default='/path/to/datasets/UVT20K/Test/GT/',       help='the test gt images root')

parser.add_argument('--save_path',           type=str, default='./outputs/train/',    help='the path to save models and logs')


opt = parser.parse_args()
