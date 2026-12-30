# 🌟 ATR

Official repository for our **AAAI 2027** paper **“Seek Before Fusion: Adaptive Thermal Retrieval for Unaligned RGB-T Salient Object Detection”**.

📄 [arXiv PDF](https://arxiv.org/pdf/2612.28143) · 📚 [Awesome-Unaligned-RGBT-SOD](https://github.com/Angknpng/Awesome-Unaligned-RGBT-SOD)

> 📰 **Dec 29, 2026** · [Code, weights and saliency maps](#usage) are now available.

## Method

When RGB and thermal images are misaligned, the most useful thermal evidence for an RGB region may lie elsewhere in the image. **Adaptive Thermal Retrieval (ATR)** searches the entire thermal image for that evidence before fusion.

![ATR framework. RGB foreground and background prototypes guide thermal support retrieval. Two routers control how the retrieved supports enhance each RGB token.](assets/framework.svg)

- **Thermal Support Retrieval (TSR)** uses a coarse RGB saliency map to build foreground and background prototypes. Each prototype retrieves the most relevant tokens from the full thermal feature map.
- **Support-Guided Enhancement (SGE)** uses an expert router to balance foreground and background evidence for each RGB token. An injection router uses the contrast between their support scores to control how much to inject. A null expert preserves the RGB token when thermal evidence is unreliable.

## Results

We trained ATR on 10,000 image pairs from [UVT20K](https://github.com/Angknpng/PCNet#dataset) with DINOv3-B. Table 1 reports 27.39M task-specific parameters. Including trainable backbone normalization parameters brings the total to 27.47M.

| Dataset | S<sub>m</sub> ↑ | F<sub>m</sub> ↑ | E<sub>m</sub> ↑ | MAE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| [UVT20K](https://github.com/Angknpng/PCNet#dataset) | 0.900 | 0.852 | 0.910 | 0.033 |
| [UVT2000](https://github.com/Angknpng/SACNet#uvt2000) | 0.851 | 0.730 | 0.857 | 0.031 |
| [UAV2400](https://github.com/VDT-2048/UAV-RGB-T-2400#download-dataset) | 0.517 | 0.142 | 0.695 | 0.056 |
| [Un-VT5000](https://github.com/lz118/Deep-Correlation-Network#unaligned-dataset) | 0.916 | 0.892 | 0.952 | 0.023 |
| [Un-VT1000](https://github.com/lz118/Deep-Correlation-Network#unaligned-dataset) | 0.942 | 0.931 | 0.955 | 0.015 |
| [Un-VT821](https://github.com/lz118/Deep-Correlation-Network#unaligned-dataset) | 0.910 | 0.882 | 0.945 | 0.023 |

## Usage

Use Python 3.11 and run the commands in one Bash session from the repository root. Replace the [DINOv3](https://github.com/facebookresearch/dinov3) source and ViT-B/16 weight paths below.

```bash
pip install -r requirements.txt
atr=(--repo_dir /path/to/dinov3 --dino_ckpt /path/to/dinov3_vitb16_pretrain.pth
     --adapter_all --g_contrast_only --decoder dpt --dpt_channels 256
     --dpt_norm --dpt_resscale --deep_sup)
```

### Test and evaluate

📦 **Weights and saliency maps** · [Baidu Netdisk](https://pan.baidu.com/s/1LBQ90mnwnRJM8N-Vl5_SQg?pwd=39dd) · Extraction code `39dd`

- Save the checkpoint from `Params` as `weights/ATR_DINOv3_B.pth`.
- To evaluate the released maps, copy the dataset folders from `Prediction` into `predictions/` and skip `test.py`. Evaluation still loads ATR for timing.

Set dataset paths (`RGB/`, `T/`, `GT/`) in [test.py](test.py) and [eval.py](eval.py).

```bash
sets=(UVT20K_Test UVT2000 UAV2400_Test Un-VT5000 Un-VT1000 Un-VT821)
python test.py "${atr[@]}" --datasets "${sets[@]}"
python eval.py "${atr[@]}" --datasets "${sets[@]}"
```

### Train on UVT20K

Set training and held-out validation paths in [options.py](Code/utils/options.py) with trailing slashes. The command runs 150 epochs on two GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py "${atr[@]}" \
  --epoch 151 --batchsize 20 --main_loss structure --lambda_ssim 1 --smooth_s1 2
```

The [training loss](train.py) differs from Eq. (13). It uses weighted BCE and IoU on all outputs, Dice, smoothness and SSIM on the final output, and a gate regularizer.

## 📖 Citation

If you find our work useful, please cite our paper.

```bibtex
@inproceedings{wang2027seek,
  title={Seek Before Fusion: Adaptive Thermal Retrieval for Unaligned {RGB-T} Salient Object Detection},
  author={Wang, Kunpeng and Zhang, Shuo and Ye, Qiao Lin},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
