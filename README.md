# 🌟 ATR

Official repository for our **AAAI 2027** paper **“Seek Before Fusion: Adaptive Thermal Retrieval for Unaligned RGB-T Salient Object Detection”**.

📄 [arXiv PDF](https://arxiv.org/pdf/2612.28143) · 📚 [Awesome-Unaligned-RGBT-SOD](https://github.com/Angknpng/Awesome-Unaligned-RGBT-SOD)

> 📰 **News** · December 2026  
> Our paper has been accepted at **AAAI 2027**. We will release the source code here in stages.

## Method

When RGB and thermal images are misaligned, the most useful thermal evidence for an RGB region may lie elsewhere in the image. **Adaptive Thermal Retrieval (ATR)** searches the entire thermal image for that evidence before fusion.

![ATR framework. RGB foreground and background prototypes guide thermal support retrieval. Two routers control how the retrieved supports enhance each RGB token.](assets/framework.svg)

- **Thermal Support Retrieval (TSR)** uses a coarse RGB saliency map to build foreground and background prototypes. Each prototype retrieves the most relevant tokens from the full thermal feature map.
- **Support-Guided Enhancement (SGE)** uses an expert router to balance foreground and background evidence for each RGB token. An injection router uses the contrast between their support scores to control how much to inject. A null expert preserves the RGB token when thermal evidence is unreliable.

## Results

We trained ATR on 10,000 image pairs from [UVT20K](https://github.com/Angknpng/PCNet#dataset) using a frozen DINOv3-B backbone. ATR has 27.39M trainable parameters. The results below are from Table 1 of our paper.

| Dataset | S<sub>m</sub> ↑ | F<sub>m</sub> ↑ | E<sub>m</sub> ↑ | MAE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| [UVT20K](https://github.com/Angknpng/PCNet#dataset) | 0.900 | 0.852 | 0.910 | 0.033 |
| [UVT2000](https://github.com/Angknpng/SACNet#uvt2000) | 0.851 | 0.730 | 0.857 | 0.031 |
| [UAV2400](https://github.com/VDT-2048/UAV-RGB-T-2400#download-dataset) | 0.517 | 0.142 | 0.695 | 0.056 |
| [Un-VT5000](https://github.com/lz118/Deep-Correlation-Network#unaligned-dataset) | 0.916 | 0.892 | 0.952 | 0.023 |
| [Un-VT1000](https://github.com/lz118/Deep-Correlation-Network#unaligned-dataset) | 0.942 | 0.931 | 0.955 | 0.015 |
| [Un-VT821](https://github.com/lz118/Deep-Correlation-Network#unaligned-dataset) | 0.910 | 0.882 | 0.945 | 0.023 |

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
