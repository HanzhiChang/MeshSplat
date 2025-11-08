<h3 align="center"><strong>MeshSplat: Generalizable Sparse-View Surface Reconstruction via Gaussian Splatting</strong></h3>

<p align="center">
  <a href="https://github.com/HanzhiChang/">Hanzhi Chang*</a><sup>1</sup>,</span>
  <a href="https://ruijiezhu94.github.io/ruijiezhu/">Ruijie Zhu*</a><sup>1,2</sup>,</span>
  <a href="https://scholar.google.com.hk/citations?user=VbY0304AAAAJ&hl=zh-CN&oi=ao/">Wenjie Chang</a><sup>1</sup>,</span>
  <a href="https://mulinyu.github.io/">Mulin Yu</a><sup>2</sup>,</span>
  <br>
  <a href="https://rosetta-leong.github.io/">Yanzhe Liang</a><sup>1</sup>,</span>
  <a href="https://github.com/peoplelu/">Jiahao Lu</a><sup>1</sup>,</span>
  <a href="https://github.com/Charlie839242/">Zhuoyuan Li</a><sup>1</sup>,</span>
  <a href="https://staff.ustc.edu.cn/~tzzhang/">Tianzhu Zhang</a><sup>1</sup></span>
  <br>
  <sup>1</sup> USTC </span> 
  <sup>2</sup> Shanghai AI Lab </span> 
  <br>
  <b>AAAI 2026</b>
</p>

<div align="center">
  <a href='http://arxiv.org/abs/2508.17811'><img src='https://img.shields.io/badge/arXiv-2508.17811-b31b1b.svg'></a> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href='https://hanzhichang.github.io/meshsplat_web/'><img src='https://img.shields.io/badge/Project-Page-orange'></a> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <!-- <a href='https://hanzhichang.github.io/meshsplat_web/'><img src='https://img.shields.io/badge/YouTube-Demo-yellow'></a> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;  -->
  <a href='https://github.com/HanzhiChang/MeshSplat?tab=MIT-1-ov-file'><img src='https://img.shields.io/badge/License-MIT-green'></a> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href='https://github.com/HanzhiChang/MeshSplat'><img src="https://visitor-badge.laobi.icu/badge?page_id=ruijiezhu94.meshsplat"/></a>
  <br>
  <br>
</div>

<br>

<p align="center">
<img src="assets/pipeline.png" width="97%"/>
</p>

>   Overview of MeshSplat. Taken a pair of images as input, MeshSplat 
    begins with a multi-view backbone to extract feature maps for each view. 
    After that, we construct per-view cost volumes via the plane-sweeping method. 
    We use these cost volumes to generate coarse depth maps in order to get 3D 
    point clouds and apply our proposed Weighted Chamfer Distance Loss. Then 
    we feed cost volumes and feature maps into our gaussian prediction network, 
    which consist of a depth refinement network and a normal prediction network, 
    to obtain pixel-aligned 2DGS. Finally we can apply novel view synthesis and 
    reconstruct the scene mesh using these 2DGS.

> **TODO: The full code might be released in several months. Stay tuned!**

### 📜 Citation

If you find our work useful, please cite:

```bibtex
@article{chang2025meshsplat,
  title={MeshSplat: Generalizable Sparse-View Surface Reconstruction via Gaussian Splatting}, 
  author={Hanzhi Chang and Ruijie Zhu and Wenjie Chang and Mulin Yu and Yanzhe Liang and Jiahao Lu and Zhuoyuan Li and Tianzhu Zhang},
  journal={arXiv preprint arXiv:2508.17811},
  year={2025}
}
```

### 🤝 Acknowledgements
Our code is based on [MVSplat](https://github.com/donydchen/mvsplat) and [2DGS](https://github.com/hbb1/2d-gaussian-splatting). We thank the authors for their excellent work!
