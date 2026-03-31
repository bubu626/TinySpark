<div align="center">

![logo](./images/logo.png)

</div>

<div align="center">

![visitors](https://visitor-badge.laobi.icu/badge?page_id=bubu626/TinySpark)
[![GitHub Repo stars](https://img.shields.io/github/stars/bubu626/TinySpark?style=social)](https://github.com/bubu626/TinySpark/stargazers)
[![GitHub Code License](https://img.shields.io/github/license/bubu626/TinySpark)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/bubu626/TinySpark)](https://github.com/bubu626/TinySpark/commits/master)
[![GitHub pull request](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/bubu626/TinySpark/pulls)

<br><br>

<div style="text-align: center; margin: 25px 0;">
  <a href="./README_letter.md" 
     style="font-size: 2.5em; font-weight: bold; color: #27ae60; text-decoration: none; border-bottom: none !important;">
    《给大语言模型初学者的一封信》
  </a>
</div>

<br><br>
<br><br>




# <a href="./README_letter.md" style="text-decoration: none; border-bottom: none; color: #27ae60;">《给大语言模型初学者的一封信》</a>




<br><br>

* 此开源项目从 0 开始，对官方开源的DeepSeek-V3代码进行预训练、微调等，得到80M参数规模的小模型，支持增加/缩小参数规模。
* 本项目的模型选取官方开源的DeepSeek-V3代码，流程代码参考minimind项目，具备两个超人气项目的双重背书。
* 本项目发布时在一块4090和两块Tesla T4上都经过调试，支持单卡和多卡分布式训练、支持wandb日志记录等，支持本地-远程debug并提供全链路的模型调优支持。
* 本项目特色是对训练全流程，尤其是官方开源的DeepSeek-V3代码进行了逐行保姆级注释，适合学生和任何职业的初学者进行上手。
* 本项目代码复杂度极低，核心代码是单个独立文件，剔除了一切复杂和冗余的底层依赖，项目结构也做到了最简单直白。
* 本项目旨在将作者以及贡献者对模型结构的理解进行整理、澄清和分享，将模型结构的理解门槛降为0，让任何人能够直接上手做模型结构的研究和实验。

> 注：本项目基于 Apache 2.0 协议开源，同时引用了deepseek-ai/DeepSeek-V3和jingyaogong/minimind两个项目的代码，已在具体代码片段中加以说明。

---

# 🎓 引用

如果 `MiniMind` 对您的研究或工作有所帮助，欢迎引用：

```bibtex
@misc{minimind,
  title = {TinySpark: Tiny spark},
  author = {bubu626},
  year = {2026},
  url = {https://github.com/bubu626/TinySpark},
  note = {GitHub repository, accessed 2026}
}
```

# ⚖️ 开源协议

本项目采用 [Apache License 2.0](LICENSE) 开源协议。
