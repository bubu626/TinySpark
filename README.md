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




# <a href="./README_letter.md" style="text-decoration: none; border-bottom: none; color: #27ae60;">《给大语言模型初学者的一封信》</a>
</div>

* 此开源项目从 0 开始，对官方开源的DeepSeek-V3代码进行预训练、微调等，得到80M参数规模的小模型，支持增加/缩小参数规模。
* 本项目的模型代码选自官方开源的DeepSeek-V3项目，流程代码参考minimind项目，具备两个超人气项目的双重背书。
* 本项目发布时在一块4090和两块Tesla T4上都经过调试，支持单卡和多卡分布式训练、支持linux和window系统、支持wandb日志记录等。
* **本项目特色是对训练全流程，尤其是官方开源的DeepSeek-V3代码进行了逐行保姆级注释，适合学生和任何职业的初学者进行上手进行模型改造。**
* 本项目代码复杂度极低，核心代码是单个独立文件，剔除了一切复杂和冗余的底层依赖，项目结构也做到了最简单直白。
* 本项目旨在将作者以及贡献者对模型结构的理解进行整理、澄清和分享，将模型结构的理解门槛降为0，让任何人能够直接上手做模型结构的研究和实验。

> 注：本项目基于 Apache 2.0 协议开源，同时引用了deepseek-ai/DeepSeek-V3和jingyaogong/minimind两个项目的代码，已在具体代码片段中加以说明。

---
# 1 快速开始
## 1.1 拉取项目和数据集
* 如果你没有GPU，点击这里
* 如果你没有linux机器，点击这里
* 如果你需要安装linux环境或者和GPU驱动等，点击这里
## 1.2 执行预训练

## 1.3 执行SFT微调

## 1.4 模型问答

## 1.5 如何进行模型创新

# 2 DeepSeek-V3源码特性解读
## 2.1 MLA的实现
## 2.2 naive和absorb的区别
## 2.3 kv_cache如何工作
## 2.4 RoPE在V3中的实现
## 2.5 MoE工作原理
## 2.6 多GPU分片原理

# 3 引用

如果 `TinySpark` 对您的研究或工作有所帮助，欢迎引用：

```bibtex
@misc{TinySpark,
  title = {TinySpark: Tiny spark},
  author = {bubu626},
  year = {2026},
  url = {https://github.com/bubu626/TinySpark},
  note = {GitHub repository, accessed 2026}
}
```

# ⚖️ 开源协议

本项目采用 [Apache License 2.0](LICENSE) 开源协议。
