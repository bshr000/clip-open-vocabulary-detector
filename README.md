# 基于 CLIP 语义对齐的开放词汇目标检测原型

一个面向工程展示与简历项目的开放词汇目标检测 MVP。项目采用“预训练检测器生成候选框 + CLIP 进行区域-文本语义匹配”的两阶段思路，在不引入复杂训练流程的前提下，实现文本驱动的目标检测推理、可视化导出与批量处理能力。

## 项目简介

传统目标检测模型通常依赖固定类别集合，分类头在训练完成后无法灵活支持新类别。为了解决这一限制，本项目基于 CLIP 的图文对齐能力，实现了一个简化版开放词汇目标检测原型：

- 使用预训练目标检测器生成候选框
- 对候选框区域进行裁剪并提取图像特征
- 使用 CLIP 文本编码器为用户输入类别构造文本原型
- 通过 region-text similarity 完成文本驱动分类
- 输出检测框、类别、得分，并保存可视化图像与 JSON 结果

该项目的目标构建一个：

- 结构清晰的 PyTorch 工程原型
- 可快速跑通的开放词汇检测 demo
- 便于展示和讲解的视觉语言项目

## 方法概述

本项目采用两阶段推理框架：

1. 候选框生成
   使用 `torchvision` 提供的预训练 `Faster R-CNN` 获取候选目标区域。

2. 区域语义分类
   对每个 proposal 进行裁剪，并使用 `open_clip` 提取图像区域特征；同时将用户输入的类别名称通过 prompt 模板编码为文本特征。

3. 相似度匹配
   计算区域特征与文本特征之间的相似度，用语义匹配替代传统固定分类头。

4. 后处理
   将 proposal score 与 CLIP 分类得分进行融合，并使用按类别 NMS 输出最终结果。

## 系统流程

```text
输入图像
  -> Proposal Detector（Faster R-CNN）
  -> 候选框 proposals
  -> 区域裁剪
  -> CLIP 图像编码
  -> CLIP 文本编码
  -> 相似度计算
  -> 分数融合
  -> Class-aware NMS
  -> 可视化结果 / JSON 导出
```

## 项目特点
- 基于 CLIP 图文对齐思想，实现文本驱动分类


## 项目结构

```text
CLIP-Det/
├── clip_ovd/
│   ├── configs/
│   │   └── default.yaml
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── base.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── detector.py
│   │   ├── clip_encoder.py
│   │   ├── classifier.py
│   │   └── ovd_pipeline.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── box_ops.py
│   │   ├── image_ops.py
│   │   ├── io.py
│   │   └── visualize.py
│   ├── __init__.py
│   └── runner.py
├── demo_images/
├── outputs/
├── scripts/
│   ├── infer_folder.py
│   └── infer_image.py
├── main.py
├── requirements.txt
└── README.md
```

## 核心模块说明

- `clip_ovd/models/detector.py`
  负责加载预训练 `Faster R-CNN`，仅用于生成 proposals，不使用原始类别预测结果。

- `clip_ovd/models/clip_encoder.py`
  封装 `open_clip`，负责图像区域编码与文本 prompt 编码。

- `clip_ovd/models/classifier.py`
  负责构建文本原型，并基于相似度完成类别匹配。

- `clip_ovd/models/ovd_pipeline.py`
  项目主推理流程，串联 proposal 生成、区域裁剪、CLIP 编码、分数融合与 NMS。

- `clip_ovd/utils/visualize.py`
  用于绘制检测框、类别名与得分，并保存可视化结果。

- `clip_ovd/runner.py`
  提供单图推理与文件夹批量推理的统一封装。

## 环境依赖

推荐使用 `Python 3.10+`。

安装依赖：

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 单张图像推理

```bash
python scripts/infer_image.py --image demo_images/street.jpg --classes "person,car,bus,bicycle,dog"
```

统一入口：

```bash
python main.py --mode image --image demo_images/street.jpg --classes "person,car,bus,bicycle,dog"
```

### 2. 文件夹批量推理

```bash
python scripts/infer_folder.py --image-dir demo_images --classes "person,car,bus,bicycle,dog"
```

或：

```bash
python main.py --mode folder --image-dir demo_images --classes "person,car,bus,bicycle,dog"
```

### 3. 自定义 prompt 模板

```bash
python scripts/infer_image.py --image demo_images/street.jpg --classes "person,car,bus" --prompt-template "a cropped photo of a {}"
```

## 输出结果

推理完成后，项目会在 `outputs/` 下保存：

- 可视化检测图
- 每张图像对应的 JSON 结果
- 批量推理时的汇总结果

JSON 结果示例：

```json
{
  "image_path": "demo_images/street.jpg",
  "image_name": "street.jpg",
  "class_names": ["person", "car", "bus"],
  "prompts": [
    "a photo of a person",
    "a photo of a car",
    "a photo of a bus"
  ],
  "device": "cuda",
  "detections": [
    {
      "bbox": [45, 31, 210, 350],
      "label": "person",
      "label_index": 0,
      "proposal_score": 0.93,
      "clip_score": 0.81,
      "score": 0.85
    }
  ]
}
```

## 配置说明

项目默认配置位于 `clip_ovd/configs/default.yaml`。

主要配置项包括：

- `runtime.device`：运行设备，可选 `auto`、`cpu`、`cuda`
- `runtime.output_dir`：输出目录
- `detector.proposal_score_thresh`：proposal 过滤阈值
- `detector.max_proposals`：每张图保留的最大 proposal 数
- `clip.model_name`：CLIP backbone 名称
- `clip.pretrained`：预训练权重来源
- `clip.prompt_template`：类别 prompt 模板
- `postprocess.score_combine_alpha`：proposal score 与 CLIP score 融合权重
- `postprocess.final_score_thresh`：最终分数阈值
- `postprocess.nms_iou_thresh`：NMS IoU 阈值

## 当前版本的简化点


- 只实现推理型原型，不包含训练流程
- 使用预训练检测器直接生成候选框
- 使用 CLIP 相似度替代闭集分类头
- 暂不引入 COCO/VOC 完整评估流程




## 项目描述


> 基于 PyTorch 实现了一个 CLIP 语义对齐的开放词汇目标检测原型，采用预训练 Faster R-CNN 生成候选框，并结合 CLIP region-text similarity 完成文本驱动分类，支持自定义类别输入、结果可视化导出与批量推理。

> 实现了一个开放词汇目标检测工程原型，结合预训练 proposal detector 与 CLIP 图文对齐能力，实现文本驱动的目标检测推理与可视化展示。


## 注意事项
- 第一次运行时，可能会自动下载 `Faster R-CNN` 和 `CLIP` 的预训练权重
- 推理速度与显卡、图片尺寸、proposal 数量有关
- 当前版本定位为工程原型，精度与鲁棒性不等同于完整研究级 open-vocabulary detector
