# 焊缝缺陷检测统一测评报告

2026-06-22 00:22:52 by DY

## 1. 测评设置

- 测试图像：74 张，标注框：209 个。
- 类别：Bad Weld 67 个，Good Weld 76 个，Defect 66 个。
- AP：IoU 0.50:0.95，101 点插值；Precision/Recall/F1：IoU 0.50、confidence 0.25。
- YOLO NMS IoU：0.70，max_det：300；推理精度：FP16/AMP。
- 960 系列按 960 测试，其余 YOLO 按 640；Faster R-CNN 使用自身 800 像素短边变换。
- 速度为 3 次完整推理的中位数，模型加载和预热不计入。
- 峰值显存是当前推理批次的 CUDA 峰值分配量（YOLO batch=16，Faster R-CNN batch=4），不能视为单图模型显存直接横比。

## 2. 总体结果

| 排名 | 方法 | P | R | F1 | mAP50 | mAP50-95 | 延迟 ms/图 | FPS | 参数量 M | 峰值显存 MB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | YOLOv8m + TTA | 0.5308 | 0.6603 | 0.5885 | 0.5750 | 0.3465 | 7.37 | 135.8 | 25.84 | 2358 |
| 2 | YOLOv8m | 0.5819 | 0.6459 | 0.6122 | 0.5541 | 0.3339 | 5.39 | 185.6 | 25.84 | 2312 |
| 3 | YOLOv10m | 0.6184 | 0.6124 | 0.6154 | 0.5587 | 0.3226 | 5.33 | 187.7 | 15.31 | 2358 |
| 4 | YOLO11m | 0.5477 | 0.6316 | 0.5867 | 0.5603 | 0.3215 | 5.68 | 176.0 | 20.03 | 3051 |
| 5 | YOLOv8n | 0.4909 | 0.6459 | 0.5579 | 0.5491 | 0.3194 | 4.38 | 228.2 | 3.01 | 760 |
| 6 | YOLOv8m-CBAM + 960 | 0.5872 | 0.6603 | 0.6216 | 0.5629 | 0.3189 | 9.59 | 104.3 | 26.51 | 5175 |
| 7 | YOLOv8m-P2 + 960 | 0.5887 | 0.6507 | 0.6182 | 0.5427 | 0.3044 | 10.94 | 91.4 | 25.04 | 8758 |
| 8 | YOLOv8m + 960 | 0.5055 | 0.6603 | 0.5726 | 0.5385 | 0.3029 | 9.29 | 107.7 | 25.84 | 5174 |
| 9 | YOLO12m | 0.5059 | 0.6172 | 0.5560 | 0.5095 | 0.3006 | 6.20 | 161.3 | 20.11 | 3060 |
| 10 | YOLO26m | 0.5849 | 0.5933 | 0.5891 | 0.5360 | 0.2913 | 5.29 | 188.9 | 20.35 | 3061 |
| 11 | YOLOv9m | 0.4502 | 0.6268 | 0.5240 | 0.5224 | 0.2867 | 5.73 | 174.7 | 20.02 | 2811 |
| 12 | Faster R-CNN R50-FPN | 0.4585 | 0.6077 | 0.5226 | 0.5195 | 0.2795 | 8.70 | 115.0 | 41.36 | 1217 |
| 13 | YOLOv8m + Strong Aug | 0.5660 | 0.6364 | 0.5991 | 0.5502 | 0.2578 | 5.49 | 182.1 | 25.84 | 2356 |

**总体精度最高：YOLOv8m + TTA，mAP50-95=0.3465。**
**端到端最快：YOLOv8n，4.38 ms/图。**
固定 confidence=0.25 下 F1 最高的是 **YOLOv8m-CBAM + 960**；AP 按完整置信度排序积分，两类指标用途不同。

![总体 mAP](figures/overall_map.png)

![精度速度权衡](figures/accuracy_speed_tradeoff.png)

## 3. 分类别结果

| 方法 | Bad Weld | Good Weld | Defect |
|---|---:|---:|---:|
| YOLOv8n | 0.3718 | 0.3800 | 0.2065 |
| YOLOv8m | 0.3887 | 0.4149 | 0.1982 |
| YOLOv8m + 960 | 0.3852 | 0.3750 | 0.1484 |
| YOLOv8m-CBAM + 960 | 0.3900 | 0.3828 | 0.1841 |
| YOLOv8m-P2 + 960 | 0.3813 | 0.3852 | 0.1467 |
| YOLOv8m + Strong Aug | 0.3095 | 0.3033 | 0.1608 |
| YOLOv8m + TTA | 0.4091 | 0.4056 | 0.2248 |
| YOLOv9m | 0.3415 | 0.3704 | 0.1481 |
| YOLOv10m | 0.4158 | 0.3684 | 0.1838 |
| YOLO11m | 0.3627 | 0.4136 | 0.1883 |
| YOLO12m | 0.3368 | 0.3835 | 0.1816 |
| YOLO26m | 0.3533 | 0.3718 | 0.1488 |
| Faster R-CNN R50-FPN | 0.3617 | 0.3380 | 0.1387 |

- Bad Weld 最优：**YOLOv10m**，mAP50-95=0.4158。
- Good Weld 最优：**YOLOv8m**，mAP50-95=0.4149。
- Defect 最优：**YOLOv8m + TTA**，mAP50-95=0.2248。

![分类别 mAP](figures/per_class_map.png)

## 4. 模型架构

| 方法 | 核心架构 | 层数 | 检测头 | 参数量 M | 测试尺寸 |
|---|---|---:|---|---:|---:|
| YOLOv8n | C2f 主干 + SPPF + PAN-FPN，anchor-free P3/P4/P5 三尺度检测头。 | 23 | Detect | 3.01 | 640 |
| YOLOv8m | 中型 C2f 主干 + SPPF + PAN-FPN，anchor-free P3/P4/P5 三尺度检测头。 | 23 | Detect | 25.84 | 640 |
| YOLOv8m + 960 | YOLOv8m C2f-SPPF-PAN，在 960 像素输入下训练和测试。 | 23 | Detect | 25.84 | 960 |
| YOLOv8m-CBAM + 960 | YOLOv8m，在颈部 P3/P4/P5 融合特征后加入 CBAM 通道-空间注意力。 | 27 | Detect | 26.51 | 960 |
| YOLOv8m-P2 + 960 | YOLOv8m，增加高分辨率 P2 分支，采用 P2/P3/P4/P5 四尺度检测头。 | 29 | Detect | 25.04 | 960 |
| YOLOv8m + Strong Aug | 标准 YOLOv8m 图结构，训练时加强几何扰动并加入 MixUp。 | 23 | Detect | 25.84 | 640 |
| YOLOv8m + TTA | YOLOv8m 基线，推理时执行多尺度与翻转增强并融合预测。 | 23 | Detect | 25.84 | 640 |
| YOLOv9m | RepNCSPELAN4/SPPELAN 特征提取器 + PAN 特征融合 + Detect 检测头。 | 23 | Detect | 20.02 | 640 |
| YOLOv10m | C2f/C2fCIB 主干、SCDown、SPPF、PSA 与端到端 v10Detect 检测头。 | 24 | v10Detect | 15.31 | 640 |
| YOLO11m | C3k2 主干、SPPF、C2PSA 注意力、PAN 特征融合与 Detect 检测头。 | 24 | Detect | 20.03 | 640 |
| YOLO12m | C3k2 主干 + A2C2f 区域注意力模块 + 多尺度 Detect 检测头。 | 22 | Detect | 20.11 | 640 |
| YOLO26m | 更新的中型 C3k2-SPPF-C2PSA 图结构 + PAN 特征融合 + Detect 检测头。 | 24 | Detect | 20.35 | 640 |
| Faster R-CNN R50-FPN | ResNet50-FPN 两阶段检测器：RPN 候选框、RoIAlign 与 Fast R-CNN 分类回归头。 | - | FastRCNNPredictor | 41.36 | 800 |

## 5. 训练超参数

| 方法 | Epochs | Batch | Train imgsz | Optimizer | LR | LRF | Weight decay | 增强 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| YOLOv8n | 400 | 64 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLOv8m | 400 | 64 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLOv8m + 960 | 400 | 16 | 960 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLOv8m-CBAM + 960 | 400 | 16 | 960 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLOv8m-P2 + 960 | 400 | 32 | 960 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLOv8m + Strong Aug | 400 | 64 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | degrees=10, shear=2, mixup=0.1, mosaic=1 |
| YOLOv8m + TTA | 400 | 64 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | 基线训练；多尺度/翻转 TTA 推理 |
| YOLOv9m | 400 | 64 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLOv10m | 400 | 48 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLO11m | 400 | 64 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLO12m | 400 | 48 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| YOLO26m | 400 | 64 | 640 | AdamW | 0.001 | 0.01 | 0.0005 | HSV, translate=0.1, scale=0.5, mosaic=1.0 |
| Faster R-CNN R50-FPN | 400 | 24 | 800 | sgd | 0.005 | - | 0.0005 | 水平翻转、亮度/对比度扰动 |

## 6. 对比分析

- **YOLOv8n vs YOLOv8m**：缩小模型规模后 mAP50-95 下降 1.45 个百分点。
- **YOLOv8m + 960 vs YOLOv8m**：提高输入分辨率后 mAP50-95 下降 3.10 个百分点。
- **YOLOv8m-CBAM + 960 vs YOLOv8m**：CBAM 注意力与 960 分辨率后 mAP50-95 下降 1.50 个百分点。
- **YOLOv8m-P2 + 960 vs YOLOv8m**：P2 高分辨率检测头与 960 分辨率后 mAP50-95 下降 2.95 个百分点。
- **YOLOv8m + Strong Aug vs YOLOv8m**：强数据增强后 mAP50-95 下降 7.61 个百分点。
- **YOLOv8m + TTA vs YOLOv8m**：测试时增强后 mAP50-95 提升 1.26 个百分点。
- **轻量化效率**：YOLOv8n 参数量仅为基线的 1/8.6，速度快 1.23 倍，而 mAP50-95 仅低 1.45 个百分点。
- **分辨率效应**：更高分辨率没有转化为收益，可能增加了纹理噪声和定位难度。
- **实验控制**：640 基线训练 batch=64；标准、CBAM、P2 三个 960 版本分别为 16/16/32，因此这些结果不是纯分辨率单变量实验。
- **CBAM**：相对同为 960 的标准 v8m 变化 +1.60 个百分点；CBAM 对融合特征的通道和空间重标定有效。
- **固定阈值表现**：CBAM-960 的 F1=0.6216 为最高，但按完整置信度曲线积分的 mAP50-95 并非最高，两者不矛盾。
- **P2**：Defect 类相对标准 v8m-960 变化 -0.17 个百分点；P2 同时放大背景纹理，四尺度头也增加了优化负担。 同推理 batch 下峰值显存是标准 960 的 1.69 倍。
- **强增强**：mAP50 仅变化 -0.39 个百分点，但 mAP50-95 变化 -7.61 个百分点；说明粗粒度检出能力基本保留，严格 IoU 下的定位质量明显下降，几何扰动和 MixUp 强度可能与实际图像不匹配。
- **TTA**：mAP50-95 变化 +1.26 个百分点，推理耗时为基线的 1.37 倍；固定阈值下 Recall 从 0.6459 升至 0.6603，但 Precision 降低，适合离线精度优先场景。
- **代际比较**：9/10/11/12/26 的 m 模型中，YOLOv10m 最优，mAP50-95=0.3226，参数量=15.31M，Bad Weld mAP50-95=0.4158。不同代际的特征块、注意力和检测头不会自动保证在当前任务上单调提升。
- **两阶段检测**：Faster R-CNN 相对 YOLOv8m 变化 -5.45 个百分点。RPN/RoIAlign 对候选区域建模更细，但主干更重、推理链路更长，在本次结果中没有形成精度优势。

## 7. 结论

1. 离线精度优先推荐 **YOLOv8m + TTA**，它取得最高 mAP50-95。
2. 单次推理的精度与速度平衡推荐 **YOLOv8m**。
3. 资源受限或实时部署推荐 **YOLOv8n**，本次速度最快。
4. 新代际 m 模型中推荐 **YOLOv10m**，尤其适合优先关注 Bad Weld 的场景。
5. Defect 仍是最难类别，应按分类别 mAP 选型，并继续针对定位质量优化。
6. 部署前应在目标硬件上重新测量延迟与显存；本报告数值来自当前统一测试进程。

## 8. 输出文件

- 汇总指标：[summary.csv](summary.csv)
- 分类别指标：[per_class_metrics.csv](per_class_metrics.csv)
- 完整结果：[benchmark_results.json](benchmark_results.json)
- 总体图：[figures/overall_map.png](figures/overall_map.png)
- 分类别图：[figures/per_class_map.png](figures/per_class_map.png)
- 精度速度图：[figures/accuracy_speed_tradeoff.png](figures/accuracy_speed_tradeoff.png)
- Precision/Recall 图：[figures/precision_recall.png](figures/precision_recall.png)

### 可视化索引

- [YOLOv8n](visualizations/yolov8n/contact_sheet.jpg)
- [YOLOv8m](visualizations/yolov8m/contact_sheet.jpg)
- [YOLOv8m + 960](visualizations/yolov8m_960/contact_sheet.jpg)
- [YOLOv8m-CBAM + 960](visualizations/yolov8m_cbam_960/contact_sheet.jpg)
- [YOLOv8m-P2 + 960](visualizations/yolov8m_p2_960/contact_sheet.jpg)
- [YOLOv8m + Strong Aug](visualizations/yolov8m_strong_aug/contact_sheet.jpg)
- [YOLOv8m + TTA](visualizations/yolov8m_tta/contact_sheet.jpg)
- [YOLOv9m](visualizations/yolov9m/contact_sheet.jpg)
- [YOLOv10m](visualizations/yolov10m/contact_sheet.jpg)
- [YOLO11m](visualizations/yolo11m/contact_sheet.jpg)
- [YOLO12m](visualizations/yolo12m/contact_sheet.jpg)
- [YOLO26m](visualizations/yolo26m/contact_sheet.jpg)
- [Faster R-CNN R50-FPN](visualizations/faster_rcnn_r50_fpn/contact_sheet.jpg)
