# Jeveration-RefSeg

给定一张照片和一句英文指代表达，例如 `the person on the left`，模型并行预测 128 个离散 token，用 Jeveration 512 解码器生成黑底白色前景的二值掩码。

[下载魔搭权重](https://modelscope.cn/models/PeiDeyu/Jeveration-RefSeg) · [上游 Jeveration](https://github.com/Carol-lyh/Jeveration)

## 权重说明

`best.pt` 来自有效 batch 16 的第 30,000 次参数更新，按固定验证子集的 mIoU 选取。它包含 374,419,456 个 FP32 参数，覆盖 Qwen3.5-4B 后 16 层的 Jeveration LoRA、ImageHead 最后两个 Transformer 块，以及两个 token 分类层。基础模型和冻结模块需另外下载，代码仓库的下载脚本已固定版本。

| 属性 | 值 |
| --- | --- |
| 文件大小 | 1,497,734,093 字节 |
| SHA-256 | `82d4a3c159c0c3e8c822c0f7cdf21dccd8f7b9b9c156bf4c62805414679ae405` |
| PyTorch 检查点字段 | `step`、`image_size`、`trainable` |
| 输入 | RGB 图片和英文指代表达 |
| 输出 | 512 × 512 二值 PNG |

## 快速使用

在配有支持 BF16 的 NVIDIA GPU 的 Linux 环境中，使用 Python 3.12。命令中的 `photo.jpg` 替换为自己的图片。

```bash
git clone https://github.com/yugwl/Jeveration-RefSeg.git
cd Jeveration-RefSeg
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash setup_sources.sh
export PYTHONPATH="$PWD/tatitok:$PWD/upstream"
python download_weights.py
python predict.py --image photo.jpg --text "the person on the left" --output mask.png
```

如果已下载魔搭的 `best.pt`，可将它放在 `weights/refseg/best.pt`。下载脚本会验证已有文件。基础权重来自 Qwen3.5-4B、Jeveration、TA-TiTok 和 CLIP，具体版本见 [权重清单](weights_manifest_full.txt)。

## 评测

训练使用 RefCLEF、RefCOCO、RefCOCO+ 和 RefCOCOg，去重并排除留出的图像后共 360,667 条表达。RefCOCO 和 RefCOCO+ 采用 UNC 划分，RefCOCOg 采用 UMD 划分。验证子集由各数据集随机抽取的 128 条表达构成，固定种子 42。

下表按官方测试划分的全部 30,969 条表达评估。将 GT 用最近邻缩放到 512 × 512，预测侧将解码 RGB 截断至 [0, 1]，按通道取均值后以 0.5 为阈值。mIoU 是逐表达 IoU 的均值，cIoU 是累计交集除以累计并集。最后一行对五个拆分等权平均。

| 测试集 | 表达数 | mIoU | cIoU |
| --- | ---: | ---: | ---: |
| RefCOCO testA | 5,657 | 63.81% | 66.30% |
| RefCOCO testB | 5,095 | 55.45% | 57.57% |
| RefCOCO+ testA | 5,726 | 54.79% | 56.72% |
| RefCOCO+ testB | 4,889 | 37.62% | 40.17% |
| RefCOCOg test | 9,602 | 50.15% | 52.00% |
| 五个拆分平均 | 30,969 | **52.36%** | **54.55%** |

评测采用固定的 512 × 512 网格。与原图尺寸评测比较时需考虑分辨率差异。模型可能输出空掩码，RefCOCO+ testB 上有 948 条空预测。逐拆分原始指标见 [metrics.json](metrics.json)。

## 复现训练与评测

运行以下命令前，请完成上面的环境安装和基础权重下载。在新终端中重新激活虚拟环境并设置 `PYTHONPATH`。使用支持 BF16 的 NVIDIA GPU，实验使用 RTX 6000 Ada 48 GB。下载脚本从 Hugging Face 获取固定版本的基础权重，从魔搭获取微调权重，默认需要约 20 GB 权重空间。

将四个数据集的 REFER 标注、图片和 STAMP 的表达清单放入以下目录。只使用可信来源的 pickle 标注。标注索引会记录图像的绝对路径，移动图像目录后请重新生成索引。

```text
data/
  archives/json_refcoco.zip
  refer_seg/
    refcoco/       instances.json  refs(unc).p
    refcoco+/      instances.json  refs(unc).p
    refcocog/      instances.json  refs(umd).p
    refclef/       instances.json  refs(unc).p
    images/
      coco_2014/train2014/
      saiapr_tc-12/<分组>/images/
```

压缩包的根目录应有四个文件，文件名为 `{refcoco,refcoco+,refcocog,refclef}_formatted_all_sentences_doubled_mp.json`。准备脚本核对 STAMP 表达数量，从 REFER 提取原始表达及掩码，跨数据集排除验证和测试图像，去重后训练集含 41,190 张图。

```bash
python prepare_stamp_finetune.py --data data --out data/splits
python eval_stamp_refseg.py --manifest data/splits/refcoco_eval.jsonl \
  --checkpoint weights/refseg/best.pt --out results/test_step30000 --batch 4
```

### 单卡训练

每次前向处理 2 条表达，累积 8 次梯度。训练标签由 GT 掩码最近邻缩放到 256 × 256 后经冻结的 TA-TiTok 编码得到。训练使用 128 个位置的平均交叉熵。基础学习率为 LoRA 1e-5、图像头 5e-5。第一轮预热 100 步后余弦衰减至峰值的 10%。第二轮从第一轮末的完整状态继续，沿用衰减后的学习率。以下命令复现两个阶段，发布的 best.pt 对应第二阶段中选中的权重。

```bash
common=(--train-manifest data/splits/train.jsonl --ref-eval-manifest data/splits/refcoco_eval.jsonl
  --microbatch 2 --accum 8 --workers 4 --image-size 512 --seed 42
  --eval-size 128 --eval-batch 2 --eval-every 1000 --save-every 500 --log-every 10)
python train_refseg.py "${common[@]}" --epochs 1 --out results/epoch1 --first-save-step 10
python train_refseg.py "${common[@]}" --epochs 2 --out results/epoch2 \
  --continue-from results/epoch1/last.pt --first-save-step 22551 --eval-before --val-loss
```

`last.pt` 包含优化器和调度器状态，用于续训。发布的 `best.pt` 用于推理与评测。用新训练的权重评测时，传入相应的 `--checkpoint` 并指定独立的输出目录。

## 依赖与致谢

[上游 Jeveration](https://github.com/Carol-lyh/Jeveration) 和 [1d-tokenizer](https://github.com/bytedance/1d-tokenizer) 的源码由 [setup_sources.sh](setup_sources.sh) 获取。基础权重分别来自 [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration)、[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)、[TA-TiTok](https://huggingface.co/turkeyju/tokenizer_tatitok_bl128_vq) 和 [CLIP](https://huggingface.co/timm/vit_large_patch14_clip_336.openai)。各依赖、权重和数据集遵循原发布方的许可条款。
