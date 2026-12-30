# CLIP 域遗忘

在 Office-Home、Mini-DomainNet 和 PACS 上联合遗忘 1 至 3 个域。三种方法共用采样和评测流程。

| 方法 | 默认训练 | 核心实现 |
|---|---|---|
| [ADU](https://arxiv.org/pdf/2510.08132v1#page=7) | [50 轮 SGD](config/adu/train.yaml) | [视觉提示](method/adu/model.py)、[预测熵与 MMD](method/adu/training.py) |
| [OVDU](https://arxiv.org/pdf/2609.31356v2#page=14) | [10 轮 AdamW](config/ovdu/train.yaml) | [Fisher 掩码](method/ovdu/fisher.py) 与 [TMS](method/ovdu/tms.py) |
| [LUR](https://arxiv.org/abs/2503.06339)（表中 baseline） | [5 轮 AdamW](config/lur/train.yaml) | [余弦交叉熵与完整二阶梯度](method/lur/grad.py) |

## 环境与数据

实验使用 Python 3.12、PyTorch 2.7.1 和 torchvision 0.22.1。先安装匹配 CUDA 的 PyTorch 和 torchvision，再运行 `python -m pip install -r requirements.txt`。ADU 需要支持 FP16 的 CUDA 设备。

将 [CLIP ViT-B/16 权重](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) 放到 `pretrain/clip-ViT-B-16/ViT-B-16.pt`，或用 `--weights` 指定路径。

| 数据集 | 可选域 | 数据准备 |
|---|---|---|
| `officehome` | art, clipart, product, real_world | [OfficeHome.zip](https://huggingface.co/huangyuyang11/officehome/resolve/main/OfficeHomeDataset_10072016.zip) |
| `pacs` | art_painting, cartoon, photo, sketch | [PACS Parquet](https://huggingface.co/datasets/flwrlabs/pacs) |
| `mini_domainnet` | clipart, painting, real, sketch | 将 [DomainNet 图片](https://ai.bu.edu/M3SDA/) 和 [splits_mini](https://github.com/Sumanth181099/ovdu/tree/a720f898740b877ce44bcac4c17a4e20c9524fee/OVDU/dataloaders/splits_mini) 放入 `datasets/mini_domainnet/` |

```bash
python -m data.officehome data/OfficeHome.zip --out datasets/officehome
python -m data.pacs data/train-00000-of-00001.parquet --out datasets/pacs
```

## 训练与汇总

[默认配置](config/global.yaml) 使用种子 42，每域每个已见类抽 8 张图。四档类别比例 `0.25 0.5 0.75 1.0` 各自从预训练权重开始。可用 `--config` 覆盖训练参数，用 `--test-config` 覆盖[评测配置](config/test.yaml)。

```bash
# Office-Home，遗忘 art，运行四档类别比例
python main.py --method lur --dataset officehome --data datasets/officehome --forget art

# PACS，联合遗忘两个域，只跑 50% 的类别
python main.py --method ovdu --dataset pacs --data datasets/pacs --forget photo sketch --class-fraction 0.5

# 逐组合导出，或按遗忘域数量汇总
python summarize.py outputs > by_combination.csv
python summarize.py outputs --by-size > summary.csv
```

默认保存预测和 `metrics.json`。加 `--save-model` 保存权重，复测时指定 `--model`、`--evaluation` 和 `--data`。运行测试用 `python -m unittest discover -s tests`。

## 指标

**评测覆盖全部图片，包括训练图片。** [评测代码](method/evaluation.py) 分别合并遗忘侧和保留侧的图片，计算准确率 F ↓ 和 R ↑（%）。HM ↑ 为遗忘错误率 `100 − F` 与 R 的调和平均，分母为零时取 0。

[汇总脚本](summarize.py) 先算每个域组合的 HM，再分别等权平均 F、R、HM。完整的单域、双域和三域分组各有 4、6、4 个组合，未跑齐时请核对 `tasks`。遍历三个数据集和四档类别比例时，每种方法共 168 组实验。
