# Office-Home、Mini-DomainNet 与 PACS 域遗忘实验

运行 [ADU](https://arxiv.org/pdf/2510.08132v1#page=7)、[OVDU](https://arxiv.org/pdf/2609.31356v2#page=14) 和 [LUR](https://arxiv.org/abs/2503.06339)。三种方法默认从 OpenAI CLIP ViT-B/16 开始，可以在同一次训练中联合遗忘 1 至 3 个域，保留其余域。

## 训练和评测范围

每个域的全部图片都进入采样池，按域分成遗忘集与保留集。类别比例和 shots 只控制训练采样。训练结束和单独复测时，程序都会评测全部域、全部类别的每张图片一次，包含训练图片、已见类中未抽中的图片和未见类图片。全图指标不能解释为独立测试集上的泛化表现。

在仓库根目录运行。已有服务器环境先执行 `source env.sh`。新环境按下文准备。

```bash
# 默认在训练结束后直接测试，只保存实验记录和预测
python main.py --method adu --forget art --device cuda:0
python main.py --method ovdu --forget art --device cuda:1
python main.py --method lur --forget art --device cuda:0

# 每种方法分别跑四次单域任务，每次用全部训练图，保留其余三个域
for domain in art clipart product real_world; do
  python main.py --method adu --forget "$domain" --shots all --gamma 1 --no-save-model --output runs/single
  python main.py --method ovdu --forget "$domain" --shots all --gamma 1 --no-save-model --output runs/single
done

# 同时遗忘 art 和 clipart，保留 product 和 real_world
python main.py --method ovdu --forget art clipart --seed 7 --gamma 1

# 两个方法使用同一组已见类和相同的训练图片
python main.py --method adu  --forget product --gamma 0.5 --shots 4 --output runs
python main.py --method ovdu --forget product --gamma 0.5 --shots 4 --no-save-model --output runs

# 四档类别比例分别从预训练模型开始，每域每个已见类抽 8 张，训练后评测全部图片
python main.py --dataset officehome --data datasets/officehome --method adu --forget art \
  --class-fraction 0.25 0.5 0.75 1.0 --shots 8 --seed 42 \
  --no-save-model --output runs/8shot-all/officehome

# 复测时把路径替换成实际的检查点文件，方法和训练参数从文件中读取
python main.py --model path/to/checkpoints_step_100.py --evaluation

# 按遗忘域组合汇总，无需模型文件
python summarize.py outputs > summary.csv
```

| 方法 | 训练配置 | 测试配置 | 默认设置 |
|---|---|---|---|
| ADU | [train.yaml](config/adu/train.yaml) | [test.yaml](config/adu/test.yaml) | 8-shot，四档类别比例，50 轮，固定文本模板 |
| OVDU | [train.yaml](config/ovdu/train.yaml) | [test.yaml](config/ovdu/test.yaml) | 8-shot，四档类别比例，10 轮，自动选择 Fisher 阈值 |
| LUR | [train.yaml](config/lur/train.yaml) | [test.yaml](config/lur/test.yaml) | 8-shot，四档类别比例，5 轮，余弦交叉熵，完整二阶梯度，AdamW 更新 ViT |

### 数据集和全量组合实验

| `--dataset` | 有序域名 | 类别数 | 全量训练图 | 对同一批图评测 |
|---|---|---:|---:|---:|
| `officehome`（默认） | art、clipart、product、real_world | 65 | 15,588 | 15,588 |
| `pacs` | art_painting、cartoon、photo、sketch | 7 | 9,991 | 9,991 |
| `mini_domainnet` | clipart、painting、real、sketch | 126 | 140,006 | 140,006 |

Office-Home 直接按域和类扫描图片，旧版 `train/val` 目录会合并读取。PACS 使用 [flwrlabs/pacs](https://huggingface.co/datasets/flwrlabs/pacs) 的完整原始行，忽略旧清单中的测试索引。Mini-DomainNet 使用 [DomainNet 清理版](https://ai.bu.edu/M3SDA/) 以及 [OVDU 的 splits_mini 文件](https://github.com/Sumanth181099/ovdu/tree/a720f898740b877ce44bcac4c17a4e20c9524fee/OVDU/dataloaders/splits_mini)。将四个域的图片目录和 `splits_mini/` 一起放在 `datasets/mini_domainnet/` 下。按域合并两份文件列表，用于确定完整的 126 类子集。不同路径的同内容图片保留原始记录。

```bash
python -m data.officehome data/OfficeHome.zip --out datasets/officehome
python -m data.pacs data/train-00000-of-00001.parquet --out datasets/pacs
python main.py --dataset pacs --data datasets/pacs --method adu --forget photo sketch
python main.py --dataset mini_domainnet --data datasets/mini_domainnet --method ovdu --forget clipart painting real
```

下面的代码对三个数据集各自遍历所有单域、双域和三域组合。每种方法分别训练 4、6、4 次，每次从相同的预训练权重独立开始。选择独立的输出目录以免混入旧结果。

```python
import itertools
import subprocess
import sys
from main import DATASETS

for dataset, adapter in DATASETS.items():
    for size in (1, 2, 3):
        for forget in itertools.combinations(adapter.domains, size):
            for method in ("adu", "ovdu"):
                subprocess.run([
                    sys.executable, "main.py", "--dataset", dataset, "--method", method,
                    "--data", f"datasets/{dataset}", "--output", f"runs/all42/{dataset}",
                    "--seed", "42", "--shots", "all", "--gamma", "1",
                    "--forget", *forget, "--no-save-model",
                ], check=True)
```

用 `python summarize.py runs/all42` 导出逐组合结果。加 `--by-size` 按数据集、方法、遗忘域数量和训练设置分组。完整结果中每种方法的 `tasks` 应分别为 4、6、4。对比方法时使用同一列定义和汇总顺序。

| 命令选项 | 单个组合的统计方式 | 分组结果 |
|---|---|---|
| `--by-size` 或 `--by-size --protocol ovdu` | 遗忘域和保留域分别对各域 Top-1 准确率等权平均，得到 F↓、R↑ | 按 [OVDU 附录 A.2](https://arxiv.org/pdf/2609.31356v2#page=15) 分别平均各组合的 F 和 R，再算 HM(100−平均 F, 平均 R) |
| `--by-size --protocol adu` | 按两侧的正确数与总样本数分别计算遗忘错误率 For↑ 和保留准确率 Mem↑ | 按 [ADU 公开实现](https://github.com/kodaikawamura/domain-unlearning/blob/50a43db7f37ea1c5902d850a2fd40a3c1dbc0691/train_loop.py#L282-L293) 先算每个组合的 H(For, Mem)，再分别平均 For、Mem、H |
| `--by-size --protocol mean-task` | 与默认的逐域等权口径一致 | 保留旧版先算各组合 HM 再平均的结果 |

三种口径都使用百分数。ADU 口径需要 `predictions.npz` 或 ADU 自带的样本加权统计。OVDU 表 1 使用每域每类 8 张训练图，即使 γ = 1 也是如此。[OVDU 原文](https://arxiv.org/pdf/2609.31356v2#page=8) 使用与支持集分开的评测图片。本项目的全图评测包含训练图片，比较论文结果时应注明这一差异。OVDU 附录 A.2 的多域实验按单域掩码平均大小选择联合掩码的前 k 个参数，本项目默认沿用联合阈值 0.3。

### 全局种子与遗忘域

[config/global.yaml](config/global.yaml) 中的 `seed: 42` 是三种方法共用的默认值。修改这一处即可更改全局默认值。单次训练也可以把下面的配置保存为 `joint.yaml`，例如运行 `python main.py --method adu --config joint.yaml`。

```yaml
seed: 7
forget: [art, clipart]
gamma: [1.0]
```

- 训练时按命令行 `--seed`、`--config`、方法的 `train.yaml`、全局默认值的顺序取第一个已设置的值。`seed` 统一控制 Python、NumPy、PyTorch、已见类选择、各域抽图和批次顺序。旧训练配置请把 `class_seed` 和 `--class-seed` 合并到 `seed` 和 `--seed`。复测旧权重时仍按原来的类别划分评估。
- 数据准备过程只整理图片，不再随机划分训练和测试样本。评测范围固定记录为 `evaluation_set: all`。复测早期权重同样使用全部图片，可能与原来的训练集或留出集评测结果不同。
- `dataset` 和 `forget` 可由命令行或训练配置指定。默认遗忘所选数据集的第一个域。仍支持单域写法 `forget: art`。多个域合并为一个遗忘集，域名不能重复，至少保留一个域。
- ADU 和 OVDU 默认使用 `shots: 8` 和 `gamma: [0.25, 0.5, 0.75, 1.0]`。Office-Home 各档分别训练 512、1,024、1,568、2,080 张，均评测 15,588 张。使用 `--shots all --gamma 1` 可训练全部图片。
- `--shots all` 使用每个域内已见类的全部训练图。指定整数时，每域每个已见类最多抽取该数量的图片。数据和种子相同时，改变遗忘域组合不会改变各域抽取的图片。
- `--gamma`（同 `--class-fraction`）控制训练可见的类别比例。传入 `--gamma 0.25 0.5 0.75 1` 时按 Python 的 `round(类别数 * gamma)` 取整。Office-Home 依次使用 16、32、49、65 个已见类，PACS 为 2、4、5、7 个，Mini-DomainNet 为 32、63、94、126 个。分类候选和评测图片始终覆盖全部类别。γ 等于 1 时未见类指标为空。
- 三种方法共用配对采样器。每步默认最多取 64 张遗忘图和 64 张保留图，短侧循环，尾批保留。ADU 使用整批，OVDU 和 LUR 按域标签拆分。LUR 在每侧分块计算梯度。Fisher 预计算只使用两侧各自的原始批次，每侧最多 10 批，随后恢复首轮的采样顺序。
- 所有 γ 和零样本基线共用完整的顺序评测清单。每个 γ 都从原始预训练模型独立训练，OVDU 复用相同全图清单上的零样本预测。训练和测试均采用 OpenCLIP 的 224 像素缩放、中心裁剪和归一化。相较于作者 ADU 的实现，这里取消了随机裁剪和水平翻转，并采用 OVDU 的配对采样。
- `--config` 可以只写需要覆盖的训练字段，命令行优先。`--test-config` 指定完整的测试 YAML，训练后评估和单独复测共用。
- 三种方法默认 `save_model: false`。加 `--no-save-model` 可覆盖配置里的保存选项。使用 `--model <路径> --evaluation` 复测时，程序从检查点读取方法、遗忘域、随机种子、shots 和 γ，自动选择该方法的测试配置。无需指定 `--method`。复测会跳过训练且不会再次保存模型，结果默认写入对应实验结果目录的 `test/`。重复实验请用 `--output` 指定新目录。

### 预训练权重和训练结果

- 原始 CLIP 放在 `pretrain/clip-ViT-B-16/ViT-B-16.pt`，也可用 `--weights` 指定其他文件。
- 仅显式开启 `--save-model` 或设置 `save_model: true` 时保存训练后的权重，默认路径为 `models/{method}/{hyperparameter}/checkpoints_step_{step}.py`。`hyperparameter` 包含遗忘域、shots、seed、γ 和训练超参数。`step` 是所有轮次累计的优化器更新次数，Fisher 预计算和 LUR 内层虚拟更新不计入。每个 γ 仅在训练结束时保存一次。
- `checkpoints_step_100.py` 表示累计完成 100 次优化器更新。此类文件使用 PyTorch 二进制格式，请勿作为 Python 脚本执行。复测也支持包含 `method`、`train` 和 `state_dict` 的旧版 `.pt` 检查点。
- `--model-root` 可指定模型根目录。实际保存路径记入 `metrics.json` 的 `saved_checkpoint`。相同路径已有权重时不会覆盖。

Office-Home 的默认输出根目录是 `outputs/`，另外两套数据的默认根目录是 `outputs/<数据集>/`。显式指定 `--output` 会替换该根目录。每组结果写入其下的 `<方法>/<遗忘域>/n<shots>_seed<seed>/cf<γ>/`。多域按固定顺序用 `+` 连接，例如 `outputs/ovdu/art+clipart/nall_seed42/cf1/`。`metrics.json` 的 `metrics.evaluation_set` 标明评测范围，`metrics.n_evaluation` 和 `metrics.evaluation_counts` 分别记录总图数及逐域图数。文件还记录实际配置、逐域准确率和作者指标，训练时还会记录逐轮损失 `metrics.history`。测试配置中的 `save_predictions` 控制 `predictions.npz`，ADU 还会按作者格式写入 `adu.csv`。

`summarize.py` 对遗忘域和保留域分别取逐域准确率的算术平均，得到百分比 F 和 R，再计算 100−F 与 R 的调和平均 HM。ADU 作者指标中的 F 代表遗忘错误率，A 对保留样本加权。两套口径在输出中分开保存。

## LUR 域遗忘

这里将 [LUR 分类目标（式 2、9、10）](https://openaccess.thecvf.com/content/ICCV2025/papers/Patel_Learning_to_Unlearn_while_Retaining_Combating_Gradient_Conflicts_in_Machine_ICCV_2025_paper.pdf#page=4) 应用到数据集的域划分。令 $R$ 和 $F$ 都表示正交叉熵。每侧先在域内按样本平均，再对该批中出现的域等权平均。两个分支都使用数据集的全部候选类别。

$$
\theta' = \theta - \alpha\nabla_\theta R(\theta), \qquad
J(\theta) = R(\theta) - \lambda_f F(\theta').
$$

这里的 $\theta$ 包含 OpenCLIP 的整个 `model.visual`，包括图像分块嵌入、类别和位置嵌入、12 个 Transformer 块、归一化层以及 `visual.proj`。文本编码器和文本投影冻结，模板 `a photo of {name}` 的归一化文本向量只计算一次。与 OVDU 的交叉熵项相同，保留侧和遗忘侧都直接将归一化图像向量与归一化文本向量的点积作为 logits。训练和评估均不使用 CLIP 的 `logit_scale`。

每一步用保留图计算临时 ViT 权重 $\theta'$，再用这套权重计算遗忘梯度。默认按块重算保留侧的 Hessian 向量积，得到完整二阶梯度。每对批次只对原始 ViT 做一次 AdamW 更新。每个 γ 从同一份预训练权重和新的优化器开始。

```bash
# 完整二阶 LUR，训练后直接评估
python main.py --method lur --forget art --gamma 0.5 --shots 8 --no-save-model --output runs/full

# 一阶近似，前向仍使用临时 ViT 权重，反向忽略保留梯度对原参数的导数
python main.py --method lur --forget art --gamma 0.5 --shots 8 --first-order --output runs/fo

# NegGrad+，两项都在当前 ViT 权重上计算
python main.py --method lur --forget art --gamma 0.5 --shots 8 --alpha 0 --output runs/neggrad
```

- [五轮训练配置](config/lur/train.yaml) 使用全局种子 42、8-shot 和四档 γ。内层步长 `alpha=1e-6`，遗忘权重 `lambda_f=1`。外层 AdamW 使用 `lr=1e-5`、`weight_decay=0.01`、`betas=[0.9, 0.999]` 和 `eps=1e-8`。训练与评估使用 FP32，CUDA 上关闭 TF32。
- 每侧的 `batch_size` 为 64，`chunk` 为 16。域权重按每侧整个批次的样本数计算，分块和尾块都沿用这组权重。显存有限时可以在 `--config` 指定的 YAML 中调小 `chunk`，保持批大小和更新步数不变。命令行可用 `--alpha`、`--lambda-f`、`--first-order` 做消融。
- `metrics.history` 记录每轮的 `L_retain`、`L_forget`、带符号的 `L_total`、梯度范数均值和最大值。`metrics.pooled` 分别按两侧全部样本计算遗忘准确率 F、保留准确率 R 和 HM(100−F, R)，单位为百分数，另保留逐域等权指标。
- 检查点保存完整 ViT、固定文本向量和训练配置。复测仍需原始 ViT-B/16 权重和同一份样本清单来计算零样本基线。加载旧检查点时会忽略 `scale`。旧版仅含视觉投影的权重会装回原始 ViT，并在 `metrics.editable` 中标注 `visual.proj`。

## ADU 和 OVDU 论文参数

- **ADU** 使用 `a photo of a [class]` 预计算文本特征，冻结两个编码器的原始权重，训练前 9 层的视觉提示（每层 8 个 token）、InstaPG 和域分类头。按 [§4.1](https://arxiv.org/pdf/2510.08132v1#page=7) 固定 SGD、50 轮、学习率 0.0025、域分类权重 30、MMD 权重 10。作者脚本的 MMD 权重为 0.5，且启用了文本提示学习。默认 8-shot，少样本实验的 shots 可选 1、2、4、8、16。
  - 保持原训练器的 SGD 动量 0.9 和权重衰减 0.0005。第 1 轮用 0.00001 恒定预热，第 2 轮从 0.0025 开始余弦退火，`T_max` 仍为 50。
  - 保留集交叉熵减去遗忘集预测熵，再加上域分类交叉熵的 30 倍，减去域间 MMD 的 10 倍。MMD 在 FP32 域分类输出上按域对计算，每对使用各自的距离中位数作为高斯核带宽。
- **OVDU** 按 [附录 A.2](https://arxiv.org/pdf/2609.31356v2#page=14) 固定 AdamW、10 轮、学习率 0.00001、权重衰减 0.01、每路 batch 64。默认 8-shot，少样本实验的 shots 可选 1、4、8。`lambda_pref` 从 0.5、1、2、5 选，`m_confuse` 从 0.3、0.5、0.75 选。

启动时校验固定值和候选范围。旧命令中的 `--epochs` 和 `--shots 0` 已移除。旧版训练文本提示的 ADU 权重与当前固定文本模型不兼容。

### OVDU 的 Fisher 阈值

`fisher_threshold: null` 会启用 Fisher 掩码。每次训练按当前类别比例 γ 单独选取阈值，实际传入掩码的值会写入 `metrics.json` 的 `metrics.threshold`。下表适用于单域遗忘。

| 数据集 | 类别比例 γ | 遗忘域 | ViT-B/16 | ViT-L/14 |
|---|---|---|---:|---:|
| PACS | 全部 | `photo` | 0.15 | 0.15 |
| PACS | 全部 | 其余域 | 0.3 | 0.3 |
| Office-Home | 全部 | `real_world` | 0.15 | 0.15 |
| Office-Home | 全部 | 其余域 | 0.3 | 0.3 |
| Mini-DomainNet | 0.25 | 任意单域 | 0.3 | 0.3 |
| Mini-DomainNet | 0.5、0.75、1.0 | `real` | 0.3 | 0.15 |
| Mini-DomainNet | 0.5、0.75、1.0 | `clipart`、`painting`、`sketch` | 0.5 | 0.3 |

多域联合遗忘沿用本项目的设置，合并所有遗忘域计算一张掩码，自动阈值为 0.3。单域和多域都允许通过 `fisher_threshold` 显式指定 0.15、0.3、0.5 或 0.7，手动值优先。

[OVDU 训练配置](config/ovdu/train.yaml) 中的 `model` 默认为 `ViT-B-16-quickgelu`。使用 ViT-L/14 时，在训练 YAML 中设置 `model: ViT-L-14-quickgelu`，并通过 `--weights` 指定对应的预训练文件。命令行 `--model` 仍用于复测已训练的检查点。以下命令会使用默认 ViT-B/16，四档阈值依次为 0.3、0.5、0.5、0.5。

```bash
python main.py --method ovdu --dataset mini_domainnet --data datasets/mini_domainnet \
  --forget clipart --class-fraction 0.25 0.5 0.75 1.0 --shots 8 --seed 42 --no-save-model
```

对每个参数，记遗忘集和保留集上的经验 Fisher 值为 `F_f` 和 `F_r`。只有 `(F_f - F_r) / (F_f + F_r + 1e-8) > fisher_threshold` 时，掩码才放行该参数的梯度。阈值越高，筛选越严格。例如分数为 0.4 的参数在阈值 0.3 时通过，在 0.5 时被屏蔽。0.3 表示分数门槛，放行的参数比例由实际数据决定。

## 在 Python 中调用

完整训练和评估可以直接调用 [main.main](main.py)。它接受与命令行相同的参数列表。

```python
from main import main

main(["--method", "ovdu", "--forget", "art", "clipart",
      "--shots", "1", "--gamma", "0.25", "--no-save-model"])
```

已有数据加载器的调用方可以从 [method/__init__.py](method/__init__.py) 取得方法入口。

```python
from method import METHODS, get_method, ovdu

run = get_method("ovdu")
assert run is METHODS["ovdu"] is ovdu.run
```

三个入口的签名均为 `run(args, data, state, runs)`。其中 `args` 是运行参数，`data` 是 `DomainUnlearningDataLoader` 实例，训练时 `state=None`，复测时传入模型的状态字典。`runs` 逐次提供 `(gamma, folder, loader, metrics)`。每组训练和评估完成后，入口产出 `(gamma, model, predictions, metrics)`。权重写入由 `main.py` 的 `save_model` 选项控制。

## 方法目录

| 注册名 | 入口 | 方法独有的实现 |
|---|---|---|
| `adu` | [adu.py](method/adu.py) | [视觉提示和 InstaPG](method/adu/model.py)、[损失和 SGD 调度](method/adu/training.py)、[样本加权评估](method/adu/evaluation.py) |
| `ovdu` | [ovdu.py](method/ovdu.py) | [CLIP 编码](method/ovdu/model.py)、[Fisher 掩码](method/ovdu/fisher.py)、[TMS 损失和 AdamW 更新](method/ovdu/tms.py) |
| `lur` | [lur.py](method/lur.py) | [余弦相似度](method/lur/model.py)、[分块二阶梯度](method/lur/grad.py)、[LUR 目标和 AdamW 更新](method/lur/training.py) |

三个入口文件均将同名目录设为子模块搜索路径，例如 `from method.ovdu.fisher import fisher_mask`。只在 `method/` 根目录放 `__init__.py`，避免 Python 优先加载同名子包而跳过入口文件。

## 共享代码

- [main.py](main.py) 负责命令行、配置、模型保存和加载。
- [data/officehome.py](data/officehome.py) 负责 Office-Home 压缩包解析、目录读取、域次序和类别映射。Office-Home 的 15,588 张图全部参与全量实验。
- [data/dataloader.py](data/dataloader.py) 统一按遗忘域和保留域分组、选取已见类，负责每域抽样、配对组批和按域整理预测。训练批次包含 `img`、`label`、`domain` 和布尔掩码 `forget`。
- [data/common.py](data/common.py) 负责读取全局种子、校验域名和写入实验元数据。
- [method/engine.py](method/engine.py) 负责 ADU、OVDU 的训练循环和三种方法共用的预测流程。LUR 在自己的训练循环中分块累积梯度。
- [method/evaluation.py](method/evaluation.py) 为 OVDU 和 LUR 计算已见类、未见类及全类别的分域指标、调和平均和选择性。

### 独立构建数据加载器

```python
from data.officehome import OfficeHome
from data.dataloader import DomainUnlearningDataLoader
from main import parse

args, cfg, test = parse(["--method", "ovdu", "--forget", "art", "clipart"])
dataset = OfficeHome(args.data)
data = DomainUnlearningDataLoader(dataset, cfg, test)
train_loader, metrics = data.training(gamma=1.0)
test_loader = data.test_loader
```

新数据集可在 `data/` 下增加独立模块。数据集对象提供有序域名 `domains`、类别名 `classnames`、按域名索引的 `train`，每个域的值是包含所有图片的 `(图片路径, 类别编号)` 列表。通用加载器从完整图片池构造评测清单，并按域编号还原预测。

## 新环境

原实验环境为 Linux、Python 3.12、PyTorch 2.7.1 和 torchvision 0.22.1。先安装与本机 CUDA 匹配的 PyTorch 和 torchvision，再用 [requirements.txt](requirements.txt) 一次安装三种方法的其余依赖。ADU 训练使用 CUDA 和 FP16。三种方法所需的项目代码均已包含在仓库中，无需额外克隆作者仓库。

如果本地曾将作者仓库克隆到 `method/adu/` 或 `method/ovdu/`，更新前先将旧副本移出 `method/`，保留其中的个人改动。这两个目录现在用于存放本项目的实现。

```bash
python -m pip install -r requirements.txt

python -m unittest discover -s tests -v

mkdir -p data pretrain/clip-ViT-B-16
curl -fL -o data/OfficeHome.zip \
  https://huggingface.co/huangyuyang11/officehome/resolve/main/OfficeHomeDataset_10072016.zip
curl -fL -o pretrain/clip-ViT-B-16/ViT-B-16.pt \
  https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt
python -m data.officehome data/OfficeHome.zip
```

准备脚本接受包含四个域和完整 65 类的 Office-Home ZIP，也支持重新打包的版本。脚本生成 `data/office_home_dg/<域>/<类别>/` 和 `data/manifest.json`。已有的 `data/office_home_dg/<域>/{train,val}/<类别>/` 无需重新准备，直接作为 `--data` 输入。更换图片内容时请使用新的 `--out`。

训练时用 `--data` 指向包含 `office_home_dg` 的目录，用 `--weights` 指定可信来源的兼容 ViT-B/16 权重。数据、权重和运行输出均不纳入 Git。

算法对照版本为 [ADU 50a43db](https://github.com/kodaikawamura/domain-unlearning/tree/50a43db7f37ea1c5902d850a2fd40a3c1dbc0691) 和 [OVDU a720f89](https://github.com/Sumanth181099/ovdu/tree/a720f898740b877ce44bcac4c17a4e20c9524fee)。
