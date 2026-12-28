# Office-Home 域遗忘实验

运行 [ADU](https://arxiv.org/pdf/2510.08132v1#page=7)、[OVDU](https://arxiv.org/pdf/2609.31356v2#page=14) 和 [LUR](https://arxiv.org/abs/2503.06339)。三种方法都从 OpenAI CLIP ViT-B/16 开始，可以在同一次训练中联合遗忘 1 至 3 个域，保留其余域。

## 训练和测试

在仓库根目录运行。已有服务器环境先执行 `source env.sh`。新环境按下文准备。

```bash
# 默认在训练结束后直接测试，只保存实验记录和预测
python main.py --method adu --forget art --device cuda:0
python main.py --method ovdu --forget art --device cuda:1
python main.py --method lur --forget art --device cuda:0

# 同时遗忘 art 和 clipart，保留 product 和 real_world
python main.py --method ovdu --forget art clipart --seed 7 --gamma 1

# 两个方法使用同一组已见类和相同的训练图片
python main.py --method adu  --forget product --gamma 0.5 --shots 4 --output runs
python main.py --method ovdu --forget product --gamma 0.5 --shots 4 --no-save-model --output runs

# 复测时把路径替换成实际的检查点文件，方法和训练参数从文件中读取
python main.py --model path/to/checkpoints_step_100.py --evaluation

# 按遗忘域组合汇总，无需模型文件
python summarize.py outputs > summary.csv
```

| 方法 | 训练配置 | 测试配置 | 默认设置 |
|---|---|---|---|
| ADU | [train.yaml](config/adu/train.yaml) | [test.yaml](config/adu/test.yaml) | 8-shot，50 轮，固定文本模板 |
| OVDU | [train.yaml](config/ovdu/train.yaml) | [test.yaml](config/ovdu/test.yaml) | 8-shot，10 轮，自动选择 Fisher 阈值 |
| LUR | [train.yaml](config/lur/train.yaml) | [test.yaml](config/lur/test.yaml) | 8-shot，10 轮，完整二阶梯度，只更新 ViT 视觉编码器 |

### 全局种子与遗忘域

[config/global.yaml](config/global.yaml) 中的 `seed: 0` 是数据准备和三种方法共用的默认值。修改这一处即可更改全局默认值。单次训练也可以把下面的配置保存为 `joint.yaml`，例如运行 `python main.py --method lur --config joint.yaml`。

```yaml
seed: 7
forget: [art, clipart]
gamma: [1.0]
```

- 训练时按命令行 `--seed`、`--config`、方法的 `train.yaml`、全局默认值的顺序取第一个已设置的值。`seed` 统一控制 Python、NumPy、PyTorch、已见类选择、各域抽图和批次顺序。旧训练配置请把 `class_seed` 和 `--class-seed` 合并到 `seed` 和 `--seed`。复测旧权重时仍按原来的类别划分评估。
- 训练直接读取已准备好的 train/val 划分。要让划分也使用种子 7，可运行 `python -m data.officehome data/OfficeHome.zip --seed 7 --out data_seed7`，训练时加 `--data data_seed7 --seed 7`。已有划分的种子与训练种子不同时，程序会根据 `manifest.json` 提示并记录实际划分种子。
- `forget` 可选 `art`、`clipart`、`product`、`real_world`，默认 `[art]`。仍支持单域写法 `forget: art`。多个域合并为一个遗忘集，域名不能重复，至少保留一个域。
- `--gamma`（同 `--class-fraction`）默认依次运行 0.25、0.5、0.75、1，对应 16、32、49、65 个已见类。`--shots` 指每域每个已见类最多抽取的图片数。同一划分和种子下，改变遗忘域组合不会改变各域抽取的图片。三种方法的训练集都排除未见类，评估都使用完整 65 类。
- 三种方法共用原生 PyTorch 训练循环和配对采样器。每步默认最多取 64 张遗忘图和 64 张保留图，短侧循环，尾批保留。ADU 使用整批，OVDU 和 LUR 按域标签拆分。Fisher 预计算只使用两侧各自的原始批次，每侧最多 10 批，随后恢复首轮的采样顺序。
- 全部 γ 共用一个顺序测试加载器。训练和测试均采用 OpenCLIP 的 224 像素缩放、中心裁剪和归一化。相较于作者 ADU 的实现，这里取消了随机裁剪和水平翻转，并采用 OVDU 的配对采样。
- `--config` 可以只写需要覆盖的训练字段，命令行优先。`--test-config` 指定完整的测试 YAML，训练后评估和单独复测共用。
- 三种方法默认 `save_model: false`。加 `--no-save-model` 可覆盖配置里的保存选项。使用 `--model <路径> --evaluation` 复测时，程序从检查点读取方法、遗忘域、随机种子、shots 和 γ，自动选择该方法的测试配置。无需指定 `--method`。复测会跳过训练且不会再次保存模型，结果默认写入对应实验结果目录的 `test/`。重复实验请用 `--output` 指定新目录。

### 预训练权重和训练结果

- 原始 CLIP 放在 `pretrain/clip-ViT-B-16/ViT-B-16.pt`，也可用 `--weights` 指定其他文件。
- 仅显式开启 `--save-model` 或设置 `save_model: true` 时保存训练后的权重，默认路径为 `models/{method}/{hyperparameter}/checkpoints_step_{step}.py`。`hyperparameter` 包含遗忘域、shots、seed、γ 和训练超参数。`step` 是所有轮次累计的优化器更新次数，Fisher 预计算和 LUR 内层虚拟更新不计入。每个 γ 仅在训练结束时保存一次。
- `checkpoints_step_100.py` 表示累计完成 100 次优化器更新。此类文件使用 PyTorch 二进制格式，请勿作为 Python 脚本执行。复测也支持包含 `method`、`train` 和 `state_dict` 的旧版 `.pt` 检查点。
- `--model-root` 可指定模型根目录。实际保存路径记入 `metrics.json` 的 `saved_checkpoint`。相同路径已有权重时不会覆盖。

训练结果位于 `outputs/<方法>/<遗忘域>/n<shots>_seed<seed>/cf<γ>/`。多域按固定顺序用 `+` 连接，例如 `outputs/ovdu/art+clipart/n8_seed7/cf1/`。`metrics.json` 记录实际配置、逐域准确率和作者指标，训练时还会记录逐轮损失 `metrics.history`。测试配置中的 `save_predictions` 控制 `predictions.npz`，ADU 还会按作者格式写入 `adu.csv`。

`summarize.py` 对遗忘域和保留域分别取逐域准确率的算术平均，得到百分比 F 和 R，再计算 100−F 与 R 的调和平均 HM。ADU 作者指标中的 F 代表遗忘错误率，A 对保留样本加权。两套口径在输出中分开保存。

## LUR 域遗忘

这里将 [LUR 分类目标（式 2、9、10）](https://openaccess.thecvf.com/content/ICCV2025/papers/Patel_Learning_to_Unlearn_while_Retaining_Combating_Gradient_Conflicts_in_Machine_ICCV_2025_paper.pdf#page=4) 应用到 Office-Home 的域划分。令 $R$ 和 $F$ 都表示正交叉熵。每侧先在域内按样本平均，再对该批中出现的域等权平均。两个分支都使用全部 65 个候选类别。

$$
\theta' = \theta - \alpha\nabla_\theta R(\theta), \qquad
J(\theta) = R(\theta) - \lambda_f F(\theta').
$$

这里的 $\theta$ 包含 OpenCLIP 的整个 `model.visual`，包括图像分块嵌入、类别和位置嵌入、12 个 Transformer 块、归一化层以及 `visual.proj`。冻结文本编码器、文本投影和 `logit_scale`，只预计算一次模板 `a photo of {name}` 的归一化文本向量。

每一步用保留图计算临时 ViT 权重 $\theta'$，再用这套权重对遗忘图做前向传播。默认保留内层梯度的计算图，外层 SGD 对原始 ViT 权重更新一次。训练和评估都使用原图重新计算视觉特征。每个 γ 从同一份预训练权重和新的优化器开始。`metrics.history` 分别记录正值 `L_retain`、`L_forget` 以及带符号的 `L_total`。

```bash
# 完整二阶 LUR，训练后直接评估
python main.py --method lur --forget art --gamma 0.5 --shots 8 --no-save-model --output runs/full

# 一阶近似，前向仍使用临时 ViT 权重，反向忽略保留梯度对原参数的导数
python main.py --method lur --forget art --gamma 0.5 --shots 8 --first-order --output runs/fo

# NegGrad+，两项都在当前 ViT 权重上计算
python main.py --method lur --forget art --gamma 0.5 --shots 8 --alpha 0 --output runs/neggrad
```

- [训练配置](config/lur/train.yaml) 中的 `alpha`（内层步长）和 `lr`（外层学习率）默认均为 0.001，`lambda_f` 为 1，SGD 动量为 0.9。这些是本仓库的实验起点。命令行可用 `--alpha`、`--lambda-f`、`--first-order` 覆盖，其他训练参数可通过 `--config` 设置。
- 二阶 LUR 的保留分支使用 PyTorch 的数学注意力后端，支持对注意力梯度求导。整个 ViT 的二阶计算需要较多显存，显存有限时可在训练 YAML 中减小每侧的 `batch_size`。CPU 训练还可将训练和测试配置中的 `num_workers` 都设为 0。
- LUR 的检查点保存完整的 ViT、固定文本向量、温度系数和训练配置。复测仍需要原始 ViT-B/16 权重和同一数据划分来计算零样本基线。`metrics.editable` 为 `visual`。复测旧版仅含视觉投影的权重时，程序将其装回原始 ViT，并标注 `visual.proj`。

## ADU 和 OVDU 论文参数

- **ADU** 使用 `a photo of a [class]` 预计算文本特征，冻结两个编码器的原始权重，训练前 9 层的视觉提示（每层 8 个 token）、InstaPG 和域分类头。按 [§4.1](https://arxiv.org/pdf/2510.08132v1#page=7) 固定 SGD、50 轮、学习率 0.0025、域分类权重 30、MMD 权重 10。作者脚本的 MMD 权重为 0.5，且启用了文本提示学习。shots 可选 1、2、4、8、16。
  - 保持原训练器的 SGD 动量 0.9 和权重衰减 0.0005。第 1 轮用 0.00001 恒定预热，第 2 轮从 0.0025 开始余弦退火，`T_max` 仍为 50。
  - 保留集交叉熵减去遗忘集预测熵，再加上域分类交叉熵的 30 倍，减去域间 MMD 的 10 倍。MMD 在 FP32 域分类输出上按域对计算，每对使用各自的距离中位数作为高斯核带宽。
- **OVDU** 按 [附录 A.2](https://arxiv.org/pdf/2609.31356v2#page=14) 固定 AdamW、10 轮、学习率 0.00001、权重衰减 0.01、每路 batch 64。shots 可选 1、4、8。`lambda_pref` 从 0.5、1、2、5 选，`m_confuse` 从 0.3、0.5、0.75 选。

启动时校验固定值和候选范围。旧命令中的 `--epochs` 和 `--shots 0` 已移除。旧版训练文本提示的 ADU 权重与当前固定文本模型不兼容。

### OVDU 的 Fisher 阈值

`fisher_threshold: null` 会启用 Fisher 掩码并自动选取一个阈值。单域沿用作者设置，单独遗忘 `real_world` 取 0.15，单独遗忘其他域取 0.3。上游只提供单域规则。本仓库在联合遗忘时合并所有遗忘域计算一张掩码，默认取 0.3，包括含有 `real_world` 的组合。可以在 OVDU 的训练配置中显式指定 0.15、0.3、0.5 或 0.7，实际生效值写入 `metrics.json` 的 `metrics.threshold`。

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
| `lur` | [lur.py](method/lur.py) | [视觉编码器和冻结的文本特征](method/lur/model.py)、[可微内层更新与外层优化](method/lur/training.py) |

三个入口文件均将同名目录设为子模块搜索路径，例如 `from method.ovdu.fisher import fisher_mask`。只在 `method/` 根目录放 `__init__.py`，避免 Python 优先加载同名子包而跳过入口文件。

## 共享代码

- [main.py](main.py) 负责命令行、配置、模型保存和加载。
- [data/officehome.py](data/officehome.py) 负责 Office-Home 压缩包解析、目录读取、域次序和类别映射。标准 Office-Home 数据集有 12,530 张训练图和 3,058 张测试图。脚本只对文件大小相同的图片比较内容，完全重复的图片都留在训练侧。
- [data/dataloader.py](data/dataloader.py) 统一划分训练集和验证集、遗忘域和保留域、已见类和未见类，负责每域抽样、配对组批和按域整理预测。训练批次包含 `img`、`label`、`domain` 和布尔掩码 `forget`。
- [data/common.py](data/common.py) 负责读取全局种子、校验域名和写入实验元数据。
- [method/engine.py](method/engine.py) 统一执行域分组、反向传播、梯度掩码、优化器更新、逐轮调度、损失记录和预测。
- [method/evaluation.py](method/evaluation.py) 为 OVDU 和 LUR 计算已见类、未见类及全类别的分域指标、调和平均和选择性。
- [实验分支的历史报告](https://github.com/wangyuze18/Domain-unlearning/tree/experiment/officehome-openclip/results) 单独保存，当前训练无需读取这些报告。

### 独立构建数据加载器

```python
from data.officehome import OfficeHome
from data.dataloader import DomainUnlearningDataLoader
from main import parse

args, cfg, test = parse(["--method", "ovdu", "--forget", "art", "clipart"])
dataset = OfficeHome(args.data)
data = DomainUnlearningDataLoader(dataset, cfg, test)
train_loader, metrics = data.training(gamma=0.25)
test_loader = data.test_loader
```

新数据集可在 `data/` 下增加独立模块。数据集对象提供有序域名 `domains`、类别名 `classnames`、按域名索引的 `train` 和 `val`，每个域的值是 `(图片路径, 类别编号)` 列表。可选的 `split_seed` 用于记录原始划分种子。通用加载器根据域顺序分配编号，无需从图片路径推断域名。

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

准备脚本接受包含四个域和完整 65 类的 Office-Home ZIP，也支持重新打包的版本。脚本生成 `data/office_home_dg/<域>/{train,val}/<类别>/` 和 `data/manifest.json`。新划分按文件名排序后采样，同一随机种子下的具体样本可能与旧版不同。已有相同划分的目录可直接用于训练。原目录再次准备数据时，若种子、测试比例及文件列表一致，脚本会沿用清单中的划分并跳过已存在的图片。更换图片内容时请使用新的 `--out`。

训练时用 `--data` 指向包含 `office_home_dg` 的目录，用 `--weights` 指定可信来源的兼容 ViT-B/16 权重。数据、权重和运行输出均不纳入 Git。

算法对照版本为 [ADU 50a43db](https://github.com/kodaikawamura/domain-unlearning/tree/50a43db7f37ea1c5902d850a2fd40a3c1dbc0691) 和 [OVDU a720f89](https://github.com/Sumanth181099/ovdu/tree/a720f898740b877ce44bcac4c17a4e20c9524fee)。
