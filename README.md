# Office-Home 域遗忘实验

运行 [ADU](https://arxiv.org/pdf/2510.08132v1#page=7) 和 [OVDU](https://arxiv.org/pdf/2609.31356v2#page=14)。两种方法都从 OpenAI CLIP ViT-B/16 开始，每次遗忘一个域、保留另外三个域。

## 训练和测试

在仓库根目录运行。已有服务器环境先执行 `source env.sh`。新环境按下文准备。

```bash
# 默认在训练结束后直接测试，只保存实验记录和预测
python train.py --method adu --forget art --device cuda:0
python train.py --method ovdu --forget art --device cuda:1

# 两个方法使用同一组已见类和相同的训练图片
python train.py --method adu  --forget product --gamma 0.5 --shots 4 --output runs
python train.py --method ovdu --forget product --gamma 0.5 --shots 4 --save-model --output runs
python train.py --method ovdu --test runs/ovdu/product/n4_seed0/cf0.5/final.pt

# 逐域汇总，无需模型文件
python summarize.py outputs > summary.csv
```

| 方法 | 训练配置 | 测试配置 | 默认设置 |
|---|---|---|---|
| ADU | [train.yaml](config/adu/train.yaml) | [test.yaml](config/adu/test.yaml) | 8-shot，50 轮，种子 1，固定文本模板 |
| OVDU | [train.yaml](config/ovdu/train.yaml) | [test.yaml](config/ovdu/test.yaml) | 8-shot，10 轮，种子 0，Fisher 阈值按遗忘域选取 |

- `--forget` 可选 `art`、`clipart`、`product`、`real_world`。`--gamma`（同 `--class-fraction`）默认依次运行 0.25、0.5、0.75、1，对应 16、32、49、65 个已见类。用 `--gamma 1` 运行 ADU 原论文的全类别实验。
- `--class-seed` 默认 0，决定类别划分。`--shots` 指每域每个已见类抽取的图片数，抽样沿用 OVDU 的固定种子 42。`--seed` 控制训练随机性。两个方法的训练集都排除未见类，评估都使用完整 65 类。
- 两个方法共用同一套 DataLoader。每个 γ 只有一个训练加载器，每步最多取 64 张遗忘图和 64 张保留图，短侧循环，尾批保留。批次顺序由 `--class-seed` 决定。ADU 使用整批，OVDU 按域标签拆分。Fisher 预计算后从同一首轮顺序开始训练。
- 全部 γ 共用一个顺序测试加载器。训练和测试均采用 OpenCLIP 的 224 像素缩放、中心裁剪和归一化。相较于作者 ADU 的实现，这里取消了随机裁剪和水平翻转，并采用 OVDU 的配对采样。
- `--config` 可以只写需要覆盖的训练字段，命令行优先。`--test-config` 指定完整的测试 YAML，训练后评估和单独复测共用。
- 两种方法默认 `save_model: false`。加 `--save-model` 写入 `final.pt`，加 `--no-save-model` 可覆盖配置里的保存选项。`--test` 从权重读取训练配置，结果默认写入同级 `test/`。重复实验请用 `--output` 指定新目录。

训练结果位于 `outputs/<方法>/<遗忘域>/n<shots>_seed<seed>/cf<γ>/`。`metrics.json` 记录实际配置、逐域准确率和作者指标。测试配置中的 `save_predictions` 控制 `predictions.npz`，ADU 还会写入作者的 `adu.csv`。

`summarize.py` 统一按百分比计算遗忘域准确率 F、三个保留域准确率的算术平均 R，以及 100−F 与 R 的调和平均 HM。ADU 作者指标中的 F 代表遗忘错误率，A 对保留样本加权。两套口径在输出中分开保存。

## 论文参数

- **ADU** 使用 `a photo of a [class]` 预计算文本特征，冻结两个编码器的原始权重，训练前 9 层的视觉提示（每层 8 个 token）、InstaPG 和域分类头。按 [§4.1](https://arxiv.org/pdf/2510.08132v1#page=7) 固定 SGD、50 轮、学习率 0.0025、域分类权重 30、MMD 权重 10。作者脚本的 MMD 权重为 0.5，且启用了文本提示学习。shots 可选 1、2、4、8、16。
- **OVDU** 按 [附录 A.2](https://arxiv.org/pdf/2609.31356v2#page=14) 固定 AdamW、10 轮、学习率 0.00001、权重衰减 0.01、每路 batch 64。shots 可选 1、4、8。`lambda_pref` 从 0.5、1、2、5 选，`m_confuse` 从 0.3、0.5、0.75 选。`fisher_threshold` 从 0.15、0.3、0.5、0.7 选，留为 `null` 时 Real World 取 0.15，其他域取 0.3。

启动时校验固定值和候选范围。旧命令中的 `--epochs` 和 `--shots 0` 已移除。旧版训练文本提示的 ADU 权重与当前固定文本模型不兼容。

## 目录

- [train.py](train.py) 负责命令行、配置、模型保存和加载。
- [officehome.py](officehome.py) 准备固定的 12,530 张训练图和 3,058 张测试图，重复图片留在训练侧。
- [method/data.py](method/data.py) 统一读取 Office-Home、选类、抽样、构建批次和按域整理预测。每批包含 `img`、`label`、`domain`。
- [method/official_adu.py](method/official_adu.py) 复用作者的视觉编码器、训练更新和评估。
- [method/official_ovdu.py](method/official_ovdu.py) 复用作者的 Fisher 掩码、TMS 训练和评估。每个 γ 从同一份初始视觉权重开始。
- `results/` 存放历史报告，包括关闭文本提示的 ADU 对照。当前训练无需读取这些报告。

## 新环境

在 Linux、Python 3.12、PyTorch 2.7.1 和 torchvision 0.22.1 上验证。先安装与本机 CUDA 匹配的 PyTorch 和 torchvision。ADU 需要 CUDA。

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-adu.txt  # 仅 ADU 需要

git clone https://github.com/kodaikawamura/domain-unlearning.git method/adu
git -C method/adu checkout --detach 50a43db7f37ea1c5902d850a2fd40a3c1dbc0691
git clone https://github.com/KaiyangZhou/Dassl.pytorch.git method/dassl
git -C method/dassl checkout --detach c61a1b570ac6333bd50fb5ae06aea59002fb20bb
git clone https://github.com/Sumanth181099/ovdu.git method/ovdu
git -C method/ovdu checkout --detach a720f898740b877ce44bcac4c17a4e20c9524fee

mkdir -p data weights
curl -fL -o data/OfficeHome.zip \
  https://huggingface.co/huangyuyang11/officehome/resolve/main/OfficeHomeDataset_10072016.zip
curl -fL -o weights/ViT-B-16.pt \
  https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt
python officehome.py data/OfficeHome.zip
python -m unittest discover -s tests -v
```

准备脚本生成 `data/office_home_dg/<域>/{train,val}/<类别>/` 和 `data/manifest.json`。已有相同布局时可直接传 `--data` 指向包含 `office_home_dg` 的目录。作者仓库、数据、权重和运行输出均不纳入 Git。
