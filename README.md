# Office-Home 域遗忘实验

只运行 [ADU](https://github.com/kodaikawamura/domain-unlearning/tree/50a43db7f37ea1c5902d850a2fd40a3c1dbc0691) 和 [OVDU](https://github.com/Sumanth181099/ovdu/tree/a720f898740b877ce44bcac4c17a4e20c9524fee/OVDU) 的作者实现。每次遗忘一个域，另外三个域用于保留评估。骨干为 OpenAI CLIP ViT-B/16。

## 训练和测试

在仓库根目录运行。已有服务器环境先执行 `source env.sh`。新环境按下文准备。

```bash
# 默认在训练结束后直接测试，只保存实验记录和预测
python train.py --method adu --forget art --device cuda:0
python train.py --method ovdu --forget art --device cuda:1

# 另存一轮，保留模型，然后单独复测
python train.py --method ovdu --forget product --gamma 0.5 --save-model --output runs
python train.py --method ovdu --test runs/ovdu/product/n8_seed0/cf0.5/final.pt

# 逐域汇总，无需模型文件
python summarize.py outputs > summary.csv
```

| 方法 | 训练配置 | 测试配置 | 默认设置 |
|---|---|---|---|
| ADU | [train.yaml](config/adu/train.yaml) | [test.yaml](config/adu/test.yaml) | 8-shot，50 轮，种子 1，视觉与文本提示均训练 |
| OVDU | [train.yaml](config/ovdu/train.yaml) | [test.yaml](config/ovdu/test.yaml) | 8-shot，10 轮，种子 0，依次运行 γ = 0.25、0.5、0.75、1 |

- `--forget` 可选 `art`、`clipart`、`product`、`real_world`。训练可覆盖 `--shots`、`--epochs`、`--seed`。`--shots 0` 使用全部可用训练图。ADU 使用全部类别，OVDU 用 `--gamma` 选择一个或多个已见类别比例。
- `--config` 和 `--test-config` 分别指定替代的训练、测试 YAML。命令行优先。测试配置在训练后评估和单独复测时都生效。
- 两种方法默认 `save_model: false`。加 `--save-model` 写入 `final.pt`，加 `--no-save-model` 可覆盖配置里的保存选项。`--test` 从权重读取训练配置，结果默认写入同级 `test/`。重复实验请用 `--output` 指定新目录。

训练结果位于 `outputs/<方法>/<遗忘域>/n<shots>_seed<seed>/cf<γ>/`。`metrics.json` 记录实际配置、逐域准确率和作者指标。测试配置中的 `save_predictions` 控制 `predictions.npz`，ADU 还会写入作者的 `adu.csv`。

`summarize.py` 统一按百分比计算遗忘域准确率 F、三个保留域准确率的算术平均 R，以及 100−F 与 R 的调和平均 HM。ADU 作者指标中的 F 代表遗忘错误率，A 对保留样本加权。两套口径在输出中分开保存。

## 目录

- [train.py](train.py) 负责命令行、配置、模型保存和加载。
- [method/official_adu.py](method/official_adu.py) 调用作者的 OfficeHomeDF、IVLP 模型、训练轮次和测试逻辑。保留原始的随机裁剪与翻转，适配 PyTorch 2.7 的学习率调度器签名。
- [method/official_ovdu.py](method/official_ovdu.py) 调用作者的抽样、Fisher 掩码、TMS 训练和评估。每个 γ 从同一份初始视觉权重开始。
- [officehome.py](officehome.py) 按域和类别固定划分，重复图片留在训练侧。两个方法共用 12,530 张训练图、3,058 张测试图，各自使用作者的抽样和预处理。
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
