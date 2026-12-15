# FLAIR Lab · 脑部MRI异常区域分割

Python 3.12、PyTorch、FastAPI。网页包含训练过程、五组对照、可靠性分析以及真实单图推理。此项目用于课程实验，只使用公开或已脱敏的切片。

## 启动演示

在项目根目录直接运行以下命令。

```bash
# 使用项目虚拟环境，无需联网或重新训练
.venv/bin/python -m src serve
```

macOS 也可以双击 `启动演示.command`，Windows 可以双击 `启动演示.bat`，二者只是调用上面的启动命令。

浏览器打开 [FLAIR Lab](http://127.0.0.1:8765/)。端口占用时可加 `--port` 并访问相应端口。按 Ctrl+C 停止服务。页面资源和模型都在本机，链接到 Kaggle 的数据来源仅供查阅。

第一次在新目录运行时，先用 Python 3.12 配置环境。以下为 macOS 和 Linux 的终端命令，Windows 可将 `.venv/bin/python` 替换为 `.venv\Scripts\python.exe`。

```bash
# 在当前目录隔离依赖
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# 验证交付文件、运行单元测试及小型端到端测试
.venv/bin/python -m src doctor
.venv/bin/python -m src verify
.venv/bin/python -m pytest -q
# 启动服务
.venv/bin/python -m src serve
```

### 单张推理

- 在模型训练页切换缩略图和图层，点击「用此图推理」后再点「运行分割」。也可以从现场推理页选择本机文件或拖入切片。每次运行都重新计算，可下载白色前景的二值 PNG 和可调透明度的叠加图。
- 支持数据集原始三通道 TIFF，以及单通道灰度 FLAIR 的 PNG、TIFF。限制单帧、边长 32 至 2048 像素、8 MB 以内。上传原始灰度数据，避免把已经调过对比度的展示图当作模型输入。格式检查无法判断图像是否来自指定模态。
- `POST /api/preview` 和 `POST /api/predict` 直接接收图片文件的二进制请求体。查询参数 `kind` 可选 `auto`、`flair` 或 `kaggle`。后者返回含 `original`、`mask`、`overlay` 三个 PNG Data URL 的 JSON，以及模型版本、图像尺寸、预测像素数和耗时。未提供真值时无重叠分数。上传内容不写入文件或日志。

```bash
# 批量结果中选出一张原始灰度切片，单独交给命令行推理
sample=$(find results/cases -name '*-input.png' | sort | head -n 1)
.venv/bin/python -m src predict "$sample" --output runs/prediction
# 服务启动之后可用同一文件调用接口
curl --data-binary "@$sample" -H "Content-Type: application/octet-stream" http://127.0.0.1:8765/api/predict -o runs/prediction/http.json
```

## 第二轮模型与同图对照

在[现场推理的同图对照模式](http://127.0.0.1:8765/#inference/both)上传原始三通道 TIFF。左侧是原模型 D0，右侧是第二轮模型 R2。两边都以 FLAIR 灰度图为背景。也可在下拉框单独选择一个模型并下载掩膜。页面下方列出固定测试集成绩及人工标注对照图。已有的九次实验记录和默认推理仍使用第一轮发布设置。

- D0 读取第 2 通道，输入 96×96。R2 按 Pillow RGB 顺序读取三个已对齐通道，分别按非零像素的第 1 和 99 百分位归一化，输入 192×192。上传单通道 FLAIR 时，R2 复制该通道三次，相关成绩单列为 `R2_gray`。训练时随机使用这种输入以降低对额外通道的依赖。
- 本地测试图在 `data/test/images/`，对应人工标注在 `data/test/masks/`，可用 `data/test/index.csv` 筛选。原始 TIFF 和本地副本不进入演示压缩包。全黑的 9 张 FLAIR 图像仅参与离线评估。
- `POST /api/predict?model=R2&kind=auto` 选择第二轮权重。省略 `model` 时沿用原版。两种权重分别校验，若指定模型不可用，接口返回错误。两轮汇总可用 `GET /api/round2` 获取。
- 同一文件的两轮命令行推理可以按下列方式运行。更换文件名即可检查其他切片。

```bash
# 同一输入，分目录保留两个模型的原图、二值掩膜和叠加图
image=data/test/images/TCGA_HT_7680_19970202_6.tif
.venv/bin/python -m src predict "$image" --output runs/prediction/D0
.venv/bin/python -m src predict "$image" --model R2 --output runs/prediction/R2
```

本次三通道 TIFF 复测中，16 名患者的平均 Dice 从 0.6750 升至 0.7516。164 张阳性切片中，零交集从 21 张降到 13 张。324 张空标注中，误报从 8 张增至 26 张。只有单通道灰度图时建议选 D0，R2 复制通道后的平均 Dice 为 0.6037。逐张对照见 [典型切片](results/round2/examples.png) 和 [全部极小区域切片](results/round2/tiny.png)。

### 训练与复核

R2 在 D0 的副本上微调，额外两个输入通道的首层权重从零开始。患者划分保持不变。第一阶段按空标注、1–256、257–1000、超过 1000 个像素分层抽样，同步做空间变换，图像另加亮度、对比度和噪声扰动。损失结合 BCE、Tversky 和阳性切片 Dice。第二阶段增大空标注采样比例，惩罚空切片上的高前景概率。两阶段按轮平滑模型权重，使用验证集提前停止。每轮按固定步数有放回抽样，分别为 44×24 和 36×24 张。

选择分数由患者平均 Dice、小区域切片平均 Dice、极小区域命中率、患者平均召回率按 0.6、0.2、0.1、0.1 加权，再扣除空标注误报率和超过 5% 部分的两倍。最终阈值及连通域面积只在 F0 验证集上选择，要求验证误报率不超过 5% 且 Dice 大于零。锁定后才评估测试集。测试集在第一轮已查看过，第二轮沿用它做配对复测，不能替代新来源的独立验证。

| 路径 | 说明 |
| --- | --- |
| `configs/round2*.yaml`、`runs/R2/{F0,refine}/` | 两阶段训练参数、逐轮日志、环境和最佳轮次 |
| `weights/R2.pt`、`results/round2/release.json` | 新权重和冻结设置。原权重仍为 `weights/D0.pt` |
| `results/round2/validation_grid.csv` | 各阈值与最小连通域面积在验证集上的结果 |
| `results/round2/comparison.csv`、`comparison.json` | 两轮指标、按患者配对重采样的 Dice 差值区间 |
| `results/round2/by_area.csv` | 标注非空切片按面积分组，tiny 为 1–256，small 为 1–1000，包含 tiny |
| `results/round2/test/paired_patients.csv`、`paired_slices.csv` | 逐患者和逐图对照。delta 为 R2 减 D0。漏分指人工前景与预测零交集 |
| `results/round2/test/<模型>/masks.npz` | 按清单 ID 排序的原尺寸二值掩膜 |
| `results/round2/examples.png`、`tiny.png` | 典型切片和全部极小区域切片的原图、人工标注与两轮预测 |

在有原始数据和缓存的项目目录内，可用下列命令从第一轮发布文件重跑。用新目录保存输出，避免改动两轮交付权重。MPS 用于训练和开发集批量推理，测试采用与网页一致的单张 CPU 推理。无 Apple GPU 时将 `mps` 换成 `cpu`。

```bash
# 隔离输出，复制第一轮冻结记录和比较所需的基线数据
export FLAIR_OUTPUT="$(mktemp -d "$PWD/reproduced-r2.XXXXXX")"
mkdir -p "$FLAIR_OUTPUT/weights" "$FLAIR_OUTPUT/results/validation" "$FLAIR_OUTPUT/results/test/published"
cp weights/D0.pt "$FLAIR_OUTPUT/weights/"
cp results/release.json "$FLAIR_OUTPUT/results/"
cp results/validation/selection.json "$FLAIR_OUTPUT/results/validation/"
cp results/test/published/masks.npz "$FLAIR_OUTPUT/results/test/published/"
.venv/bin/python -m src.round2 --device mps
.venv/bin/python -m src.round2 --device mps --refine
.venv/bin/python -m src.compare freeze --development-device mps
.venv/bin/python -m src.compare evaluate --development-device mps
# 生成对照图。如未安装系统中文字体，可设置 FLAIR_FONT 指向中文字体文件
.venv/bin/python -m src.gallery
unset FLAIR_OUTPUT
```

## 自检、测试与打包

```bash
.venv/bin/python -m src doctor    # 只读自检：文件、哈希与一次真实推理
.venv/bin/python -m src verify    # 复核划分、权重、发布记录与病例
.venv/bin/python -m pytest -q     # 自动化测试
.venv/bin/python -m src package   # 复核后生成 dist/FLAIR-Lab.zip
```

- `doctor` 把当前可直接运行的命令（serve、predict、verify、pytest、package）与需要先准备原始数据的命令（prepare、train、validate、evaluate、export）分开列出，并用一次真实推理验证模型与图片可用，而不是只看文件是否存在。
- `package` 生成的压缩包包含代码、配置、权重、结果、启动脚本与 Makefile，不包含原始数据、归一化缓存、虚拟环境和用户推理输出。
- Makefile 提供同等快捷目标：`make doctor`、`make verify`、`make test`、`make serve`、`make package`（后两者中的 package 会先执行 verify 与 test）。
- 缺少 `data/raw` 或 `data/cache` 不会影响演示与现场推理；需要重训时按“从原始数据重跑”的说明下载并执行 `prepare`。

## 查看结果

| 文件 | 内容 |
| --- | --- |
| `data/splits/audit.json`、`manifest.csv`、`patients.csv` | 数据版本、患者分组、切片路径、掩膜面积、异常与校验值。折号 −1 为独立测试 |
| `data/splits/overlays.png` | 三张训练切片的原始标注和同步增强对照 |
| `runs/<组>/F<折>/` | 运行环境、训练配置、每轮损失和指标、固定验证切片对照图，图中从左至右依次是原图、标注、预测 |
| `weights/` | 五组主实验和基准组其余四折的末轮权重 |
| `results/validation/` | 每次验证的分数、患者折外预测、后处理选择、扰动和耗时实验 |
| `results/release.json` | 锁定的模型、配置、验证记录与权重 SHA-256 |
| `results/test/comparison.csv` | 五组未过滤结果与最终方案 `published`，分数取值 0 到 1 |
| `results/test/paired.csv` | 患者配对差值，比较方向按列名中左侧减右侧 |
| `results/test/<组>/` | 分组指标、患者与切片明细、原尺寸二值预测掩膜 |
| `results/cases/` | 案例原图、各组掩膜、标注、错误分析与预测熵，`*-input.png` 用于上传 |
| `results/summary.json` | 网页图表和案例索引。所有指标通过实验导出 |

```python
# 解出每一张预测掩膜。ids 与 manifest.csv 的 id 字段一一对应。
import numpy as np
with np.load("results/test/published/masks.npz") as p:
    ids = p["ids"]
    masks = np.unpackbits(p["masks"], axis=-1, count=int(p["width"]))
print(ids[0], masks.shape)
```

## 从原始数据重跑

以下步骤只在需要重训时执行。在根目录下载 [Brain MRI segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) 第 2 版原始压缩包。若已有 `data/raw/lgg.zip`，直接从 `prepare` 开始。首次运行前确保有足够空间存放压缩包、解压文件和归一化缓存。

```bash
# 下载公开数据，原始 ZIP 的 SHA-256 在准备阶段核验
mkdir -p data/raw
curl -fL --speed-time 30 --speed-limit 1 https://www.kaggle.com/api/v1/datasets/download/mateuszbuda/lgg-mri-segmentation -o data/raw/lgg.zip
.venv/bin/python -m src prepare

# 使用新的输出目录保护随包交付的权重和结果，同一终端依次运行
export FLAIR_OUTPUT="$PWD/reproduced"
.venv/bin/python -m src train --device mps --group C --debug
.venv/bin/python -m src train --device mps
.venv/bin/python -m src validate
.venv/bin/python -m src freeze
.venv/bin/python -m src evaluate
.venv/bin/python -m src export
.venv/bin/python -m src.verify
# 恢复使用随包权重
unset FLAIR_OUTPUT
```

- Apple GPU 使用 `mps`。也可使用 `cpu`，或在已安装相应 PyTorch 的设备上使用 `cuda`。开发时可单独运行 `train --group C --fold 0`。正式训练每轮保存 `last.pt`，再次执行同一命令会跳过已完成任务并恢复中断任务。调试模式只拟合训练集的六张切片，输出单独存放。
- 公共超参数与组间差异位于 `configs/default.yaml`。要更换配置，使用新的输出目录并在子命令之前指定 `--config 文件路径`。数据划分和缓存由各输出目录共享。重新分组请使用单独的项目副本。随机种子固定，跨设备浮点计算仍可能造成差异。
- `validate` 仅用开发集完成选择。`freeze` 固化选择并校验权重。`evaluate` 核对发布记录后评估独立测试集。`export` 生成网页数据。`python -m src.package` 在复核后打包到 `dist/FLAIR-Lab.zip`，排除原始数据目录、缓存、虚拟环境及用户推理目录。

## 第一轮实验口径

- 原始压缩包有两份相同目录。校验清单后只取一份，按真实患者标识分组。110 人共 3,929 对切片。测试集 16 人、488 张，F0 验证集 19 人、724 张，其余 75 人、2,717 张用于主实验训练。仅训练组使用随机变换。全黑且无前景的原始切片保留在评估中，单图上传时会提示选择有效切片。
- 原始三通道按索引 1 读 FLAIR。非零像素第 1 至 99 百分位归一化。GPU 吞吐测试后采用 96×96、批量 32、18 轮、AdamW、初始学习率 0.002、余弦衰减。恢复到原分辨率再以 0.5 切分。缩小输入有丢失细小边界的风险。
- C 为四级 U-Net，初始宽度 8，采用增强和等权 BCE 与批次 Soft Dice 损失。A 关闭增强，B 只用 BCE，D 增加注意力门，E 将初始宽度减为 4。五组主实验共用 F0 验证。另训练 C 的四折，选择网页模型时只比较五个 F0 的患者平均 Dice，同分选参数更少者。面积筛选按同一指标定值，同分取较小面积。
- 每人先累加其所有切片的 TP、FP、FN，再计算 Dice 和 IoU，最后对有阳性标注的患者等权平均。空标注切片产生的误报仍计入。双空的切片重叠分数记作空值。精确率和召回率分母为零时不参与各自均值，明细保留有效数量。ROC 和 PR 汇总所有测试像素，以 65,536 档概率近似，AP 按召回率增量加权。患者排名与单张切片排名分开，病例代表图取该患者标注面积最大的切片。
- 推理时延在 CPU、单张、预热 10 次之后测 100 次。端到端包括解码、网络和 PNG 编码，不含 HTTP。网页现场显示的是这次请求的后端耗时。预测熵只描述预测概率的不确定程度。

## 来源与用途

公开数据和本项目中的衍生切片来自 Mateusz Buda 的 [Brain MRI segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)，原始影像来自 TCIA 的 TCGA-LGG，数据卡标注 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。图像经过 FLAIR 通道提取、对比度调整及预测叠加，衍生样例沿用该许可。第一轮模型从随机初始化训练，第二轮从第一轮 D0 的权重继续训练。结构参考 [U-Net](https://arxiv.org/abs/1505.04597) 与 [Attention U-Net](https://arxiv.org/abs/1804.03999)。
