# Foundation4D 四任务复现工程

按 arXiv:2610.30340v1 的公开方法说明，独立实现几何、三维检测、语义占用和 Gaussian 场景重建。数据使用 NVIDIA PhysicalAI Autonomous Vehicles。缺少的二维语义标签由 SegFormer-B5 教师离线生成。原有 ONCE 课题工程保留在另一个目录和仓库。

代码已搭建并进行静态检查。遵照用户要求，模型导入、单元测试、CUDA 渲染、下载、补标及训练均留在服务器执行，目前没有训练权重或真实数据运行结果。逐项对应关系与公开信息不足之处见 [复现说明](reproduction.md)。

## 先下载少量数据

服务器目前可见 GPU 0、1、2，均为 RTX 3090 24GB，驱动 570.133.20。默认使用 3 个进程。数据磁盘采用 `/home/user/DataDisk/Foundation4D`。

先将本项目源码 ZIP 解压到该数据盘，或在有权限的 GitHub 登录环境克隆：

```bash
mkdir -p /home/user/DataDisk/Foundation4D
cd /home/user/DataDisk/Foundation4D
git clone https://github.com/LewisToume/foundation4d-paper-reproduction.git
cd foundation4d-paper-reproduction
conda create -n foundation4d python=3.11 -y
conda activate foundation4d
export HF_HOME=/home/user/DataDisk/Foundation4D/cache/huggingface
export TORCH_HOME=/home/user/DataDisk/Foundation4D/cache/torch
export TORCH_EXTENSIONS_DIR=/home/user/DataDisk/Foundation4D/cache/torch-extensions
pip install 'physical_ai_av[f4d]==0.2.3' 'huggingface_hub[cli]'
hf auth login
```

在 Hugging Face 网页接受并取得这两个数据集的访问权限：

- [PAI 原始数据](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
- [Foundation4D 评测标签](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-Foundation4D)

下载命令默认选择官方训练划分的 4 个片段、验证划分的 1 个片段，排除全部 Foundation4D 测试片段。先查看预计大小：

```bash
python -m foundation4d.download --output data/pai-small --plan-only
python -m foundation4d.download --output data/pai-small --max-gb 8
```

通过官方 SDK 对 ZIP 执行 HTTP 范围读取，提取选中片段的六路视频、帧时间戳、LiDAR、离线位姿和三维框，标定只读取小型 Parquet。不会请求下载整个 20GB LiDAR 数据块。`--max-gb` 约束预计提取文件总量，网络的索引/缓存块读取和磁盘缓存会额外占用空间，实际传输量无法由该数值严格保证。模型权重、PyTorch 与后续标签也在这 8GiB 之外。

若预计量超出上限，减少片段数：

```bash
python -m foundation4d.download --output data/pai-tiny --train-clips 2 --val-clips 1 --max-gb 8
```

`manifest.json` 记录下载路径和数据版本，重复执行会复用已提取文件。下载器尚待获得数据权限后在服务器验证。原始数据库、标签或权重均未上传 GitHub。

## 服务器安装与补标

```bash
bash scripts/setup.sh pai
python -m foundation4d.prepare --source data/pai-small --config configs/3090.json --seconds 6 --fps 2
python -m foundation4d.label --source data/pai-small --config configs/3090.json --device cuda
```

环境采用 PyTorch 2.7.1 / torchvision 0.22.1 / CUDA 12.8。Gaussian 分支使用 gsplat 1.5.3 的 F-theta UT/Eval3D 渲染，需要服务器可用的 CUDA 编译工具链和 `nvcc`。`nvidia-smi` 显示的是驱动支持的 CUDA 版本，请额外执行 `nvcc --version` 确认编译器。

原始片段仍完整保存为 20 秒视频。默认预处理只抽取前 6 秒、2Hz 的图像，减小教师推理和标签体积。每条序列的时间戳、内外参、点云及三维框保存在 `prepared/<clip>/`。深度标签来源为跨扫描静态聚合与目标运动补偿后的 LiDAR，二维语义来源为公开教师 `nvidia/segformer-b5-finetuned-cityscapes-1024-1024`，语义置信度阈值为 0.7。目标框、ID 和速度直接来自 PAI 的离线轨迹数据。

占用标签按观测表面体素化。空闲监督来自最近扫描的 LiDAR 射线，未观测区域保留未知。教师的类别输出与数据来源均记录在 `label_provenance.json`。

## 在服务器检查后训练

```bash
python -m pytest -q
python tools/server_smoke.py --data data/pai-small --config configs/3090.json --gpu-render
```

单元测试使用缩小的随机参数模型，CUDA 测试包含 F-theta 渲染反向传播。实际配置检查冻结图像编码器以在单卡上检查时空骨干和四任务梯度，并记录 `runs/server_smoke.json` 的显存。上述检查当前都未执行。`server_smoke.py` 不会产生正式训练检查点。

先训练几何、检测和占用，再进行时间阶段、高斯头热身和联合阶段：

```bash
export CONFIG=configs/3090.json DATA_ROOT=data/pai-small
NPROC=3 STAGE=perception RUN=runs/perception STEPS=2000 bash scripts/train.sh
NPROC=3 STAGE=temporal RUN=runs/temporal STEPS=500 INITIALIZE=runs/perception/last.pt bash scripts/train.sh
NPROC=3 STAGE=gaussian RUN=runs/gaussian STEPS=100 INITIALIZE=runs/temporal/last.pt bash scripts/train.sh
NPROC=3 STAGE=joint RUN=runs/joint STEPS=200 INITIALIZE=runs/gaussian/last.pt bash scripts/train.sh
```

`scripts/pilot.sh` 依次执行准备、补标、服务器检查及以上四个阶段。小规模配置用于验证训练链路，5 条片段无法替代原文的大规模训练与泛化实验。

训练使用 BF16、每卡一个窗口、梯度累积、梯度检查点和 ZeroRedundancyOptimizer 分片 AdamW 状态。各阶段保存 `last.pt`、`config.json`、`metrics.jsonl` 和 `validation.jsonl`。分片保存时所有 rank 必须参与。恢复同阶段可设置 `RESUME=runs/perception/last.pt`。跨阶段使用 `INITIALIZE` 并按新阶段初始化优化器。

## 毕设几何与三维检测配置

`configs/thesis.json` 采用预训练 DINOv2 ViT-L/14，初始冻结编码器，输入与深度输出均为 518×518。聚合保留 37×37 token 网格，执行 16 组图像内及跨相机/跨时间注意力。二维 RoPE 的基础频率 100 和 QK 归一化取自 VGGT 参考配置。

- Rig/Ego 各用独立的 4 层 Transformer 和 7 维位姿回归，使用 2048 维拼接特征与 4 轮反馈细化。
- 深度、辅助点图与语义各用四级 DPT，从第 4、8、12、16 组获取特征。输出分别为 2、4、21 通道。
- 四尺度 FPN 结合图像特征和上下文特征，3D 检测使用 900 个查询和 6 层 256 维解码器。8 个自注意力头、512 维 FFN、0.1 dropout 和每尺度 4 个采样点为复现初值。

此配置训练几何与三维检测，推理接入已有的位姿图优化和离线跟踪。做边界与远距离深度实验时，建议在 518×518 网格重新生成 LiDAR 投影标签。毕设结构使用新的参数形状，使用 DINOv2 预训练初始化后开始新的训练。

```bash
CONFIG=configs/thesis.json DATA_ROOT=data/pai-small NPROC=3 RUN=runs/thesis bash scripts/train.sh --lr 1e-4
```

## 原文配置与 3090 配置

| 参数 | `paper.json` | `3090.json` |
|---|---|---|
| 图像编码器 | 预训练 DINOv2-L/14，1024维 | 相同 |
| 聚合层数 | 16组，每组图像内＋相机/时间注意力 | 相同 |
| 输入 / 密集输出 | 1036 / 518 | 518 / 259 |
| 聚合网格 | 37×37 | 18×18 |
| 检测查询和层数 | 900 / 6 | 相同 |
| 占用体素 | 0.2m | 0.4m |
| Gaussian 来源采样 | 每像素 | 每4像素取样 |

3090 配置还将 DPT 中间通道设为128。所有任务及其连接关系保留，改变的计算规模明确记录在配置中。显存与吞吐尚待服务器实测。完整原文配置需要更多显存和训练数据。

## 评估与整段推理

```bash
python -m foundation4d.evaluate --data data/pai-small --checkpoint runs/joint/last.pt --output runs/joint/validation.json
python -m foundation4d.infer --data data/pai-small --clip 实际片段UUID --checkpoint runs/joint/last.pt --output runs/clip --gaussians
```

推理只读取图像、时间戳和相机标定。输出深度、三维点图、语义占用、检测、自车轨迹、目标轨迹，以及逐窗口的 Gaussian 参数和渲染图。Gaussian 推理使用预测位姿和目标轨迹，训练使用参考位姿和轨迹。

开发评估输出深度 AbsRel、RMSE、δ1 与距离分组，以及已标注占用表面的语义 mIoU和同类别2m中心召回诊断。完整官方检测 AP、轨迹榜单分数和完整空闲空间占用指标需要接入各自的原版评价协议，当前没有宣称实现这些榜单分数。

需要导入公开测试标签时，可另建少量测试集：

```bash
python -m foundation4d.download --output data/pai-eval --train-clips 0 --val-clips 0 --test-clips 1 --max-gb 8
python -m foundation4d.prepare --source data/pai-eval --config configs/3090.json --seconds 6 --fps 2
python -m foundation4d.evaluate --data data/pai-eval --split test --checkpoint runs/joint/last.pt --output runs/joint/pai-test.json
```

官方发布的深度存储为沿射线距离，导入时乘单位射线的 Z 分量变成相机 Z 深度。公开占用缺失体素的语义是未知空间，导入时不会自动赋值为空闲。测试标签导入同样尚待真实服务器验证。

## 参考

- [Foundation4D 原文](https://arxiv.org/abs/2610.30340)，对应 v1。
- [NVIDIA Foundation4D 项目页](https://research.nvidia.com/labs/sil/projects/foundation4d/)。
- [官方 PAI SDK](https://github.com/NVlabs/physical_ai_av)，本工程按0.2.3 API编写。
- [NCore 官方 PAI 转换器](https://github.com/NVIDIA/ncore/tree/main/tools/data_converter/pai)，用于核对离线标定、Draco 和目标框字段。
- [gsplat 1.5.3 文档](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html)。
- [SegFormer-B5 教师](https://huggingface.co/nvidia/segformer-b5-finetuned-cityscapes-1024-1024)。
