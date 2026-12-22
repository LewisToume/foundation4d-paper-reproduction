# Foundation4D 道路几何与三维检测复现

默认实验使用 **Waymo Open Dataset · Perception v1.4.3** 的五相机图像，联合训练自车位姿、相机相对位姿、深度、点图和三维检测。有相机全景标注时，语义头也参与监督。输入训练数据可以从官方存储桶按片段获取。[Waymo 数据入口](https://waymo.com/open/)

## 服务器上跑通两个片段

在现有 Git 工作目录执行 `git pull --ff-only`。以下命令从仓库根目录运行。所有相对路径都在该目录下，建议将仓库存放于服务器的数据盘。下载需要安装 Google Cloud CLI，并使用在 Waymo 页面获准访问 **Perception** 的同一个 Google 账号。[Google Cloud CLI 安装](https://cloud.google.com/sdk/docs/install)

```bash
conda activate foundation4d
export HF_HOME=/home/user/DataDisk/Foundation4D/cache/huggingface
bash scripts/setup.sh
gcloud auth login --no-launch-browser
python -m foundation4d.download_waymo --plan-only
python -m foundation4d.download_waymo
bash scripts/waymo_prepare.sh --max-frames 24
```

默认从官方 training 和 validation 各选一个完整 TFRecord。计划会列出文件名和大小，两者合计超过 4 GiB 时停止下载。转换默认隔一帧取一帧，每段最多保留上述命令指定的 24 帧。限制帧数只减少转换时间和派生数据量。训练需要额外的磁盘空间保存环境、权重和检查点。若下载返回 403，请核对 Waymo Perception 访问授权以及 `gcloud auth list` 的活动账号。

转换脚本在单独的 Python 3.10 环境中读取 TFRecord；训练沿用 Python 3.11 的 PyTorch 环境。若已有数据，把单段 TFRecord 放入 `data/waymo-raw/training/` 和 `data/waymo-raw/validation/` 即可跳过下载。转换会列出每段的有效深度像素、语义标注视图、二维框及三维框数量。训练和验证按完整 segment 划分。

```bash
python -m pytest -q tests/test_waymo.py
python tools/server_smoke.py --data data/waymo --config configs/waymo-3090.json
CONFIG=configs/waymo-3090.json DATA_ROOT=data/waymo NPROC=3 WINDOW=2 STEPS=20 RUN=runs/waymo-pilot bash scripts/train.sh --lr 1e-4
python -m foundation4d.evaluate --data data/waymo --window 2 --checkpoint runs/waymo-pilot/last.pt --output runs/waymo-pilot/val.json
python -m foundation4d.infer --data data/waymo --clip "$(head -n 1 data/waymo/val.txt)" --window 2 --overlap 1 --checkpoint runs/waymo-pilot/last.pt --output runs/waymo-pilot/clip
```

单卡检查会执行真实样本的一次前向和反向并记录显存；20 步实验用于检查数据、训练、保存、评估和推理整条链路。训练显卡数按服务器实际可见设备设置。推理输出米制深度、点图、语义类别、三维检测、自车轨迹和目标轨迹。若训练集语义标注视图数为零，语义预测没有监督依据。

## 配置与实验口径

| 项目 | `configs/waymo-3090.json` | `configs/waymo.json` |
|---|---|---|
| 图像编码器 | DINOv2 ViT-S/14，384 维 | DINOv2 ViT-L/14，1024 维 |
| 图像及监督分辨率 | 252 × 252 | 518 × 518 |
| 时空聚合组数 | 8 | 16 |
| 三维检测查询 / 解码层数 | 300 / 6 | 900 / 6 |
| 相机、检测、语义 | 五相机、四类检测、28 类相机语义 | 同左 |

两套配置均冻结预训练编码器，包含独立的 Rig/Ego、DPT 和投影采样检测头，支持 perception、temporal 两个训练阶段。Waymo 版本覆盖几何、检测与序列跟踪。占用和 Gaussian 延续原 PAI 实验路径。单卡 24 GiB 应先使用小配置记录实测峰值；完整配置的资源需求尚待验证。

扩大实验时，同时调整下载的 `--train-clips`、`--val-clips` 和 `--max-gib`。正式训练应增加独立驾驶片段并保存片段列表和配置。如果变更采样或分辨率，指定新的预处理目录，例如：

```bash
bash scripts/waymo_prepare.sh --config configs/waymo.json --output data/waymo-518 --stride 2
CONFIG=configs/waymo.json DATA_ROOT=data/waymo-518 NPROC=3 WINDOW=2 RUN=runs/waymo-full bash scripts/train.sh --lr 1e-4
```

## 坐标、标注与评估

- 视图顺序为 FRONT、FRONT_LEFT、FRONT_RIGHT、SIDE_LEFT、SIDE_RIGHT。预处理使用各自原始尺寸和 OpenCV 畸变参数同步校正 RGB、像素标签和二维框。针孔投影与反投影共享内参和像素中心约定；车辆前、左、上转换为光学右、下、前。[官方标定与图像格式](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/dataset.proto)
- 自车时间取前相机中央曝光时刻。以官方相机位姿和速度外推至各自中央曝光时刻，构建位姿监督。检测用模型预测的自车运动修正各相机采样时差；真实轨迹仅用于监督。相机以单一中心位姿建模，快速运动时仍有逐行曝光误差。
- 取五个激光雷达第一回波，使用官方点云转换及每点最多两路图像对应关系。深度为相机光轴 Z，同像素取最近正深度，空像素忽略。标签来自单次扫描。远距离和目标边界报告需要同时记录有效像素数。[官方点云工具](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/utils/frame_utils.py)
- 三维框采用处于配置检测范围内、具有可见相机和 `camera_synced_box` 的标注。类别索引 0–3 对应 vehicle、pedestrian、sign、cyclist；保存车体系中心、长宽高、航向、平面速度和片段内稳定 ID。速度缺失时仅屏蔽速度损失。二维辅助头读取原生相机框。[官方框定义](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/label.proto)
- 全景标签按每张图的 divisor 解码，Waymo 官方语义 ID 1–28 映射到模型 0–27，未定义、未标注和校正后的图像外区域记为 255。转换时若整个划分缺少全景标注，会输出提示。[官方语义类别](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/camera_segmentation.proto)
- 验证输出有 LiDAR 回波像素上的 AbsRel、RMSE、δ1，分 0–30、30–50、50 米以上统计，并报告相机可见目标的同类 2 米中心召回诊断。该召回允许多个真值关联同一预测，不能作为 Waymo 官方 AP/APH。两个片段也不足以报告泛化性能。

原始 PAI 实验的配置、安装和四任务流程见 [PAI 操作说明](docs/pai.md)。论文方法与工程实现的对应关系见 [复现说明](docs/reproduction.md)。
