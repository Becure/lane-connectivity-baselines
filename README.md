# 车道段相邻是否意味着相连？

**Lane connectivity baselines on TopoAware-Bench** · Python 3.12 · NumPy · Pillow · CPU

两段并排车道的边缘只相隔 2 像素，却不直接相连。另一对车道段相隔 17 像素，反而首尾相接。这个项目在 [TopoAware-Bench 的 Conn 任务](https://github.com/chenxin-sdu/TopoAware-Bench/tree/d44dc6ef2ea873cecfbdea6a592cfdc391356683/dataset)上比较三种距离，检验测量位置怎样影响判断。输入是标有蓝绿两个目标的俯视图，正例指同一车道上首尾相邻的两段。

## 实验结果

55 个场景共 298 张有独立图名的标注图，每张只进入一次测试集。正例 137 张，负例 161 张。以下结果按全部折外预测汇总。

| 测量位置 | 正确张数 | 准确率 | 平衡准确率 | 漏判 | 误报 |
|:--|--:|--:|--:|--:|--:|
| 色块中心 | 139 | 46.64% | 49.70% | 17 | 142 |
| 最近边缘 | 245 | 82.21% | 81.20% | 43 | 10 |
| 最近端点（验证选参） | 270 | 90.60% | 90.22% | 20 | 8 |

平衡准确率是两类召回率的平均值。相对边缘法，端点法纠正了 41 个错误，新增了 16 个错误，净多答对 25 张。按场景对固定折外预测进行 10,000 次配对重抽样，差值为 9.02 个百分点，95% 百分位区间为 2.09 至 15.02 个百分点。该区间未计入重新训练带来的变化。

结果有适用范围。在蓝绿像素总面积最大的 74 张完整图中，边缘法漏判 11 张，端点法漏判 12 张。这个分组是观察错误后的补充分析。模型依赖已经标色的目标，不能直接用于实拍道路图。

## 复现实验

在项目根目录运行。建议使用独立虚拟环境。已测试 Windows、CPython 3.12.16、NumPy 2.3.5、Pillow 13.0.0。无需 GPU 或 API 密钥。

```bash
python -m venv .venv
```

Windows PowerShell 下运行 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 下运行 `source .venv/bin/activate`。也可直接使用虚拟环境中的 Python 可执行文件。

```bash
python -m pip install -r requirements.txt
python run.py --download
python analyze.py
python check_results.py
python direction.py
python verify.py
python demo.py
```

- **下载数据**。首次运行下载约 153 MB 的[固定版本 ZIP](https://codeload.github.com/chenxin-sdu/TopoAware-Bench/zip/d44dc6ef2ea873cecfbdea6a592cfdc391356683)，仅提取 Conn 图像和标注。已有该归档时，将下载命令替换为 `python run.py --archive "path/to/TopoAware-Bench.zip"`。数据已解压到 `data/dataset/` 后可以直接运行 `python run.py`。
- **独立检查**。`check_results.py` 使用 Python 标准库从本地特征表重新学习各折阈值，检查场景和帧号隔离、选参、预测与混淆矩阵。`verify.py` 比较本次生成的八张汇总表与 [reference/](reference/) 中的参考值。看到各项 `PASS` 即通过。请使用正常模式运行，保留断言检查。
- **交互演示**。双击生成的 `results/demo.html`，在“距离实验”中切换中心、边缘和端点，再到“失败案例”拖动阈值。网页使用四个本地案例，滑块只模拟单张图的预测。
- **快速重算**。首次提取像素后，用 `python run.py --quick` 读取 `results/features.csv`，随后再次运行 `python analyze.py`、`python direction.py`和两项检查。公开版在运行时生成逐图特征和标注，首次使用需先完成数据准备。

## 补充对照及逐折解释

主实验固定为距离不超过阈值判连接。额外运行 `python direction.py` 检查这一先验对各方法的影响。它读取 `results/features.csv`，训练时同时考虑两种判定方向，平局先选小于等于（le），再取较小阈值。大于（gt）与 le 互补，缺色始终判负。验证集仍只选端部比例，测试只计分。该事后分析不替换主结果。

- 五轮中心法均选 gt，BA 从 49.70% 变为 67.89%。边缘和端点法均保留 le，逐图预测不变。参见 [方向汇总](reference/direction.csv) 和 [逐折规则](reference/direction_folds.csv)。本地逐图结果为 `results/direction_predictions.csv`。
- 55 个场景含 79 个不同时间戳。297 张完整图中，负例和正例的中心距离中位数分别为 222.23 和 318.19 像素。脚本会打印这些数值。
- 端点法相对边缘法在五折的 BA 分别提升 20.14、10.00、8.06、0.65、6.80 个百分点。全体 BA 由合并的混淆矩阵计算。缺色图两法都判对。对完整图按总标色面积事后分组，面积不超过 44,672 像素的 223 张净增 24 张正确判断，余下 74 张中漏判由 11 增到 12，误报由 2 减到 0，净增 1 张。分组不能证明因果。

## 方法和参数

1. `load_rows` 合并同一场景和图名下的一条同标签重复记录。整场景分入 5 折，优先把图片较多的场景放到当前图片最少的折。第 k 轮测试折为 k，验证折为 (k + 1) mod 5，另 3 折用于训练。
2. `extract` 提取纯绿和纯蓝像素。`summarize` 计算中心、四邻域边界和主轴两端的位置。端点由投影跨度两端各 q 比例内的像素坐标取均值得到。`nearest` 在四个端点配对中取最短欧氏距离。缺色的 1 张图用超出图像对角线的 2000 像素标记，统一判为负例。
3. `fit` 枚举候选阈值，训练集平衡准确率最高者胜出。距离不超过阈值即预测连接。验证集在 5%、2%、10% 中选择端部比例，同分按此顺序取首项。测试折仅用于评估。表中的 `endpoint` 使用验证选择，`end02` 等行是固定比例对照。
4. 划分与拟合均为确定性计算。`analyze.py` 的场景重抽样固定 NumPy 随机种子为 2026。

## 文件与结果对应关系

| 文件 | 内容 |
|---|---|
| [run.py](run.py)、[thresholds.csv](reference/thresholds.csv) | 像素测量、阈值学习、五折选参，论文表 2 |
| [summary.csv](reference/summary.csv)、[by_fold.csv](reference/by_fold.csv) | 主结果、各折表现与固定比例对照，论文表 3、5、6 |
| [analyze.py](analyze.py)、[comparison.csv](reference/comparison.csv) | 场景配对分析与区间，论文表 4 |
| [complete_only.csv](reference/complete_only.csv)、[area.csv](reference/area.csv) | 缺色敏感性分析和面积分组，论文表 8 |
| [direction.py](direction.py)、[direction.csv](reference/direction.csv) | 训练集选择阈值方向，论文表 7 |
| [demo.py](demo.py)、[viewer.html](viewer.html) | 从本地预测和图像生成交互网页，案例对应图 1、3，图 2 使用图 1 左侧案例 |

## 数据来源与许可

数据来自 [Chen 等人的 TopoAware-Bench](https://doi.org/10.1109/ICASSP55912.2026.11460714)，版本固定为 [d44dc6e](https://github.com/chenxin-sdu/TopoAware-Bench/tree/d44dc6ef2ea873cecfbdea6a592cfdc391356683)。仅使用 Conn 子任务，不使用上游模型的预测。

本项目代码采用 [MIT 许可证](LICENSE)。上游数据及第三方依赖各自的许可条件独立适用。仓库仅附汇总统计。原始图像、逐图标注、特征和包含原图的演示网页保留在本地，默认由 Git 忽略。
