# Scheme C · 运动想象 EEG 独立复现实验

## 在本机运行

用 PyCharm 打开包含本文件的整个文件夹。选择解释器 `D:\miniconda3\envs\cxqbci_rtx5060\python.exe`，直接运行根目录下的 `main.py`。无需填写参数。也可在本文件夹的 PowerShell 中运行以下命令。

```powershell
& 'D:\miniconda3\envs\cxqbci_rtx5060\python.exe' .\main.py
```

默认执行 BCI IV 2a 和 ZJU-MI4 两个库、每库两个方向。每次创建全新的 `runs/<时间戳>/`，仅从 `data/` 读取实验原料。旧项目、历史 H5、预训练权重和旧结果均无需放在运行路径中。随项目保留的 `runs/validation/` 是实测记录，移走它也可以从头训练。

已在当前机器使用 Python 3.10.22、PyTorch 2.7.1+cu128、RTX 5060 Laptop GPU。现有解释器已装好依赖。如在另一台 Windows 机器上使用新建的 Python 3.10 环境，可先执行 `python -m pip install -r requirements.txt`。CPU 路径未做完整复验。建议预留约 25 GB 可用磁盘空间。运行过程中保留日志，部分协方差计算可能数分钟没有新输出。

| 操作 | 命令 |
|---|---|
| 只检查环境和原始文件 | `python main.py --check` |
| 两库从头运行 | `python main.py` |
| 单独执行某一库 | `python main.py --dataset BCI` 或 `python main.py --dataset ZJU` |
| 中断后续跑 | `python main.py --resume 运行目录名`，把运行目录名换成终端打印的时间戳 |
| 成功后仍保留大型过程数组 | `python main.py --keep-intermediate` |

续跑校验原始数据、源码和环境版本，利用同一目录中已经完成的阶段。若程序在写入文件时被强制中止，文件损坏时建议重新启动全新一轮。默认在汇总成功后清理本轮可再生成的临时数组，保留训练出的前置模型、标签、完整重构 EEG、逐试次预测及结果表。请勿把整个运行目录当作可以公开发布的匿名数据，其中有人员标签、模型与原始数据衍生信息。

## 数据与评估口径

| 数据 | 原始文件与三秒截取方式 | 两个方向 |
|---|---|---|
| BCI IV 2a | 9 人的 18 个 GDF 和对应的官方标签 MAT。排除拒绝试次，保留 22 个 EEG 通道，从提示后 0.5 秒起取 750 点。按原实验做实傅里叶坐标数值往返 | BCIT 为 T 训练、E 留出，BCIE 为 E 训练、T 留出 |
| ZJU-MI4 | 9 人的 s1 与 s2 共 18 个 calibration MAT。保留 62 个 EEG 通道，截取原始第 384 至 1151 点，从 256 Hz 重采样至 250 Hz。索引从 0 开始 | ZJUT 为 s1 训练、s2 留出，ZJUE 为 s2 训练、s1 留出 |

前置模型在源录制内部按六个分块产生折外预测。卷积、时空及协方差等 16 个分支的参数在每个方向重新训练。双向是两个独立拟合实验。保护随机种子为 104729、130363，普通任务 CNN 的训练种子为 3801、3802、3803。原始 EEG 和重构 EEG 分别训练相同下游结构。两个保护种子共用原始对照结果。

**主任务准确率**取跨录制、第 3 至 6 块的正确数之和除以查询数之和。按两个方向、两次保护和三次 CNN 训练汇总。第 5 至 6 块的补充结果单列。任务变化采用重构减原始，单位是百分点。

**身份识别**按单试次计算。同录制以留出录制第 3、4 块登记，第 5、6 块查询。跨录制以源录制登记，另一录制第 3 至 6 块查询。按原报告在每库全部方向、种子和识别器中分别取最大值。严格低于 15% 才通过，按整数命中判断。总表还纳入原报告的动作及判决、联合拆解检查，可在分项表按“来源”筛选纯波形识别。检验范围限于已实现的识别器。

## 代码与输出

| 文件 | 作用 |
|---|---|
| `main.py` | 检查原始输入，依次运行独立进程，记录日志和环境，最后汇总 |
| `engine/core.py`、`bci.py` | 读取原始数据、标签、时段和分块 |
| `engine/front114.py`、`cpu114.py`、`fusion.py` | 训练四个卷积分支、十二个其他分支，重新拟合融合、校准和分差校正参数 |
| `engine/carrier98.py`、`work98.py`、`late98.py` | 从当轮 EEG 计算基础保护所需的频带系数、相位和方向参数，并生成进入强保护的数据 |
| `engine/joint.py`、`release.py`、`readout.py` | V101 强保护、方案 C 的 β 调节、逆变换及动作读回核验 |
| `engine/cnn_fixed.py`、`downstream.py` | 普通任务 CNN 和原身份网络，原始组与保护组各自训练 |
| `engine/attacks.py`、`audit.py`、`evaluation/` | 原身份识别器、分频段及联合识别、逐项命中核算 |
| `engine/report.py` | 从本次预测汇总成绩 |
| `compare.py` | 可选的历史核对工具，主实验不调用 |

每轮查看 `runs/<时间戳>/summary.txt` 和 `Scheme_C_Summary.csv`。详细核对用 `CNN_Task_Results.csv`、`Identity_Results.csv`。完整两库应有 72 行任务记录和 2,832 行身份记录。它们包含重复种子、方向和多种评测口径，不能理解为独立的被试数或分类器数。

`waveforms/<方向>_<保护种子>_0.npy` 为训练波形，`_1.npy` 为留出录制的第 3 至 6 块。数组按试次、电极、750 点排列，单位与原程序一致。标签在 `inputs/BCI0.npz`、`BCI1.npz`、`ZJU0.npz`、`ZJU1.npz` 中，0 和 1 表示第一和第二次录制。读取留出标签要按方向选录制并筛选 `run >= 3`。每次运行保存 `manifest.json` 与 `run.log`，成功写入 `COMPLETE`。

如希望把新运行和旧归档单独比较，可在运行结束后执行以下命令。第二个路径只由核对工具读取。

```powershell
python compare.py .\runs\运行目录名 'D:\PythonProject\Scheme_C_EEG_Experiments'
```

历史对照的差异见 `runs/validation/comparison/` 和 `VALIDATION.md`。原始数据、前置得分、动作判决和最终分类结果分别检查。随机种子固定后，数值分解、浮点精度和计算环境仍可能影响最终波形。
