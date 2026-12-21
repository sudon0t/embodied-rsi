# Embodied RSI

面向具身智能的递归自我改进：基于自主反馈的智能体 Harness 迭代优化

在随机障碍网格上训练拾取策略。给定相同专家查询和梯度更新预算，结构化失败反馈与历史收益能否比随机选择训练配置更有效？

策略执行 → 训练集失败诊断 → 提议采样配置 → 复制策略并训练 → 开发集配对比较 → 继承或回滚。外层更新规则由人编写，不具备任意重写自身的能力。

[实验协议](docs/protocol.md) · [独立评估与消融](docs/evaluation.md) · [开发集分析](docs/controls.md) · [相关研究](docs/related_work.md)

## 主要结果

同样的训练和验证预算下，反馈搜索 D 在 512 个独立同分布布局上平均成功率为 **76.48%**，比随机搜索 C 高 **14.34 个百分点**；在 512 个密集障碍布局上为 **64.80%**，比 C 高 **10.43 个百分点**。两项比较的五个配对种子方向均一致。均值是对训练种子取平均，所有方法使用同一批布局。

去掉结构化诊断打分后，IID 均值降低 15.94 个百分点。去掉历史项后，均值降低 3.59 个百分点，但差异全部来自种子 97，另外四对最终权重完全相同。实验支持该任务上的定向采样，不足以证明改进器能够稳定地自我提升。

![六组成功率与逐种子差值](results/analysis/performance.svg)

## 快速验证

在仓库根目录运行，需要 Git 和 Python 3.10 以上。已测 Windows x64、Python 3.10.21、PyTorch 2.14.1+cpu，单 CPU 线程，不需要数据下载。新环境可用 `python -m pip install -r requirements.txt`；未验证干净安装。已安装相应 PyTorch 时跳过安装。

```powershell
python -m unittest -v
python run.py --group D --out runs/demo
python run.py --group D --out runs/demo --resume
python run.py --group all --out runs/single
python summarize.py runs/single runs/single-report
```

`--group A` 为固定基线，B 为固定回放，C 为随机搜索，D 为完整方案，E/F 分别去掉结构诊断打分和历史项。默认 `--seed 11`，可选 `--device cuda`（仅做过预实验）。每个输出根目录使用一个种子；`summarize.py` 面向同一种子的六组。新运行拒绝覆盖已有目录；恢复需要相同配置和源码，从最近完整轮继续。`--patience 2` 表示连续两次拒绝即停，默认关闭。只加载自己生成的检查点。

7×7 网格上，智能体可四向移动或原地拾取，24 步内在物体处拾取才算成功。MLP 输入为 3×3 障碍图、相对目标位移和到达标记。标签由全图 BFS 生成，评估不调用规划器。策略没有记忆，相同局部观测可能需要不同动作。

## 独立评估与复现

**推荐：只核验数据并重建图表。** 读取六组训练日志和记录的动作序列，不需要检查点，不运行策略、专家或优化器。输出 7 份 CSV、4 份 SVG。动作编码与分析口径见[结果说明](docs/evaluation.md)。

```powershell
python analyze.py results/controls results/holdout runs/evaluation-report
```

**从头复现完整实验。** 需要一个新的输出目录。使用冻结的 [study.json](configs/study.json)；依次训练 A–D、E–F，核验全部 30 个检查点，再对每个最终模型执行 IID、OOD 各一次。不要把复现结果写入已发布的原始目录。中断时只对对应的训练命令追加 `--resume`。

```powershell
python study.py controls --out runs/full
python study.py ablations --out runs/full
python holdout.py runs/full
python holdout.py runs/full --out runs/full-holdout
python analyze.py runs/full runs/full-holdout runs/full-report
```

`holdout.py` 不带 `--out` 时只做核验；指定输出时拒绝覆盖已有目录。评估环境的 Python、PyTorch 版本必须与该批训练记录一致。六组日志统一保存在 `results/controls/<组>-<种子>/log.json`，模型文件仅保留在本地。独立测试执行后不再修改该版本的模型或选择规则。

## 正式对照：开发集

五个配对种子上，A、B、C、D 的平均保留成功率为 52.50%、65.47%、60.47%、72.66%。D−C 为 +12.19 个百分点。这些数据来自用于选模的开发集，不代表独立泛化性能。D 有两个种子在首轮后再次改善，另外三个没有。见[逐轮记录](results/controls/rounds.csv)和[配对结果](results/controls/paired.csv)。

![五种子开发成功率及样本标准差](results/controls/development.svg)

仅根据仓库中的原始日志核验和生成汇总，无需训练或权重：

```powershell
python compare.py results/controls runs/control-review --calibration results/calibration
```

从头复现使用已冻结的 [study.json](configs/study.json)，无需重新生成清单。训练程序检查布局、参数和源码摘要；下列命令不评估独立测试集。

```powershell
python study.py controls --out runs/reproduction
python compare.py runs/reproduction runs/report --checkpoints
```

中断后对同一训练命令追加 `--resume`。正式对照使用 `study.py` 而非单种子入口；它会把 IID 和 OOD 清单从可生成的训练布局中排除。正式运行日志位于 `results/controls/<组>-<种子>/log.json`，同目录的 `latest.pt` 仅保存在运行机器上。运行时间、Git 状态等元数据会随环境变化。

## 早期预实验（v1）

提交 `3164708` 对应的早期实现没有配对参照分支。128 个开发初态上，随机动作成功 8 次，行为克隆后 36 次。五轮后 A–F 依次成功 75、94、75、83、75、83 次。仅一个种子；六组均只接受首轮。详见[失败分析](docs/pilot.md)。不要使用 v2 代码覆盖这批原始记录。

![保留策略与候选策略的开发集成功率](results/pilot/development.svg)
