---
name: model-perf-calc
description: 计算模型性能——训练侧 MFU（按用户指定参考文件口径，未提供则跳过）与推理侧"单层性能/x 极致"得分（从采集 kernel_details.csv 到生成《单层性能分析》格式的 Excel），最终分别向用户输出训练侧和推理侧性能结果。当用户要求计算/重算模型的训练 MFU、推理算子性能、单层性能分析 Excel 时使用。适用于昇腾 NPU（Ascend）profiling 数据。
---

# 模型性能计算（训练 MFU + 推理单层性能）

按以下步骤执行，顺序不可乱。所有输入（训练参考文件、profiling 数据）都向用户索取，
不要假设任何历史路径。

## 步骤 0：收集输入

先确认以下输入，缺失的用 AskUserQuestion 问用户：

1. **训练侧 MFU 参考文件**（必需确认，见步骤 1）；
2. **推理 profiling 数据**：每 rank 的 `kernel_details.csv`；若尚未采集，先走步骤 2.1 采集；
3. workload 信息：模型、层数/专家数、TP/PP、batch size、序列长度 S、输出长度 O、精度、
   prefill 还是 decode。

## 步骤 1：确认训练侧计算口径（必须先问用户）

用 AskUserQuestion 问用户：**训练侧 MFU 计算参考哪个文件？**

- 用户提供了文件（脚本 / 公式文档 / Excel）→ 先完整阅读该文件，严格按其公式计算训练 MFU。
- 用户未提供 → **跳过训练侧，不计算**，在最终输出中明确说明
  "训练侧未计算（未提供参考口径）"，只做推理侧。

### 训练侧计算要点

1. **先判断是否需要用卡**：如果参考文件是纯解析公式（分子只依赖模型结构参数：层数、隐藏维、
   专家数、top-k、词表、S、GBS；分母只依赖单步耗时、卡数、单卡峰值），则不需要用卡，
   结构参数从模型配置/性能 Excel 获取，单步耗时取训练日志稳态值或用户给定值。
   如果参考方法要求实测（如需要 profiler 计时），告诉用户需要用卡并等待。
2. 用脚本复现参考文件的公式；若参考文件自带自检用例（selftest 向量），
   **先跑自检确认复现逐位一致**，再代入实际参数。
3. 常见坑：
   - 分子口径：完整口径通常含 attention 的 O(S²) 项、Indexer/Score 网络、LM Head、
     可选 MTP 层，与 6×参数量×token 的简化口径差异显著，必须用参考文件的口径；
   - 重计算的重复 FLOPs 不计入分子，但计入耗时；
   - **分母的卡数 N 与单卡峰值 P_peak 必须指同一硬件单位**
     （例如"每物理卡 353.89 TFLOPS × 8 卡"与"每逻辑 die 353.89 × 16 die"结果差一倍）。
     参考文件没写明单位时，向用户确认，不要自行混用；
   - 在结果中显式标注全部代入参数和口径。

## 步骤 2：推理侧——从采集到 Excel 的完整流程

### 2.1 采集 profiling（生成 kernel_details.csv）

1. 推理侧开启 torch profiler，推荐配置：
   `torch_profiler_dir` 指向输出目录、`with_stack=false`（with_stack 有显著时间开销）、
   `with_flops=true`、`record_shapes=true`、`use_gzip=false`；
   ProfilerLevel.Level1 + AiCMetrics.PipeUtilization。
2. 跑目标 workload。**profiling 与无 profiler 基线分开跑**：吞吐/延迟数字用无 profiler
   基线，算子结构用 profiling，避免 profiler 开销污染。
3. 若进程退出前在线解析未完成（日志提示 use offline parsing interface），对每个 rank 执行：
   ```python
   from torch_npu.profiler.profiler import analyse
   analyse("<rank profiling 目录>")
   ```
4. 产物位置：`<torch_profiler_dir>/<rank 目录>/ASCEND_PROFILER_OUTPUT/kernel_details.csv`，
   每 rank 一个（同目录还有 operator_details.csv、op_statistic.csv 等）。

### 2.2 筛选计算算子

从每 rank 的 kernel_details.csv 中：
- 只保留 `Accelerator Core ∈ {AI_CORE, AI_VECTOR_CORE, MIX_AIC, MIX_AIV}` 的行
  （即计算算子，排除通信/调度类）；
- 需要的列：`Name`、`Duration(us)`、9 个 ratio 列，顺序固定：
  `aic_mac_ratio, aic_scalar_ratio, aic_mte1_ratio, aic_mte2_ratio, aic_fixpipe_ratio,
   aiv_vec_ratio, aiv_scalar_ratio, aiv_mte2_ratio, aiv_mte3_ratio`；
- 按 `Duration(us)` 降序排列。

### 2.3 生成《单层性能分析》格式 Excel（用自带脚本，无需模板）

直接用本 skill 自带脚本完成"筛选计算算子 → 排序 → 生成 Excel → 计算 score"，
**不需要任何旧表模板**，仅依赖 Python 3 标准库：

```bash
python <skill目录>/scripts/make_score_excel.py \
    <rank0目录>/ASCEND_PROFILER_OUTPUT/kernel_details.csv \
    [rank1 的 kernel_details.csv ...] \
    -o <输出目录>
```

- 每个输入 csv 生成一个 `<rank目录名>-score.xlsx`（自动取上级 rank 目录名，多 rank 不会互相覆盖）；
- stdout 逐行输出 JSON：算子条数、总耗时、score；多输入时最后一行是按耗时加权的多 rank 汇总得分；
- 脚本同时完成 2.2 的筛选/排序和 2.4 的 score 计算。

生成的 Excel 格式（Sheet1，第 1 行表头，数据从第 2 行，末行 SUM 汇总）：

| 列 | 内容 | 公式 |
|---|---|---|
| B | Name | 数据 |
| C | Duration(us) | 数据 |
| D~L | 9 个 ratio（顺序固定：aic_mac, aic_scalar, aic_mte1, aic_mte2, aic_fixpipe, aiv_vec, aiv_scalar, aiv_mte2, aiv_mte3） | 数据 |
| M | 耗时占比 | `=C行/$C$汇总行`（绝对引用汇总单元格，无固化常数，天然避免"忘换总耗时"的错） |
| N | max_ratio | `=MAX(D行:L行)` |
| O | 理论ratio | Duration≥10us 为 `0.8`；<10us 为 `/`（文本） |
| P | 性能比值 | O=0.8 时 `=N行/O行`；O=`/` 时为数值 `1` |
| Q | 算子单层性能 | `=P行*M行` |
| 末行 | 汇总 | `C=SUM(...)`、`Q=SUM(...)`；Q 汇总即单层性能总得分 |

workbook 已设 `fullCalcOnLoad="1"`，Excel 打开时自动重算公式。

**若运行环境没有 python**：按上表格式用任意可用工具（perl + zip、PowerShell 等）从零生成
同样的 xlsx 即可，关键点是 M 列用绝对引用或替换为新总耗时、公式列齐全、
设 fullCalcOnLoad；并用 2.4 的公式独立算一遍 score 做交叉校验。
用 PowerShell 写打包脚本（.ps1）时脚本内容里**不要出现中文路径**
（PS 5.1 按 ANSI 读取无 BOM 的 UTF-8 会乱码），中文文件名在 shell 侧再 mv。

### 2.4 计算推理 score 并交叉校验

口径（与 Excel 公式等价）：
```
对每个计算 kernel：
  Duration ≥ 10us:  score_i = max(9 个 ratio) / 0.8
  Duration < 10us:  score_i = 1
单层性能 score = Σ(Duration_i × score_i) / Σ(Duration_i)   # 应等于 Excel 汇总行的"算子单层性能" SUM
```
- **必须交叉校验**：脚本 stdout 打印的 score，与打开生成的 Excel 后末行"算子单层性能"
  SUM 值一致（允许末位浮点误差）。脚本内的 score 是独立计算的参考值，Excel 里的 SUM
  是公式重算值，两者一致说明 Excel 公式生成无误。
- 多 rank 时分别出每 rank score，并按 `Σ(各rank耗时×score)/Σ(各rank耗时)` 出汇总值。
- 该 score 是 kernel 级口径，不含 kernel 间隙/调度/通信等待，不能与 E2E 吞吐互相换算；
  decode 的 E2E 中算子时间占比可能很低，此口径建议用于 prefill，用于 decode 时需向用户说明局限。

## 步骤 3：向用户输出结果（必须分别输出）

在最终回复中**分两块**呈现：

1. **训练侧**：MFU 数值 + 完整代入参数（模型结构、S/GBS、单步耗时、卡数 N、P_peak）
   + 口径说明（N 与峰值的单位、是否含 MTP 等）；若用户未提供参考文件，
   明确写"训练侧未计算（未提供参考口径）"。
2. **推理侧**：每 rank score + 汇总 score（x 极致）、计算算子总耗时与行数、
   workload（B/S/O、TP、精度）、生成的 Excel 路径；可附主要算子贡献 Top 表
   （算子 / 耗时占比 / 单算子 score / 贡献）。

## 环境备忘

- `scripts/make_score_excel.py` 只用 Python 3 标准库（csv/zipfile/xml），无需安装任何依赖。
- 环境无 python 时按 2.3 末尾的备选方案自行生成 xlsx。
- 手工检查 xlsx：`unzip` 后读 `xl/worksheets/sheet1.xml`。
