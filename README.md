# Layered difference image (稀疏差异镜像)

一个以 Python 标准库实现的**分层差异镜像**，核心是优先级正确的读路径。

## 三层状态

每个 diff 层持有一个按区间组织、互不重叠的 extent 映射，区间只有两种显式状态，
第三种是"不存在"：

| 状态 | 含义 | 读取结果 |
| --- | --- | --- |
| `DATA` | 本层写入的字节（即使内容全是 0） | 本层载荷 |
| `ZERO` | 本层**显式清零**了一段 | `0x00`（**不**向下回退） |
| 稀疏（无 extent） | 本层对这段没有意见 | 由父层/基础镜像解析 |

`release(start, end)` 把区间恢复为稀疏态。它和 `zero` 是**相反**的操作：

* `zero` 之后读回 `0x00`；
* `release` 之后读回**继承到的父层内容**（可能是父层的 `DATA`，也可能是父层的 `ZERO`，还可能继续向下直到基础镜像）。

因此 `ZERO` 必须是独立 kind，绝不能表示为"内容为零的 DATA"或"删掉这段"——后两者都会让
零填充与释放不可区分。

## 读路径

`DiffImage.read(start, end)` 是自顶向下的区间解析器：

1. 从最上层开始，向每层询问当前待解析的 chunk 集合；
2. 该层的 `DATA` chunk 直接拷入输出缓冲，`ZERO` chunk 让缓冲区保持零并**视为已解析**（不再下传）；
3. 只有真正稀疏的 chunk 才传给下一层；
4. 基础层覆盖整个镜像，所以正常镜像一定能完全解析；若仍有未解析区间则抛 `DataUnavailable`。

读取按 chunk 处理，而不是按字节，读取代价与"跨越的 extent 数"相关，与读取长度无直接整数关系；
单字节 `read_at` 与任意区间 `read` 走同一解析器。

随机位置读与连续导出共用同一解析器：`export()` 就是 `read(0, size)`，所以
"随机读 == 导出的对应切片"是可测的不变量，也是对照实验的核心断言。

## 整理（consolidation）

`flatten_layers()` 自底向上用 `merge_extent_maps` 合并：**上层覆盖优先，上层稀疏处才露出下层**，
与读路径是同一优先级规则。由于基础层是全覆盖，整理结果必然全覆盖。

`consolidate()` 返回等价单层镜像。整理的正确性通过**完整镜像比对**证明：
整理前 `export()`、整理后 `export()`、以及独立参考模型的 `export()` 三者逐字节相等。
随机化测试覆盖数百个含 write / zero / release / push 的操作流，同样做全镜像比对，
因此能发现任何被破坏的优先级（包括 ZERO 与稀疏被混为一谈）。

## 独立参考模型

`diffimage/reference.py` 是**不复用** extent 逻辑的按字节模型：每层维护逐字节 state
（SPARSE / ZERO / DATA），解析时逐字节自顶向下查询。它与快速实现结构不同、盲区不同，
用作所有随机测试与实验的 oracle。`tests/test_reference_cross_check.py` 中的
`BugDetectionTest` 还会主动构造两类经典 bug（zero 当稀疏、release 当清零），
确认 oracle 能识别它们。

## 文件

```
diffimage/extents.py      区间映射：DATA / ZERO 两种 extent，split / trim / merge / holes
diffimage/core.py         分层镜像、自顶向下读路径、整理、操作流回放
diffimage/reference.py    独立逐字节参考模型（oracle）
tests/test_extents.py     区间映射单元测试
tests/test_layered_read.py 读取与整理语义测试
tests/test_reference_cross_check.py  随机对照 + 跨层边界 + bug 检测测试
experiments/control_experiment.py    对照实验（计时 + 正确性断言）
```

## 运行

```bash
python3 -m unittest discover -s tests -t . -v   # 49 个测试
python3 -m experiments.control_experiment        # 对照实验
```

## 对照实验内容

**Experiment 1 — 随机位置读 vs 连续导出**
12 层、64 KiB 镜像，每层 48 次 write/zero/release。计时 4000 次随机短区间读
与一次整图导出；断言每次随机读都等于导出的对应切片，且导出与参考模型逐字节相等。
额外对每一层的所有 extent 边界做半径为 1/2/8/64 的 straddle 读，覆盖跨层边界的读取，
并统计单次读实际跨过的层边界数量。

**Experiment 1b — 单次读穿过每一层**
用梳齿（comb）布局让 16 层的每一层只拥有窗口中每 16 字节里的 1 个字节：整个窗口没有稀疏字节，
一次 1024 字节读必须穿过全部 16 层、跨过 1022 个层边界。另加一组"上层 release、下层 ZERO"，
断言被释放的一半回落到 **显式 ZERO**（而非基础镜像），以分别验证两种状态。

**Experiment 2 — 整理全镜像比对**
12 层随机操作流，整理前后整图逐字节比较，并与参考模型比较；同时输出整理后
DATA/ZERO 字节数、extent 数，并校验整理映射为全覆盖。

实验输出为确定性可复现（固定随机种子），所有断言在 `assert_experiment_invariants()` 中。
