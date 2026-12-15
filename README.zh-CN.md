<h1 align="center">marine-extremes</h1>

<p align="center">从单站到全球，检测海洋热浪与冷事件</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html"><img src="docs/figures/overview-zh.svg" alt="项目总览" width="136" height="40"></a>
  &nbsp;
  <a href="https://radianjayjay.github.io/marine-extremes/docs/config-builder.html"><img src="docs/figures/builder-zh.svg" alt="配置生成器" width="136" height="40"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/marine-extremes/"><img src="https://img.shields.io/pypi/v/marine-extremes.svg" alt="PyPI"></a>
  <a href="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml"><img src="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24579203"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24579203.svg" alt="DOI"></a>
</p>

<p align="center"><a href="README.md">English</a></p>

<a id="prompts"></a>

## 用 AI 助手开始第一次检测

**有海温文件，但不知道怎么填参数？** 把 `/data/sst.nc` 换成一个海温文件的路径，再把这段话发给 AI 助手。暂时没有数据可以直接试[模拟数据示例](#demo)。

```text
我想用 marine-extremes 找出海洋热浪和海洋冷事件。海温文件是 /data/sst.nc。
我不熟悉 Python，也不知道变量名。请只查看这个文件的变量说明和坐标。
告诉我海温变量、单位、起止日期，以及数据是逐日还是逐月的。
请建议用哪几年代表平常水平、在哪段时间找事件，并用简单的话说明理由。
如果信息不够，告诉我还缺什么。先别运行检测，也别改原文件。
如果你读不到文件，请给我一条能在数据所在电脑上运行的检查命令。
```

**看懂建议、确认设置后**，接着发下面这段。先试一小片海域，确认结果符合预期再扩大范围。

```text
我同意上面的设置。请用 marine-extremes 生成 config.yaml。
先确认由谁运行、在哪台机器上运行。如果是网格数据，让我选一个海上位置，只试附近的小区域。
把试算结果另存到 outputs/ 下的新文件，保留已有文件。
跑完告诉我实际检查了哪里、两类事件各有几次，分别举一个例子解释起止日期、持续时间和强度。
如果没有事件或有警告，请照实说明。先不要扩大试算范围。
```

助手需要能访问数据所在的电脑才能直接运行。普通聊天助手可以给你命令，你把输出贴回去即可。请勿粘贴密码或密钥。

[自己在网页选参数](#builder) · [只有 SSH 和文件传输工具](#remote) · [已有结果，直接分析](#results) · [给助手安装 Skill 或 MCP](#agent-setup) · [自己写 Python](#demo)

> **0.2.2**　[安装或升级](#install)后即可使用持久缓存、空间分片、逐日或逐月诊断和复合事件分析。详见[更新记录](CHANGELOG.md)。

离线使用时，请下载并在浏览器中打开 [项目总览 HTML](docs/marine_extremes_overview.html) 或 [配置生成器 HTML](docs/config-builder.html)。

<a id="demo"></a>

## 快速上手

**还没装过 Python，也没有数据？** 可以先请助手带你跑一次模拟示例。

```text
请带我试用 marine-extremes（https://github.com/Radianjayjay/marine-extremes）。
我没有海温文件。请先检查能否使用已有环境，缺少依赖时告诉我怎样在独立环境中安装。
用 13 天模拟海温演示一次热浪和一次冷事件，解释每列结果。不要下载真实数据。
如果你不能执行命令，请把我需要做的步骤逐条列出来。
```

先[安装 Python 包](#install)。下面用 13 天模拟海温演示检测，不读写文件。为方便手算，我们假设平常水温为 20 °C，超过 23 °C 算热，低于 17 °C 算冷。这组阈值只用于演示。

```python
import pandas as pd
import marine_extremes as mx

sst = pd.Series(
    [20.0] + [24.0] * 5 + [20.0] + [16.0] * 5 + [20.0],
    index=pd.date_range("2001-01-01", periods=13),
)
rule = mx.FixedThreshold(threshold_high=23, threshold_low=17, climatology=20)
with mx.detect(sst, event="both", baseline=rule) as result:
    print(result.events.to_pandas()[["event_type", "date_start", "date_end", "duration"]])
```

预期有两条记录。`high` 是 1 月 2–6 日的热浪，`low` 是 1 月 8–12 日的冷事件，各持续 5 天。

安装 `io` 扩展后，可在源码根目录运行 `python examples/quickstart.py`，体验模拟网格的检测、保存和查询。

<details>
<summary>进阶示例 · 在自己的 OISST 网格上使用 31 年滑动基线</summary>

此例需要覆盖至少 31 年的逐日海温文件、摄氏度单位和长度为 1 的 `zlev` 维。请按实际情况修改路径，使用新的输出名。全球网格可能占用大量磁盘空间。

```python
import marine_extremes as mx

res = mx.detect(
    "data/OISST_1982_2025_r360x180.nc",
    var="sst",
    squeeze_singleton="zlev",        # 自动压缩长度为 1 的深度维（如 OISST zlev=1）
    event="both",                    # "high" | "low" | "both"（别名："mhw" | "mcs"）
    baseline=mx.MovingBaseline(window_years=31, center=True, boundary="clamp"),
    lower_bound=-1.8,
    bound_policy="flag",
    working_dtype="auto",            # 对 float32/int16 NetCDF 自动采用紧凑 float32 瓦片
    clim_dtype="float32",            # 将 4D MovingBaseline 的气候态/阈值内存、磁盘体积与写盘耗时减半
    intensity_dtype="float32",       # 将 intensity_ts / intensity_high_ts / intensity_low_ts 体积减半
    events_dtype="float32",          # 将 Parquet 事件指标列体积降低约 40–50%（默认 "float64"）
    memory_limit="8GB",              # 自动策略还会检查文件分块与瓦片边界
    progress=True,                   # 向 stderr 打印分块进度与 ETA（同时写入 res.metadata["timing_breakdown"]）
    out="outputs/oisst_mhw.nc",      # .nc | .mat | .zarr | .npz | .parquet | .feather | .csv（可配 clim_out="clim.nc"）
)

# 分方向强度时间序列位于 res.intensity_high_ts 与 res.intensity_low_ts
# O(1) 单格点检索（对 .nc / .mat v7.3 / .zarr / .parquet 自动磁盘懒切片）
df_point = res.events.sel(lat=-42.5, lon=148.0)

# 基于 CSR 偏移直接计算空间事件计数图（无需扫表）
counts = res.events.count_map()

# 分块汇总统计（适合百万级以上超大事件表）
stats = res.summary()

res.close()

# 重新打开结果，仅读取需要的格点
with mx.open("outputs/oisst_mhw.nc") as saved:
    print(saved.events.sel(lat=-42.5, lon=148.0).head())
```

</details>

<a id="install"></a>

## 安装

推荐使用 Python 3.11 或更高版本的独立环境。处理 NetCDF、Zarr 或 MATLAB 文件时，运行下面的命令安装或升级到 0.2.2。

```bash
python -m pip install --upgrade "marine-extremes[io]==0.2.2"
```

只需要核心功能时可去掉 `[io]`。如需同时使用 MCP 和绘图，请将 `[io]` 改为 `[io,mcp,plot]`。

<details>
<summary>可选依赖与旧版 Linux 安装提示</summary>

在较老的 HPC Linux 节点（`glibc < 2.28`，例如 CentOS 7）上，`pyarrow>=21` 没有预编译 wheel，会退回耗时很久的 C++ 源码编译，建议加 `--only-binary=:all:` 并锁定版本：

```bash
pip install --only-binary=:all: "pyarrow<21" "marine-extremes[io]"
```

[pyproject.toml](pyproject.toml) 中的可选依赖组：

- `marine-extremes[netcdf]`：`netCDF4`、`h5netcdf`、`cftime`、`dask`
- `marine-extremes[mat]`：`h5py`（MATLAB v7.3 `.mat`）
- `marine-extremes[zarr]`：`zarr>=3.0`、`cftime`、`dask`
- `marine-extremes[cf]`：`cf-xarray`（可选 CF accessor 与自定义准则支持）
- `marine-extremes[mcp]`：`mcp`（可选本地 stdio MCP 服务 `marine-extremes-mcp`，供 AI 客户端调用）
- `marine-extremes[io]`：全部 I/O 后端（`netcdf`、`mat`、`zarr`、`cf`，不含 `mcp`）
- `marine-extremes[plot]` 用于 `mx.plot_diagnostics()`，依赖 Matplotlib。
- `marine-extremes[dev]`：`pytest`、`maturin`、`ruff`

</details>

## 结合 AI Agent 使用（Skill 与 MCP）

<a id="builder"></a>

### 我想自己在网页上选参数

[项目总览](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html)展示检测流程和实测结果。[配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)可下载 `config.yaml`。两页默认跟随浏览器语言，也可手动切换中英文。

```text
我想用 marine-extremes 检测 data/sst_*.nc 中的海洋热浪和海洋冷事件。
请先问我由谁运行、在哪台机器上运行，然后把配套的配置网页和要粘贴的路径发给我。
我会在网页里选参数，把下载的 config.yaml 发回来。现在不要搜索、打开或试跑数据。
如果我打不开网页，请用选择题帮我填完。
```

离线使用时，请用浏览器打开源码中的 [docs/config-builder.html](docs/config-builder.html)。联网时可打开[在线配置页](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)，右上角切换中文。把路径填入输入框，多个文件可以用 `*` 匹配。网页只生成配置，计算在运行命令的机器上完成。

| 网页上怎么选 | 例子 |
| --- | --- |
| 哪些年份代表平常水平？ | 基准期用于计算各时节的正常值和阈值。假设数据覆盖 1991–2025 年，可以用 1991–2020 年作固定基准期。 |
| 想找哪段时间的事件？ | 检测期可以只选 2021–2025 年。输入仍需覆盖用于计算阈值的基准期，或另提供基准数据。 |
| 结果想拿来做什么？ | 只看事件清单选 `.parquet`。要逐日核对某天为何入选，选 `.nc` 或 `.zarr` 并开启 `return_diagnostics`。 |

**下载配置后**，把文件附上，再粘贴这段。如果只想核对配置，删掉最后一句。

```text
请先读我附上的 config.yaml，用一句话概括要分析的变量、范围、基准期、检测期和输出位置。
发现缺项、输入输出冲突或可能覆盖文件时，请先告诉我。
如果设置没问题，请按约定的方式运行，告诉我从哪里看进度和结果。
```

<a id="remote"></a>

### 数据在服务器上，我只有 SSH 终端和文件传输工具

```text
我的海温数据在服务器的 /work/sst/*.nc。我只能自己登录终端和上传文件。
请帮我准备 marine-extremes 的 config.yaml 和可复制的命令，不要在本机运行。
先确认服务器的工作目录、Python 环境和提交任务的方式。缺依赖时再给安装步骤。
请告诉我要上传什么、在哪里粘贴命令、怎么看日志，以及完成后要下载哪些文件。
```

服务器只需安装相应版本的 Python 包。相对路径从**启动程序的工作目录**解析。假设配置文件和虚拟环境都在 `/work/project`，在获准运行的计算节点上可用下面的命令。集群要求提交任务时，把命令写入 PBS 或 Slurm 作业脚本。

```bash
cd /work/project && .venv/bin/marine-extremes-run config.yaml > run.log 2>&1
```

<a id="results"></a>

### 已经有结果，想知道哪次最强

```text
请用 marine-extremes 直接分析 outputs/events.parquet，不要重新检测。
按事件开始年份分别统计海洋热浪和海洋冷事件的次数。
再按峰值强度找出最强的 5 次冷事件，列出位置、起止日期、持续时间和强度。
请解释强度的正负号，标明持续时间的单位。结果不足 5 次就列出全部。
```

多格点统计中，一次异常同时影响 10 个格点，可能贡献 10 条事件记录。逐日输入的持续时间按天计，逐月输入按月计。冷事件的 `int_max` 为有符号的峰值距平，数值越负越强。若需比较海温和低氧事件的重合情况，见[复合事件示例](examples/analysis_workflow.py)。

<a id="agent-setup"></a>

### 需要安装 Skill 或 MCP 吗？

只想让 AI 帮你写命令，可以直接用上面的提示词。**Skill** 教编程助手如何选择工作流程。**MCP** 让兼容的客户端直接调用运行环境中的五个工具。两者都可选。

- **Skill**　从配套源码复制 [SKILL.md](skills/marine-extremes/SKILL.md) 到助手的技能目录，例如 `~/.codex/skills/marine-extremes/SKILL.md` 或 `~/.claude/skills/marine-extremes/SKILL.md`。重新加载技能后，让助手先解释配置，确认它能识别 `marine-extremes`。
- **MCP**　运行 `python -m pip install "marine-extremes[io,mcp]==0.2.2"`。若客户端支持 `mcpServers`，把下面的服务条目加入现有配置。用 `python -c "import sys; print(sys.executable)"` 查出当前环境的解释器路径，替换示例路径。

```json
{
  "mcpServers": {
    "marine-extremes": {
      "command": "/path/to/your/env/bin/python",
      "args": ["-m", "marine_extremes.mcp_server"]
    }
  }
}
```
也可以直接把 `command` 设为 `marine-extremes-mcp` 并去掉 `args`，前提是客户端能找到这个命令。工具使用 **MCP 服务所在机器**的文件路径，建议写绝对路径。

| 工具 | 什么时候用 |
| --- | --- |
| `inspect_dataset` | 用户要求检查数据时，查看变量、单位、日期和坐标。`recommended_freq` 为 `null` 时结合 `notes` 确认时间频率。 |
| `run_config` | 直接执行 YAML 或 JSON 配置。只想检查配置时，读文本即可。 |
| `detect_extremes` | 参数已知的短任务，显式指定 `event` 和新输出文件。`sample_limit` 只限制返回的示例行数。 |
| `summarize_result` | 查看总数，或传入 `by`（`year`、`season`、`all`）和可选的 `region` 做分组统计。 |
| `query_events` | 按位置和开始日期筛选，按强度排序，`limit=0` 只取匹配总数。 |

例如，把下面的参数传给 `query_events`，直接从一整组 Parquet 分片查最强的 5 次冷事件。请保留全部分片，避免匹配到其他任务的文件。

```json
{"result_path": "outputs/events.shard_*_of_0002.parquet", "event_type": "low", "sort_by": "int_max", "descending": false, "limit": 5}
```

长任务建议用 `marine-extremes-run config.yaml` 后台运行或提交作业，避免 MCP 请求超时。详见[分片和集群操作](docs/reference.zh-CN.md#单机与-hpc-集群分片)。

## 主要功能

`marine-extremes` 用 Python 和 Rust 从海温记录中找出**海洋热浪和海洋冷事件**。你可以查一个站点哪几天异常、每次持续多久，也可以统计整片海域每个格点的事件次数。它还支持盐度、pH、溶解氧、pCO₂ 和叶绿素等变量。

- **Rust 并行核心：** 基于 Rayon 释放 Python GIL（`py.detach()`），在 Rust 内直接零拷贝索引有效海洋格点、自动跳过全 NaN 陆地像元，以 Rayon 单遍原地掩膜（`apply_mask_inplace`）和 Rust 内联瓦片汇总累计替代额外 Python 扫描；`working_dtype="auto"` 默认用 `float32` 瓦片读入、内核按 `f64` 累加，在保持精度的同时把内存占用降到约一半。在集群或容器环境下，未设置 `RAYON_NUM_THREADS` 时线程池自动按 `$SLURM_CPUS_PER_TASK`、`$PBS_NP`、`$NCPUS` 或 CPU 亲和度限额封顶。
- **高值低值单遍检出：** 设 `event="both"` 时气候态只算一遍，单次扫描即可同时输出海温（MHW / MCS）、盐度、`pCO2`、pH 或溶解氧的上尾和下尾事件。
- **按需读取与复用输入。** `region` 支持按一维经纬度、深度和跨日界线裁剪。使用成对辅助经纬度时，保留原网格并屏蔽范围外的格点。`io_strategy="auto"` 优先直接读取对齐的分块，也可按内存和暂存盘余量选择预读或转置。重复跑不同基线时可通过 `cache_dir` 保留解压后的输入条带。
- **空间分片。** 在 Slurm、PBS 或 MPI 任务中用 `marine-extremes-run config.yaml --shard auto`，也可指定从零开始的编号，如 `--shard 0/2`。用 `mx.open_shards()` 直接查询一组完整的 Parquet 事件分片。需要单文件时用 `marine-extremes-merge`，Zarr 格点场支持预初始化后分区并发写入。
- **多格式单文件输出、`clim_out`、紧凑 Parquet 与 O(1) 汇总：** 按 `out=...` 后缀输出单个 `.nc`、`.mat`（无 2 GB 上限的 v7.3 HDF5，可选结构体或兼容 `m_mhw1.0` 的 `detectc` 元胞布局）、`.zarr`、`.npz`、`.parquet`（浮点指标列采用 `zstd` + `BYTE_STREAM_SPLIT` 编码、按 `262,144` 行合并行组、可选 `events_dtype="float32"`，并在页脚缓存事件汇总元数据使 `res.summary()` 与重开文件后瞬时返回）、`.feather` 或 `.csv` 文件；另支持 `out_format="csv_entries"` 与 `res.events.to_entries()`，按时间排序导出 `YYYYMMDD-YYYYMMDD` 和 `5°N, 170°W` 条目表。传入 `clim_out="clim.nc"`（或 `.zarr`）及可选 `return_valid_count=True`，可在写表格文件的同一遍顺带流式落盘气候态与 `n_valid`；传入 `progress=True` 向 `stderr` 输出分块进度与 ETA，结构化耗时拆解（含 `prep_sec`）始终保存在 `result.metadata["timing_breakdown"]`。
- **O(1) 单格点检索与汇总：** 事件表按展平格点有序存储，`.nc`、`.mat`、`.zarr`、`.npz` 和 `.parquet` 内嵌 `int64` CSR 偏移（`grid_offsets`）；`res.events.sel(...)` 可直接从磁盘读取单个格点，`count_map()` 无需扫表即可生成空间计数图。
- **五类气候态基线：** 提供 `FixedBaseline`（支持外部 `clim_data` 跨情景对照）、`DetrendedBaseline`（线性或二次 OLS 去趋势，默认 `deseasonalize=True` 联合去季节循环）、`MovingBaseline`（多年滑窗，边缘可选 `clamp`/`shrink`，每个格点只计算一次起止年份相同的窗口）、`FixedThreshold` 和 `ExternalClimatology`。
- **多日历、月尺度与标准差阈值：** 支持公历与 CMIP6 `cftime` 日历（`standard`、`proleptic_gregorian`、`noleap`/`365_day`、`360_day`、`all_leap`/`366_day`），支持 `freq="monthly"` 月尺度检测（Jacox et al., 2020），并在 `threshold_method="percentile"` 之外提供 `threshold_method="std"`（气候态均值 ± k 倍标准差，参数 `std_high` / `std_low`）。
- **五套跨工具兼容预设：** 通过 `compat="standard"`、`"m_mhw"`、`"m_mhw_python"`、`"oliver"` 或 `"heatwaveR"` 对齐分位数插值、阈值不等号、2 月 29 日处理与方差 `ddof`。
- **缺测插补与物理下界处理：** 支持仅作用于检测阶段的 `max_pad_length` 短缺测插值、`min_valid_fraction` / `min_valid_count` 稀疏采样过滤（循环平滑不向外渗透 `NaN`）、`event="both"` 阈值交叉守卫、`truncated_start`/`truncated_end` 边界标记和 `lower_bound`（`flag`/`mask`/`floor`）。全 NaN 陆地像元默认 跳过，去海冰和质控通过 `mx.build_mask(...)` 按需显式开启。
- **惰性掩膜构造与日期对齐：** `mx.build_mask(...)` 可将布尔数组、海冰/质控辅助变量（支持 `aux_min`/`aux_max`、`aux_inclusive`、视同 `NaN` 的缺测码 `aux_na_value` 与强制剔除坏值码 `aux_exclude_value`）或数值区间规则转为 `step` / `pixel` 粒度掩膜；普通单文件 NetCDF/Zarr 无需 Dask 即返回零拷贝 `LazyMask`，且 `valid_range`/`exclude_value` 直接复用已读入内存的主数据瓦片，不重复读盘。当海温与辅助掩膜存在时间维名差异（如 `valid_time` 与 `time`）、时刻偏移（`12:00` 与 `00:00`）或 `float32`/`float64` 坐标尾差时，传入 `align_time="date"` 按日历日自动对齐。
- **CF 元数据解析：** 内置轻量 CF 解析器（可选接入 `cf-xarray`），自动识别 `valid_time`、`time_counter`、`ocean_time` 等时间维，跳过 `*_bnds`/`grid_mapping` 等辅助变量，匹配 `standard_name` 与海洋变量别名，并在开尔文数据搭配摄氏度 `lower_bound` 时发出提醒。
- **Agent Skill 与 MCP 服务：** 附带编程助手技能文档 [skills/marine-extremes/SKILL.md](skills/marine-extremes/SKILL.md) 及可选本地 stdio MCP 服务（`marine-extremes-mcp`），提供 `inspect_dataset`、`run_config`、`detect_extremes`、`query_events` 和 `summarize_result` 五个工具。

### 从海温距平到复合事件

启用 `return_diagnostics=True` 后，结果会保留逐时步的距平、标准化距平和有效性标记，并区分越阈时段与经过持续时间筛选、间隔合并后的事件。大范围检测可按需写入 NetCDF 或 Zarr。

下面的例子使用时间和格点完全对齐的海温 `sst` 与溶解氧 `oxygen`。正滞后 2 步表示用今天的高温事件与两步后的低氧事件配对。

```python
import marine_extremes as mx

fit = mx.fit_seasonal(sst, period=("1991-01-01", "2020-12-31"))
hot = mx.detect(sst, baseline=mx.ExternalClimatology.from_dataset(fit),
                event="high", return_diagnostics=True)
low = mx.detect(oxygen, baseline=("1991-01-01", "2020-12-31"),
                event="low", return_diagnostics=True)
joint = mx.compound_events(hot, low, lag=2)
print(joint[["n_overlap", "n_joint_valid"]])
```

`hot.events.sel(lat=-42.5, lon=148.0)` 支持非结构网格和曲线网格上的球面最近点查询。多层数据还须指定深度坐标，例如 `depth=10`。安装绘图扩展后，可用 `mx.plot_diagnostics(hot, y=10, x=20)` 按维度名和整数下标绘图。参见[可运行示例](examples/analysis_workflow.py)和[参数说明](docs/reference.zh-CN.md)。

## 性能与精度验证

![marine-extremes 纯全球 7 工具性能、峰值内存与扩展性对比](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_perf_zh.png)

![marine-extremes 跨工具数值精度与逐事件一致性验证](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_accuracy_zh.png)

这组历史基准使用 `marine-extremes 0.1.7`。所有测试都在双路 Intel Xeon Gold 6132 节点（28 核，220 GiB 内存）上以独立子进程完成，输入为未裁剪的完整全球 NOAA OISST v2.1 海温（1982–2025 年）。在 `1°` 全球网格（`16,071 × 181 × 360`，`42,602` 个海洋格点外加 `22,558` 个全 NaN 陆地格点在 `0 ms` 内跳过）上，单遍检测 MHW 和 MCS 耗时 `28.94 s`（内存预读 `3.66 GiB`）或 `46.99 s`（`.parquet` 流式 `1.44 GiB`）；同样的双尾任务 `heatwave3 1.5.0` 用时 `227.86 s`（`16.18 GiB`），MATLAB `m_mhw1.0` 用时 `889.55 s`（`40.23 GiB`）。在 `0.25°` 原生全球网格（`16,071 × 720 × 1440`，`691,150` 个海洋格点，检出 `123,147,189` 条事件）上，`.parquet` 流式耗时 `18.0 分钟`、峰值内存 `5.13 GiB` PSS（`.nc` 流式检测 `17.1 分钟`、峰值 `15.00 GiB` PSS）；相比之下，`heatwave3` 仅数组重排就需要约 `267 GiB`，MATLAB `m_mhw1.0` 超过 `620 GiB`，均超出了 220 GiB 节点内存上限。

精度方面，我们在塔斯曼海 `635` 个海洋格点上启用对应 `compat` 预设逐条比对：与 MATLAB `m_mhw1.0`、`marineHeatWaves.py` 以及 `mhw-detect` 的事件起止 `100%` 一致，气候态差值约 `1e-14 °C`；与 `heatwave3` 和 `xmhw` 相比，全年 `290–300` 天的气候态完全相同（`0.0 °C`），仅在 1 月 1 日和 2 月 29 日前后 `±15` 天跨年平滑边界有不超过 `0.008 °C` 的细微差异。各配置的细分表格、进阶基线耗时和能力对照见 [图文总览页实测章节](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html#bench)，本地也可运行 `python benchmarks/bench_oisst_global.py <你的OISST文件.nc>` 复现。

**0.2.0 发布前复核。** 1° 全球 OISST 的 7,554,464 条事件、格点索引和气候态与 0.1.18 一致。同机 8 线程、4 GB 工作预算，输入与暂存在内存盘，结果写本地磁盘。临时模式下 0.1.18 和开发版各测两次，平均耗时分别为 26.76 秒和 25.68 秒。开发版首次建缓存用时 25.25 秒，另一进程复用用时 20.05 秒，各测一次。共享盘上的收益取决于负载。

0.25° 验证直接读取已有的两个 Parquet 分片，全部 123,147,177 条事件与 0.1.18 逐列一致。与上方 0.1.7 相比净少 12 条，原因是平滑求和的浮点舍入影响了临界日判定。

另外抽查了 0.25° 网格的 7 个位置（4 个海洋格点、3 个全缺测格点），覆盖 16,071 天。重新检测得到的 687 条事件的 29 列和高低阈值与 0.1.18 一致。这次重算仅覆盖上述样点。

## 输入、参数与输出参考

`mx.detect()`、`mx.compute_climatology()` 和 `mx.open_spool()` 支持单个 NetCDF、多文件通配符、Zarr、`xarray`、`pandas.Series` 和 `numpy.ndarray` 输入以及公历/CMIP6 `cftime` 多日历；支持五类基线（`FixedBaseline`、`DetrendedBaseline`、`MovingBaseline`、`FixedThreshold`、`ExternalClimatology`）、分位数或标准差阈值（`threshold_method="percentile" | "std"`）、带别名匹配与跨经线绕回的 1D `region` 裁剪、五套跨工具 `compat` 预设、`mx.build_mask(...)` 惰性掩膜（可选 `align_time="date"`）、单遍副输出 `clim_out` 与 `return_valid_count`、`events_dtype`、`.nc`/`.mat`（v7.3 / `detectc`）/`.zarr`/`.npz`/`.parquet`/`.feather`/`.csv`/`csv_entries` 输出，以及原生 HPC 空间分片（`marine-extremes-run --shard auto`、`marine-extremes-merge` 与 Zarr `--init-zarr --shards N` / `--zarr-region`）。

完整的输入形式、参数可选项与输出字段说明都在 [docs/reference.zh-CN.md](docs/reference.zh-CN.md) 里：

- [支持的输入类型与时间坐标](docs/reference.zh-CN.md#支持的输入类型)
- [全部检测参数与 `mx.build_mask` 掩膜示例](docs/reference.zh-CN.md#检测参数说明)
- [基线类型](docs/reference.zh-CN.md#基线类型) 与 [跨工具兼容预设](docs/reference.zh-CN.md#跨工具兼容预设)
- [输出格式、格点变量与事件表字段说明](docs/reference.zh-CN.md#输出格式)
- [单机与 HPC 集群分片](docs/reference.zh-CN.md#单机与-hpc-集群分片)（Slurm、PBS、`marine-extremes-merge` 与 Zarr 零合并并发写入）

想一边改配置一边查阅这些说明，可以直接打开带内置参数参考弹窗（支持分节浏览、全文搜索和表单项跳转）的 [可视化配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html?ref=params)，或者翻阅根目录带双语注释的 [config.yaml](config.yaml)。

### 复用输入并直接查询分片

假设 `sst.nc` 中的 `sst` 有 `time, lat, lon` 三个维度。下面用一个全幅缓存依次生成两个空间分片。再次运行时可复用缓存。

```python
import marine_extremes as mx

with mx.open_spool("sst.nc", var="sst", cache_dir="cache") as sp:
    print(sp.cache_hit)
    for i in range(2):
        with mx.detect(sp, event="both", shard=(i, 2), out="events.parquet") as result:
            print(result.metadata["io_reason"])

events = mx.open_shards("events.shard_*_of_0002.parquet")
print(events.summary())
print(events.aggregate("year", min_duration=7))
print(events.isel(lat=0, lon=0))
```

在 YAML 或 MCP 中直接设置 `cache_dir` 时，每个分片单独缓存。只选 `auto` 或 `transpose_spool`，留空 `spool_dir`。在检测结果的 `metadata` 里查看 `io_reason`，使用持久缓存时另有 `cache_hit`。所有读取任务结束后再清理缓存，直接查询期间需保留源分片。

大目录可以用 `events.iter_filtered(min_duration=7)` 分批读取。用 `events.aggregate("season")` 按事件开始季节汇总，高值和低值分别统计。Zarr 区域写入请选用新的输出名，初始化与各节点使用同一份配置。新分片会校验数据源、掩膜和科学参数。旧缓存需要重建。

## 项目结构

```text
marine-extremes/
├── Cargo.toml                        # Rust crate 配置（PyO3 0.30、rust-numpy 0.30、Rayon 1.12）
├── pyproject.toml                    # Python 打包与 maturin 构建配置
├── config.yaml                       # 唯一用户配置文件（双语注释，涵盖全部 detect() 参数）
├── LICENSE                           # MIT 许可证
├── CITATION.cff                      # 引用元数据（GitHub 与 Zenodo）
├── README.md                         # 英文文档（默认）
├── README.zh-CN.md                   # 简体中文文档
├── src/                              # Rust 并行计算核心
│   ├── lib.rs                        # PyO3 模块入口与 Rayon 线程池限额配置
│   ├── py_plans.rs                   # 固定、滑窗与曲线计划的 PyO3 绑定
│   ├── py_plans/                     # 共用的并行执行与事件打包
│   ├── array_ops.rs                  # 活动行索引与分块转置
│   ├── mask.rs                       # 原位掩膜与辅助变量检查
│   ├── spool_io.rs                   # 后台双缓冲 SpoolWriter（posix_fadvise）与融合流式读转置（read_spool_strip_into）
│   ├── baseline/                     # OLS 去趋势、WindowPlan、MovingSchedule 与循环平滑子模块
│   ├── compat.rs                     # 跨工具数值兼容枚举与内核参数
│   ├── quantile.rs                   # Type-7 与 Type-5（Hazen）分位数实现
│   └── detect.rs                     # 短缺测插值、阈值扫描、传递合并间隙、事件指标与分级
├── python/marine_extremes/           # Python 编排与单文件持久化层
│   ├── __init__.py                   # 公共导出接口（detect、compute_climatology、open_spool、open_shards、merge_shards、init_zarr_output、build_mask、open、各类基线）
│   ├── analysis.py                  # 谐波气候态、复合事件与诊断绘图
│   ├── api.py                        # 高层入口（detect、compute_climatology、open_spool）
│   ├── execution.py                  # 读写策略、输出准备和分块执行
│   ├── baselines.py                  # 基线规格定义与 PreparedBaseline 执行适配器
│   ├── calendar.py                   # 公历/cftime 统一编码、时段切片与日期/CF 时间编解码
│   ├── catalog.py                    # 规范 EventSchema、EventStore 抽象与 CSR 索引 EventCatalog
│   ├── cf.py                         # 内置轻量 CF 解析与可选 cf-xarray 支持
│   ├── compat.py                     # 跨工具数值兼容预设
│   ├── config.py                     # YAML/JSON 配置加载器与 marine-extremes-run 命令行（--shard、--init-zarr、--zarr-region）
│   ├── geography.py                 # 辅助经纬度与球面查询
│   ├── io/                           # 单文件持久化子包（OutputSpec、ResultSink、ClimSideWriter 与各格式适配器）
│   ├── masking.py                    # 显式惰性布尔掩膜构造器（build_mask、align_time="date"）与输入掩膜校验适配
│   ├── mcp_server.py                 # 可选本地 stdio MCP 服务（5 个 AI 工具接口）
│   ├── parameters.py                 # 科学参数解析与实验元数据
│   ├── result.py                     # DetectResult 结果容器（save、to_mat、open、to_dataset）
│   ├── runtime.py                    # 调度器/cgroup 内存预算、Rayon CPU 配额封顶、挂载点探测与本地高速暂存选择
│   ├── sharding/                     # 分片、校验、直接查询、合并命令与 Zarr 区域写入
│   ├── spool.py                      # 临时和持久化条带、可复用的 SpoolHandle
│   ├── spool_cache.py                # 输入指纹与缓存清单校验
│   └── streaming.py                  # 多文件通配符懒加载、单维压缩、区域切片与内存分块
├── skills/marine-extremes/SKILL.md   # Agent Skill（Claude Code / Codex / Cursor 等）
├── tests/                            # 按领域组织的测试套件（检测、基线、日历、掩膜、I/O、分片、暂存、CF、MCP、压测）
├── examples/
│   ├── analysis_workflow.py         # 海温与溶解氧复合事件示例
│   └── quickstart.py                 # 无需外部数据的快速入门脚本
├── benchmarks/
│   ├── bench_moving.py               # 短窗与长窗的单侧、双侧性能回归和事件表校验
│   ├── bench_oisst_shards.py         # OISST 单进程、双分片和跨版本数值校验
│   ├── bench_oisst_global.py         # 复现 README 全量全球 OISST 基准中本项目的各行数据
│   └── bench_global_scale.py         # 合成全球规模吞吐量基准脚本
├── docs/
│   ├── figures/                      # 双语 README 性能与精度对比图表
│   ├── marine_extremes_overview.html # 图文总览页面（单文件自包含，离线可用）
│   ├── config-builder.html           # 静态双语 config.yaml 生成器（离线可用）
│   ├── reference.md                  # 完整输入、参数、基线、兼容预设与输出参考（英文）
│   └── reference.zh-CN.md            # 完整输入、参数、基线、兼容预设与输出参考（中文）
└── .github/workflows/                # 多 Python 版本 CI 与跨平台 PyPI 自动发布流程
```

## 适用范围

`marine-extremes` 专门解决 1D 至 4D 逐格点极端事件检测与单文件或分片输出，会自动跳过全 NaN 陆地格点。默认 `mask=None` 时不改写或剔除有效海洋数值；需要去海冰、做质控或圈研究区时，再拿 `mx.build_mask(...)` 构造掩膜传进 `detect` 或 `compute_climatology`。3D/4D 空间连通体目标追踪、垂向热含量积分和垂向模态分类不在这个包的范围内。

## 开发与测试

运行 `pytest -q tests/test_stability.py` 可快速核对不同计算路径。五种基线分别使用公历、无闰日历、360 天日历的逐日数据以及公历逐月数据。每组核对带掩膜的分块读取、内存预读、网格回读和两片 Parquet 结果，覆盖新建缓存与命中缓存。另用独立算法对可复现的随机序列检查严格与含等号阈值、起止日期、持续期和间隔合并。

发布验收时，运行完整测试，并用下方 OISST 脚本与隔离的基准版本对照。逐列核对事件、格点偏移和气候态变量，查清差异后再更新基准。记录构建哈希、源网格、时间范围及全量或抽样范围。

```bash
# 运行 Rust 单元测试
cargo test --lib

# 构建 Release 扩展并安装可选 I/O、MCP 与开发依赖
maturin develop --release --extras io,mcp,dev

# 运行完整 Python 测试套件（若本机已安装 MATLAB 则自动包含 R2025b 核对）
pytest -v

# 运行合成规模吞吐基准
python benchmarks/bench_global_scale.py

# 同机同环境先用旧版保存基准，再切换至开发版执行第二条命令
# 事件表哈希不同或耗时中位数增加超过 5% 时，对照检查失败
RAYON_NUM_THREADS=4 python benchmarks/bench_moving.py > baseline.json
RAYON_NUM_THREADS=4 python benchmarks/bench_moving.py --compare baseline.json

# 在新目录中对照全球单进程与双分片结果。可给 verify 加 --reference 旧版单进程结果目录
for mode in single part0 part1 direct verify zinit z0 z1 zverify; do
    python benchmarks/bench_oisst_shards.py "$mode" OISST_1982_2025_r360x180.nc oisst-check --cache-dir oisst-cache || break
done

# 复现全量全球 OISST 基准数据（需约 8 GB 的 OISST 文件）
python benchmarks/bench_oisst_global.py OISST_1982_2025_r360x180.nc
```

## 常见问题（Issues）

不同极端事件工具的结果常有细微差异，原因在于默认约定不同：分位数采用 Type-5 Hazen 还是 Type-7、判定用 `>=` 还是 `>`、闰年 2 月 29 日如何处理、事件方差取 `ddof=0` 还是 `1`，以及跨年窗口如何绕回。MATLAB `m_mhw1.0`、Python `marineHeatWaves` / `xmhw`、R `heatwaveR` 和 C++ `heatwave3` 各有惯例。要对齐特定工具的口径，传入 `compat="m_mhw"`、`"oliver"`、`"heatwaveR"` 或 `"standard"` 即可（详见[跨工具兼容预设](docs/reference.zh-CN.md#跨工具兼容预设)和[性能与精度验证](#性能与精度验证)）。

遇到 bug、日历边界或读写兼容问题，欢迎在 [GitHub Issues](https://github.com/Radianjayjay/marine-extremes/issues) 提交 issue，并附上 `marine-extremes` 版本、Python/系统环境和最小复现代码。

## 参与贡献

修 bug、补日历或文件格式适配器、加对标测试或者顺手改改文档，都很欢迎：

1. Fork 本仓库并基于 `main` 创建分支。
2. 提交 Pull Request 前在本地跑通 Rust 与 Python 测试：
   ```bash
   cargo test --lib
   maturin develop --release --extras io,mcp,dev
   pytest -v
   ```
3. 涉及行为变更或缺陷修复时，在 `tests/` 中补充单元测试或回归测试。
4. 通过 Pull Request 提交代码，或先在 [GitHub Issues](https://github.com/Radianjayjay/marine-extremes/issues) 发起讨论。

## 引用方式

若你在学术论文或业务工作流中使用了 `marine-extremes`，请在引用基础方法学文献（如 Hobday et al., 2016；Hobday et al., 2018；Schlegel et al., 2021）的同时引用本软件包：

> Ren, J. (2026). *marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes* (Version 0.2.2) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24579203

```bibtex
@software{marine_extremes,
  author    = {Ren, Jie},
  title     = {marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes},
  version   = {0.2.2},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24579203},
  url       = {https://github.com/Radianjayjay/marine-extremes}
}
```

## 参考文献

- Hobday, A. J., Alexander, L. V., Perkins, S. E., Smale, D. A., Straub, S. C., Oliver, E. C. J., Benthuysen, J. A., Burrows, M. T., Donat, M. G., Feng, M., Holbrook, N. J., Moore, P. J., Scannell, H. A., Sen Gupta, A., & Wernberg, T. (2016). A hierarchical approach to defining marine heatwaves. *Progress in Oceanography*, 141, 227-238.
- Schlegel, R. W., Oliver, E. C. J., Wernberg, T., & Smit, A. J. (2017). Nearshore and offshore co-occurrences of marine heatwaves and cold-spells. *Progress in Oceanography*, 151, 189-205.
- Hobday, A. J., Oliver, E. C. J., Sen Gupta, A., Benthuysen, J. A., Burrows, M. T., Donat, M. G., Holbrook, N. J., Moore, P. J., Thomsen, M. S., Wernberg, T., & Smale, D. A. (2018). Categorizing and naming marine heatwaves. *Oceanography*, 31(2), 162-173.
- Schlegel, R. W., & Smit, A. J. (2018). heatwaveR: A central algorithm for the detection of heatwaves and cold-spells. *Journal of Open Source Software*, 3(27), 821.
- Oliver, E. C. J., Lago, V., Hobday, A. J., Holbrook, N. J., Ling, S. D., & Mundy, C. N. (2018). Marine heatwaves off eastern Tasmania: Trends, interannual variability, and predictability. *Progress in Oceanography*, 161, 116-130.
- Zhao, Z., & Marin, M. (2019). A MATLAB toolbox to detect and analyze marine heatwaves. *Journal of Open Source Software*, 4(33), 1124.
- Jacox, M. G., Alexander, M. A., Bograd, S. J., & Scott, J. D. (2020). Thermal displacement by marine heatwaves. *Nature*, 584, 82-86.
- Schlegel, R. W., Darmaraki, S., Benthuysen, J. A., Filbee-Dexter, K., & Oliver, E. C. J. (2021). Marine cold-spells. *Progress in Oceanography*, 198, 102684.
- Reynolds, R. W., Smith, T. M., Liu, C., Chelton, D. B., Casey, K. S., & Schlax, M. G. (2007). Daily high-resolution-blended analyses for sea surface temperature. *Journal of Climate*, 20(22), 5473-5496.

## 作者

任杰（Jie Ren），中国科学院南海海洋研究所 / 中国科学院大学。

- 邮箱：`renjie22@mails.ucas.ac.cn`
- ORCID：[0009-0000-2806-6771](https://orcid.org/0009-0000-2806-6771)
- ResearchGate：[Jie Ren](https://www.researchgate.net/profile/Jie-Ren-126)

## 许可证

MIT License，详见 [LICENSE](LICENSE)。
