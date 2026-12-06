# marine-extremes

[![CI](https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml/badge.svg)](https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/marine-extremes.svg)](https://pypi.org/project/marine-extremes/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24579203.svg)](https://doi.org/10.5281/zenodo.24579203)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python >= 3.11](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB.svg)](pyproject.toml)
[![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Rayon-DEA584.svg)](Cargo.toml)
[![在线网页](https://img.shields.io/badge/在线网页-图文总览与实测-0071e3?style=flat)](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html)
[![在线工具](https://img.shields.io/badge/在线工具-可视化配置生成器-1d8348?style=flat)](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)

[English](README.md) | **简体中文**

`marine-extremes` 是一个由 Rust 加速的 Python 海洋极端事件检测库，面向 1D 至 4D 海洋标量数据，同时检测上尾高值（`"high"`）和下尾低值（`"low"`）事件。用于海温时，高值对应海洋热浪（MHW，别名 `"mhw"`），低值对应海洋冷事件（MCS，别名 `"mcs"`）；同一套引擎也适用于盐度、酸碱度（pH）、溶解氧（低氧/缺氧）、二氧化碳分压（`pCO2`/`CO2`）和叶绿素，覆盖 1D 站点观测、3D 海表网格（NOAA OISST、OSTIA）、4D 带深度维海洋再分析数据（GLORYS、ORAS5、Argo）以及多日历 CMIP6 气候模式。

| 在线页面 | 用途 |
| --- | --- |
| **[图文总览与完整实测网页](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html)** | 展示 1D-4D 多要素流程、完整 NOAA OISST v2.1 真机实测结果以及基线、格式和兼容口径对照（默认英文，右上角可切中文；GitHub 仓库视图会直接显示 HTML 源码，离线查看请下载 `docs/marine_extremes_overview.html`）。 |
| **[可视化配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)** | 顶部可切换日尺度与月尺度，下拉选择参数并随时打开内置参数参考弹窗，右侧实时预览并导出 `config.yaml`，上传到服务器后直接运行（支持中英切换，`docs/config-builder.html` 可离线打开）。 |

## 主要功能

- **Rust 并行核心：** 基于 Rayon 释放 Python GIL（`py.detach()`），在 Rust 内直接零拷贝索引有效海洋格点、自动跳过全 NaN 陆地像元，以 Rayon 单遍原地掩膜（`apply_mask_inplace`）和 Rust 内联瓦片汇总累计替代额外 Python 扫描；`working_dtype="auto"` 默认用 `float32` 瓦片读入、内核按 `f64` 累加，在保持精度的同时把内存占用降到约一半。在集群或容器环境下，未设置 `RAYON_NUM_THREADS` 时线程池自动按 `$SLURM_CPUS_PER_TASK`、`$PBS_NP`、`$NCPUS` 或 CPU 亲和度限额封顶。
- **高值低值单遍检出：** 设 `event="both"` 时气候态只算一遍，单次扫描即可同时输出海温（MHW / MCS）、盐度、`pCO2`、pH 或溶解氧的上尾和下尾事件。
- **有界流式计算、本地优先 Rust 转置暂存与区域裁剪：** 直接读取按年拆分的 NetCDF 或 Zarr（如 `sst.day.mean.*.nc`）。`memory_limit="auto"` 同时感知 Slurm（`$SLURM_MEM_PER_NODE`、`$SLURM_MEM_PER_CPU`）、PBS（`$PBS_RESC_MEM`）、cgroup 与 `MemAvailable`；原数组小于预算的 50% 时自动按时间分批单遍预读（支持时变掩膜）；内存装不下且检测到压缩全帧 NetCDF 时，在磁盘空间充足的前提下自动启用 `io_strategy="transpose_spool"`。`spool_dir=None` 优先选用本地节点高速暂存盘（`$SLURM_TMPDIR`、`$PBS_JOBFS`、`$JOBFS`、`$LOCAL_SCRATCH`、`$LSCRATCH`），再回退 `$TMPDIR`/`/tmp`（落在 NFS/Lustre 等网络盘时会提示告警）；底层由 Rust 后台双缓冲写入器配合 Linux `posix_fadvise(DONTNEED)` 驱逐页缓存，并以融合流式读转置（`read_spool_strip_into`）避免反复串行解压。同一数据源要跑多套基线（如 `FixedBaseline` 加 `MovingBaseline`）时，用 `with mx.open_spool(..., progress=True) as sp:` 只需解压落盘一次（单条带上限 `1 GiB`），供多次 `mx.detect()` 与 `mx.compute_climatology()` 复用。指定 `region` 时在读块前先裁剪 1D 空间框，自动匹配 `lat`/`latitude`、`lon`/`longitude`、`depth`/`lev` 别名，处理 `0-360°` 与 `-180-180°` 经度换算及跨 `180°`/`0°` 经线，并同步预裁剪配套掩膜。
- **单机与 HPC 集群双模原生空间分片：** 支持零通信空间分片（`shard="auto" | "i/N" | (i, N)`，0 起始），覆盖 `mx.detect()`、`mx.compute_climatology()`、`mx.open_spool()`、`mx.run_from_config()` 以及 `marine-extremes-run config.yaml --shard auto`（自动识别 Slurm 作业数组、PBS 作业数组与 MPI rank/size；输出自动追加 `stem.shard_0000_of_0016.ext` 后缀）。完成后通过 `mx.merge_shards(...)` 或 `marine-extremes-merge "events.shard_*_of_0016.parquet" -o events.parquet [--clim-out clim.nc] [--delete-shards]` 无损合片（Parquet 采用 O(1) 内存行组流式拼接、CSR 偏移重接与 O(1) 页脚汇总归并，同样支持 NetCDF、Zarr、Feather 和 CSV，并自动校验完整性、配置哈希与空间连续性）。若目标为 Zarr 格点，可先用 `mx.init_zarr_output(..., shard_count=N)` 或 `marine-extremes-run config.yaml --init-zarr --shards N` 按分片宽度最大公约数严格对齐块边界，再并发执行 `--shard auto --zarr-region` 零合并直写各自空间区域，无任何分块锁冲突（事件表写入配套分片 Parquet）。
- **多格式单文件输出、`clim_out`、紧凑 Parquet 与 O(1) 汇总：** 按 `out=...` 后缀输出单个 `.nc`、`.mat`（无 2 GB 上限的 v7.3 HDF5，可选结构体或兼容 `m_mhw1.0` 的 `detectc` 元胞布局）、`.zarr`、`.npz`、`.parquet`（浮点指标列采用 `zstd` + `BYTE_STREAM_SPLIT` 编码、按 `262,144` 行合并行组、可选 `events_dtype="float32"`，并在页脚缓存事件汇总元数据使 `res.summary()` 与重开文件后瞬时返回）、`.feather` 或 `.csv` 文件；另支持 `out_format="csv_entries"` 与 `res.events.to_entries()`，按时间排序导出 `YYYYMMDD-YYYYMMDD` 和 `5°N, 170°W` 条目表。传入 `clim_out="clim.nc"`（或 `.zarr`）及可选 `return_valid_count=True`，可在写表格文件的同一遍顺带流式落盘气候态与 `n_valid`；传入 `progress=True` 向 `stderr` 输出分块进度与 ETA，结构化耗时拆解（含 `prep_sec`）始终保存在 `result.metadata["timing_breakdown"]`。
- **O(1) 单格点检索与汇总：** 事件表按展平格点有序存储，`.nc`、`.mat`、`.zarr`、`.npz` 和 `.parquet` 内嵌 `int64` CSR 偏移（`grid_offsets`）；`res.events.sel(...)` 可直接从磁盘读取单个格点，`count_map()` 无需扫表即可生成空间计数图。
- **五类气候态基线：** 提供 `FixedBaseline`（支持外部 `clim_data` 跨情景对照）、`DetrendedBaseline`（线性或二次 OLS 去趋势，默认 `deseasonalize=True` 联合去季节循环）、`MovingBaseline`（多年滑窗，边缘可选 `clamp`/`shrink`，相邻年份采用增量分位数归并加速）、`FixedThreshold` 和 `ExternalClimatology`。
- **多日历、月尺度与标准差阈值：** 支持公历与 CMIP6 `cftime` 日历（`standard`、`proleptic_gregorian`、`noleap`/`365_day`、`360_day`、`all_leap`/`366_day`），支持 `freq="monthly"` 月尺度检测（Jacox et al., 2020），并在 `threshold_method="percentile"` 之外提供 `threshold_method="std"`（气候态均值 ± k 倍标准差，参数 `std_high` / `std_low`）。
- **五套跨工具兼容预设：** 通过 `compat="standard"`、`"m_mhw"`、`"m_mhw_python"`、`"oliver"` 或 `"heatwaveR"` 对齐分位数插值、阈值不等号、2 月 29 日处理与方差 `ddof`。
- **缺测插补与物理下界处理：** 支持仅作用于检测阶段的 `max_pad_length` 短缺测插值、`min_valid_fraction` / `min_valid_count` 稀疏采样过滤（循环平滑不向外渗透 `NaN`）、`event="both"` 阈值交叉守卫、`truncated_start`/`truncated_end` 边界标记和 `lower_bound`（`flag`/`mask`/`floor`）。全 NaN 陆地像元默认 `0 ms` 跳过，去海冰和质控通过 `mx.build_mask(...)` 按需显式开启。
- **惰性掩膜构造与日期对齐：** `mx.build_mask(...)` 可将布尔数组、海冰/质控辅助变量（支持 `aux_min`/`aux_max`、`aux_inclusive`、视同 `NaN` 的缺测码 `aux_na_value` 与强制剔除坏值码 `aux_exclude_value`）或数值区间规则转为 `step` / `pixel` 粒度掩膜；普通单文件 NetCDF/Zarr 无需 Dask 即返回零拷贝 `LazyMask`，且 `valid_range`/`exclude_value` 直接复用已读入内存的主数据瓦片，不重复读盘。当海温与辅助掩膜存在时间维名差异（如 `valid_time` 与 `time`）、时刻偏移（`12:00` 与 `00:00`）或 `float32`/`float64` 坐标尾差时，传入 `align_time="date"` 按日历日自动对齐。
- **CF 元数据解析：** 内置轻量 CF 解析器（可选接入 `cf-xarray`），自动识别 `valid_time`、`time_counter`、`ocean_time` 等时间维，跳过 `*_bnds`/`grid_mapping` 等辅助变量，匹配 `standard_name` 与海洋变量别名，并在开尔文数据搭配摄氏度 `lower_bound` 时发出提醒。
- **Agent Skill 与 MCP 服务：** 附带编程助手技能文档 [skills/marine-extremes/SKILL.md](skills/marine-extremes/SKILL.md) 及可选本地 stdio MCP 服务（`marine-extremes-mcp`），提供 `inspect_dataset`、`run_config`、`detect_extremes`、`query_events` 和 `summarize_result` 五个工具。

## 性能与精度验证

![marine-extremes 纯全球 7 工具性能、峰值内存与扩展性对比](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_perf_zh.png)

![marine-extremes 跨工具数值精度与逐事件一致性验证](https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/docs/figures/benchmark_accuracy_zh.png)

所有测试都在双路 Intel Xeon Gold 6132 节点（28 核，220 GiB 内存）上以独立子进程完成，输入为未裁剪的完整全球 NOAA OISST v2.1 海温（1982–2025 年）。在 `1°` 全球网格（`16,071 × 181 × 360`，`42,602` 个海洋格点外加 `22,558` 个全 NaN 陆地格点在 `0 ms` 内跳过）上，单遍检测 MHW 和 MCS 耗时 `28.94 s`（内存预读 `3.66 GiB`）或 `46.99 s`（`.parquet` 流式 `1.44 GiB`）；同样的双尾任务 `heatwave3 1.5.0` 用时 `227.86 s`（`16.18 GiB`），MATLAB `m_mhw1.0` 用时 `889.55 s`（`40.23 GiB`）。在 `0.25°` 原生全球网格（`16,071 × 720 × 1440`，`691,150` 个海洋格点，检出 `123,147,189` 条事件）上，`.parquet` 流式耗时 `18.0 分钟`、峰值内存 `5.13 GiB` PSS（`.nc` 流式检测 `17.1 分钟`、峰值 `15.00 GiB` PSS）；相比之下，`heatwave3` 仅数组重排就需要约 `267 GiB`，MATLAB `m_mhw1.0` 超过 `620 GiB`，均超出了 220 GiB 节点内存上限。

精度方面，我们在塔斯曼海 `635` 个海洋格点上启用对应 `compat` 预设逐条比对：与 MATLAB `m_mhw1.0`、`marineHeatWaves.py` 以及 `mhw-detect` 的事件起止 `100%` 一致，气候态差值约 `1e-14 °C`；与 `heatwave3` 和 `xmhw` 相比，全年 `290–300` 天的气候态完全相同（`0.0 °C`），仅在 1 月 1 日和 2 月 29 日前后 `±15` 天跨年平滑边界有不超过 `0.008 °C` 的细微差异。各配置的细分表格、进阶基线耗时和能力对照见 [图文总览页实测章节](https://radianjayjay.github.io/marine-extremes/docs/marine_extremes_overview.html#bench)，本地也可运行 `python benchmarks/bench_oisst_global.py <你的OISST文件.nc>` 复现。

## 安装

直接从 PyPI 安装预编译包（Linux、macOS、Windows 均无需本机 Rust 工具链）：

```bash
# 核心包（NumPy、Pandas、PyArrow、Xarray）
pip install marine-extremes

# 推荐：附带全部 I/O 后端（NetCDF4、HDF5/MAT、Zarr、cftime、Dask、cf-xarray）
pip install "marine-extremes[io]"
```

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
- `marine-extremes[dev]`：`pytest`、`maturin`

从源码编译安装（需本机 Rust 工具链）：

```bash
git clone https://github.com/Radianjayjay/marine-extremes.git
cd marine-extremes
pip install maturin
maturin develop --release --extras io,mcp   # 如不需要 MCP 服务可省略 ,mcp
```

## 快速上手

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
    memory_limit="8GB",              # 预算达到原数组约 2 倍时触发单遍内存预读，否则自动分块或暂存转置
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

# 导出完整列式 DataFrame（中小型结果）
df_all = res.events.to_pandas()

# 直接重新打开任意已保存结果
res2 = mx.open("outputs/oisst_mhw.nc")

# 导出单文件 MATLAB v7.3 .mat（结构体或 detectc 元胞）或 Zarr
res.to_mat("outputs/oisst_detectc.mat", layout="detectc")
res.to_mat("outputs/oisst_v73.mat", layout="v73")
res.save("outputs/oisst_mhw.zarr")
```

运行无需外部数据的示例脚本：

```bash
python examples/quickstart.py
```

## 结合 AI Agent 使用（Skill 与 MCP）

### Agent Skill（推荐用于编程 Agent）

如果你的编程 Agent 可以运行本地 Python（如 Claude Code、Codex、Cursor、Antigravity、Windsurf、OpenCode），安装 `marine-extremes[io]` 后，把 [skills/marine-extremes/SKILL.md](skills/marine-extremes/SKILL.md) 放进对应工具的 skills 目录即可：

```bash
# 从本地仓库复制（按实际使用的工具保留对应目录）
mkdir -p ~/.claude/skills/marine-extremes ~/.codex/skills/marine-extremes
cp skills/marine-extremes/SKILL.md ~/.claude/skills/marine-extremes/SKILL.md
cp skills/marine-extremes/SKILL.md ~/.codex/skills/marine-extremes/SKILL.md

# 若直接通过 PyPI 安装、本地未克隆仓库，可直接下载
curl -fsSL https://raw.githubusercontent.com/Radianjayjay/marine-extremes/main/skills/marine-extremes/SKILL.md \
  -o ~/.claude/skills/marine-extremes/SKILL.md
```

无论是否安装了 `SKILL.md`，都可以把下面这段话直接发给 AI 助手（把里面的海温 / MHW 和 MCS 换成盐度、`pCO2`、pH、溶解氧或对应的文件目录就行）：

> “请用 Python 库 `marine-extremes`（`import marine_extremes as mx`，项目主页 https://github.com/Radianjayjay/marine-extremes ）帮我识别 `data/sst_*.nc` 中的 MHW 和 MCS，结果保存到 `outputs/`。先问我运行方式和运行位置，然后马上把配置生成器网页（https://radianjayjay.github.io/marine-extremes/docs/config-builder.html 或本地 `docs/config-builder.html`）交给我，路径按我写的原样填好；变量名、日期和其余设置我在网页上点选，下载 `config.yaml` 交回给你。不要提前打开、检查或搜索我的数据文件，运行时会自动校验。遇到具体问题再查项目文档。只有我打不开网页时，才改用选择题问参数。”

助手收到后只会先问一句在哪跑、谁来跑（本机、SSH 计算节点还是 PBS/Slurm 作业），然后把 [配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html) 网页发给你；等你把导出的 `config.yaml` 发回去，它就会调用 `marine-extremes-run config.yaml` 开跑。装好 `SKILL.md` 后提示词不用改，只是额外多了无浏览器终端弹窗回退、远程安装脚本生成和大网格后台巡检几条习惯；如果提问时你已经写全参数或直接让它用默认设置，助手会跳过网页直接运行。

### 可选本地 stdio MCP 服务（供桌面端/对话式 AI 客户端使用）

如果所用 AI 客户端不能直接执行本地 Python 脚本（如 Claude Desktop、Cherry Studio），可以安装可选 `mcp` 依赖（兼容 MCP Python SDK v1 与 v2）：

```bash
pip install "marine-extremes[io,mcp]"
```

在客户端 MCP 配置中加入：

```json
{
  "mcpServers": {
    "marine-extremes": {
      "command": "marine-extremes-mcp"
    }
  }
}
```

如果桌面端客户端未继承你的 Conda/虚拟环境 `PATH`，可直接指向该环境中的 Python 解释器：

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

| MCP 工具 | 用途 |
| --- | --- |
| `inspect_dataset` | 检测前查看变量名、维度、1D 坐标范围（提示多维曲线坐标）、CF 日历、单长度维与开尔文/摄氏度提醒。 |
| `run_config` | 从一个 `config.yaml` 运行检测（所有 `detect()` 参数集中在这一个文件，与 `marine-extremes-run` 命令行一致），返回元数据、警告与样本行。 |
| `detect_extremes` | 按固定、去趋势、滑动或固定阈值基线流式检测（支持 `percentile` / `std` 阈值、带经度绕回的 1D `region` 裁剪、`clim_dtype`、`events_dtype`、`clim_out`、`return_valid_count`、`io_strategy`、`spool_dir`、分方向 `intensity_high_ts` / `intensity_low_ts` 与 `out_format="csv_entries"`），将结果写入单个 `out` 文件，返回元数据、警告与最多 50 条样本行，并拒绝覆盖输入文件或非 Zarr 目录。 |
| `query_events` | 用 CSR 索引按 `coords` 或 `indices` 做 O(1) 单点查询，或按事件类型、持续天数、等级与 `YYYY` / `YYYY-MM` / `YYYY-MM-DD` 日期分块筛选，支持 Top-K 排序（最多 500 条）和 `limit=0` 计数。 |
| `summarize_result` | 按有界分块统计像元覆盖、事件类型/等级/起始年份分布、持续时间与最大绝对强度，不把整张事件表载入内存。 |

`detect_extremes` 会直接把格点场写入 `out` 文件，只向对话返回摘要信息和少量样本行，避免大数组挤占上下文。0.25° 全球多十年这类长任务建议由助手生成脚本在后台运行，不要在单次 MCP 调用中同步等待，以免客户端超时。

### 远程服务器（只有 SSH 终端 + 文件传输工具）

如果数据存放在仅通过 SSH 终端和 SFTP 访问的服务器上，服务器端无需安装 AI 工具，也无需配置 `~/.ssh/config`，只需安装 `marine-extremes` 包。

给本地助手发送这段话即可：

> “我的数据在服务器上，我只会用 SSH 终端和文件传输工具访问，你看不到那些文件，不要在本地找。请用 `marine-extremes`（https://github.com/Radianjayjay/marine-extremes ）：给我配置生成器网页选参数，然后生成安装脚本和 config.yaml，我自己上传并粘贴执行命令。”

助手会生成两个文件：

- `setup_marine_extremes.sh`：一次性环境准备脚本，自动检测或创建 Python 环境并安装 `marine-extremes[io]`（在老版 HPC 系统上先锁定 `pyarrow<21`，避免触发源码编译）。
- `config.yaml`：包含你在网页上选好的数据路径、基线、掩膜和输出设置。

后续只需四步：

1. 用文件传输工具把两个文件上传到服务器工作目录。
2. 在 SSH 终端中执行一次 `bash setup_marine_extremes.sh`。
3. 运行 `marine-extremes-run config.yaml`（或 `python -m marine_extremes.config config.yaml`）；长任务可挂后台：`nohup marine-extremes-run config.yaml > run.log 2>&1 &`。
4. 待 `run.log` 显示完成后，下载输出文件和 `run.log` 回本地分析。

以后调整参数只需修改 `config.yaml` 重跑，不用改 Python 脚本。若中途报错，把 `run.log` 末尾的报错贴回给助手，由它给出修正命令。

## 输入、参数与输出参考

`mx.detect()`、`mx.compute_climatology()` 和 `mx.open_spool()` 支持单个 NetCDF、多文件通配符、Zarr、`xarray`、`pandas.Series` 和 `numpy.ndarray` 输入以及公历/CMIP6 `cftime` 多日历；支持五类基线（`FixedBaseline`、`DetrendedBaseline`、`MovingBaseline`、`FixedThreshold`、`ExternalClimatology`）、分位数或标准差阈值（`threshold_method="percentile" | "std"`）、带别名匹配与跨经线绕回的 1D `region` 裁剪、五套跨工具 `compat` 预设、`mx.build_mask(...)` 惰性掩膜（可选 `align_time="date"`）、单遍副输出 `clim_out` 与 `return_valid_count`、`events_dtype`、`.nc`/`.mat`（v7.3 / `detectc`）/`.zarr`/`.npz`/`.parquet`/`.feather`/`.csv`/`csv_entries` 输出，以及原生 HPC 空间分片（`marine-extremes-run --shard auto`、`marine-extremes-merge` 与 Zarr `--init-zarr --shards N` / `--zarr-region`）。

完整的输入形式、参数可选项与输出字段说明都在 [docs/reference.zh-CN.md](docs/reference.zh-CN.md) 里：

- [支持的输入类型与时间坐标](docs/reference.zh-CN.md#支持的输入类型)
- [全部检测参数与 `mx.build_mask` 掩膜示例](docs/reference.zh-CN.md#检测参数说明)
- [基线类型](docs/reference.zh-CN.md#基线类型) 与 [跨工具兼容预设](docs/reference.zh-CN.md#跨工具兼容预设)
- [输出格式、格点变量与事件表字段说明](docs/reference.zh-CN.md#输出格式)
- [单机与 HPC 集群分片](docs/reference.zh-CN.md#单机与-hpc-集群分片)（Slurm、PBS、`marine-extremes-merge` 与 Zarr 零合并并发写入）

想一边改配置一边查阅这些说明，可以直接打开带内置参数参考弹窗（支持分节浏览、全文搜索和表单项跳转）的 [可视化配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html?ref=params)，或者翻阅根目录带双语注释的 [config.yaml](config.yaml)。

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
│   ├── py_plans.rs                   # 编译态 PyO3 执行计划（FixedPlan、MovingPlan、CurvesPlan）与内联瓦片汇总
│   ├── array_ops.rs                  # 零拷贝有效行扫描、缓存分块转置与 Rayon 原地掩膜（apply_mask_inplace）
│   ├── spool_io.rs                   # 后台双缓冲 SpoolWriter（posix_fadvise）与融合流式读转置（read_spool_strip_into）
│   ├── baseline/                     # OLS 去趋势、WindowPlan、MovingSchedule 与循环平滑子模块
│   ├── compat.rs                     # 跨工具数值兼容枚举与内核参数
│   ├── quantile.rs                   # Type-7 与 Type-5（Hazen）分位数实现
│   └── detect.rs                     # 短缺测插值、阈值扫描、传递合并间隙、事件指标与分级
├── python/marine_extremes/           # Python 编排与单文件持久化层
│   ├── __init__.py                   # 公共导出接口（detect、compute_climatology、open_spool、merge_shards、init_zarr_output、build_mask、open、各类基线）
│   ├── api.py                        # 高层入口（detect、compute_climatology、open_spool）
│   ├── baselines.py                  # 基线规格定义与 PreparedBaseline 执行适配器
│   ├── calendar.py                   # 公历/cftime 统一编码、时段切片与日期/CF 时间编解码
│   ├── catalog.py                    # 规范 EventSchema、EventStore 抽象与 CSR 索引 EventCatalog
│   ├── cf.py                         # 内置轻量 CF 解析与可选 cf-xarray 支持
│   ├── compat.py                     # 跨工具数值兼容预设
│   ├── config.py                     # YAML/JSON 配置加载器与 marine-extremes-run 命令行（--shard、--init-zarr、--zarr-region）
│   ├── io/                           # 单文件持久化子包（OutputSpec、ResultSink、ClimSideWriter 与各格式适配器）
│   ├── masking.py                    # 显式惰性布尔掩膜构造器（build_mask、align_time="date"）与输入掩膜校验适配
│   ├── mcp_server.py                 # 可选本地 stdio MCP 服务（5 个 AI 工具接口）
│   ├── result.py                     # DetectResult 结果容器（save、to_mat、open、to_dataset）
│   ├── runtime.py                    # 调度器/cgroup 内存预算、Rayon CPU 配额封顶、挂载点探测与本地高速暂存选择
│   ├── sharding.py                   # 零通信空间分片、marine-extremes-merge 无损合片命令行与 Zarr 并发区域初始化
│   ├── spool.py                      # 临时分块二进制 spool（TileSpoolStore）与可复用 SpoolHandle
│   └── streaming.py                  # 多文件通配符懒加载、单维压缩、区域切片与内存分块
├── skills/marine-extremes/SKILL.md   # Agent Skill（Claude Code / Codex / Cursor 等）
├── tests/                            # 按领域组织的测试套件（检测、基线、日历、掩膜、I/O、分片、暂存、CF、MCP、压测）
├── examples/
│   └── quickstart.py                 # 无需外部数据的快速入门脚本
├── benchmarks/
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

`marine-extremes` 专门解决 1D 至 4D 逐格点极端事件检测与单文件落地，会自动跳过全 NaN 陆地格点。默认 `mask=None` 时不改写或剔除有效海洋数值；需要去海冰、做质控或圈研究区时，再拿 `mx.build_mask(...)` 构造掩膜传进 `detect` 或 `compute_climatology`。3D/4D 空间连通体目标追踪、垂向热含量积分和垂向模态分类不在这个包的范围内。

## 开发与测试

```bash
# 运行 Rust 单元测试
cargo test --lib

# 构建 Release 扩展并安装可选 I/O、MCP 与开发依赖
maturin develop --release --extras io,mcp,dev

# 运行完整 Python 测试套件（若本机已安装 MATLAB 则自动包含 R2025b 核对）
pytest -v

# 运行合成规模吞吐基准
python benchmarks/bench_global_scale.py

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

> Ren, J. (2026). *marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes* (Version 0.1.18) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24579203

```bibtex
@software{marine_extremes,
  author    = {Ren, Jie},
  title     = {marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes},
  version   = {0.1.18},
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
