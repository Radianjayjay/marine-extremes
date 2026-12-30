# marine-extremes 完整参考：输入、参数与输出格式

[English](reference.md) | **简体中文** | [返回 README](../README.zh-CN.md)

本手册介绍 `mx.detect()`、`mx.compute_climatology()`、`mx.open_spool()`、`mx.open_shards()`、`mx.build_mask()`、`mx.merge_shards()` 和 `mx.init_zarr_output()` 的用法，列出各项参数、基线算法、兼容预设和输出字段。

**先选变量，再选检测方向。** 一次检测针对一个海洋标量。例如，设置 `var="so", event="both"` 可同时识别高盐和低盐事件。若要分析低溶解氧事件，先核对文件中的变量名和单位，再设置 `var="o2", event="low"`。这些变量名只是示例。按分位数检出的低值表示相对于基准期偏低。研究中若对低氧有明确的浓度标准，请用 `FixedThreshold` 指定相同单位的下阈值。

可以在[配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html?ref=params)中查阅参数、下载配置或复制含 YAML 的 AI 提示词，也可以直接编辑带双语注释的 [config.yaml](../config.yaml)。

**1.0.0**　使用同一仓库中的 [配置网页](config-builder.html) 和 [Skill](../skills/marine-extremes/SKILL.md)。README 提供[新手提示词](../README.zh-CN.md#prompts)和 [MCP 设置](../README.zh-CN.md#agent-setup)。

- [支持的输入类型](#支持的输入类型)
- [检测参数说明](#检测参数说明)
- [基线类型](#基线类型)
- [跨工具兼容预设](#跨工具兼容预设)
- [输出格式](#输出格式)
- [单机与 HPC 集群分片](#单机与-hpc-集群分片)
- [MCP 数据检查与运行](#mcp-数据检查与运行)
- [MCP 分片查询](#mcp-分片查询)
- [v1.0 API 新增](#v10-api-新增)
- [v0.2.x → v1.0.0 迁移与兼容指南](#v02x--v100-迁移与兼容指南)

## 支持的输入类型

`mx.detect(data, ...)` 与 `mx.compute_climatology(data, ...)` 支持下面七类输入，读入后会整理成“一个时间维 + 零或多个空间/深度维”的统一结构：

| 输入形式 | 示例 | 打开与解析方式 |
| --- | --- | --- |
| 单个 NetCDF 文件（`.nc`、`.nc4`、`.cdf`） | `"data/OISST_1982_2025.nc"` | 用 `xr.open_dataset` 懒加载，自动解析 CF 元数据、打包整型缩放和 `cftime` 日历，不会一次性把整张网格读进内存。 |
| 多文件通配符或路径列表 | `"data/sst.*.nc"` 或 `["2020.nc", "2021.nc"]` | 流式读取器按时间顺序惰性打开同一网格上的文件。单分块任务可并行读取多个文件。 |
| Zarr 存储目录（或 Zarr 列表/通配符） | `"data/oisst.zarr"` | 用 `xr.open_zarr(..., consolidated=False)` 懒加载（多个存储传 `engine="zarr"` 给 `open_mfdataset`）。 |
| `xarray.DataArray` | `ds["sst"]` | 直接使用内存或 Dask 分块数组，沿用已有维度名与属性。 |
| `xarray.Dataset` | `xr.open_dataset(...)` | 按 `var` 取变量；如果去掉 CF 辅助变量（`bounds`、`climatology`、`ancillary_variables`、`coordinates`、`grid_mapping`、`cell_measures`）后只剩一个科学变量，不传 `var` 也能自动识别。 |
| `pandas.Series` | `pd.Series(sst, index=dates)` | 按单点时间序列处理。默认使用 `series.index` 作为时间轴，也可通过 `time=...` 指定。 |
| `numpy.ndarray`（1D 至 N-D） | `arr` 配合 `time=dates` | 必须显式传入一维 `time=...`。多维数组会按 `len(time)` 自动匹配第 `0` 轴（Python/CF 排列）或第 `-1` 轴（MATLAB `m_mhw` 排列）。 |

时间戳支持 `numpy.datetime64`（`[D]`、`[s]`、`[ms]`、`[us]`、`[ns]`）、带时区的 `pandas.DatetimeIndex` 或 Python `datetime`（自动换算成无时区 UTC）、`xarray.CFTimeIndex`、`cftime.datetime`、带 `<unit> since ...` 属性的未解码 CF 数值坐标、8 位整数 `YYYYMMDD`、ISO 日期字符串以及 Python `datetime.date` / `datetime.datetime`。时间戳必须严格递增且不能有 `NaT`；`freq="daily"` 要求每天最多一条记录。若一天内有多次观测，请先按日汇总。

**用通配符或路径列表传入多个 NetCDF 文件或 Zarr 存储时，程序只沿时间轴拼接。** 即使日期不同，各文件也须覆盖相同的空间网格和深度层。请先拼好空间或深度分块，再传入单个文件、`xarray.Dataset` 或 `xarray.DataArray`。程序会按时间排序。若时间范围重叠，报错会列出两个文件名和重叠起始时间。请先去除重复时段或选定一个数据版本。

浮点网格坐标若仅有微小舍入差异，程序会发出警告，并采用最早提供该坐标的文件中的值。绝对容差为 `1e-4`，一维坐标轴的容差还受最小非零间距的十分之一限制。ORAS5 二维坐标也适用舍入容差。

多个文件中的同名静态场（如掩膜、水深）必须数值一致、缺失位置相同。请在读取前统一这些字段。两处都缺失的格点仍为缺失，程序不会跨文件逐格补缺。个别文件可以缺少时间边界等可选辅助信息。`mx.plan()` 可能将静态场的数值检查留到执行时。

### 运行提示

- **旧版 Linux 集群**。先在计算节点运行 `ldd --version`。本项目在 CentOS 6 集群上使用的运行环境为 glibc 2.17、`manylinux2014_x86_64` ABI3 wheel 和 `numpy<2.3`。若系统自带的 glibc 低于 2.17，请使用兼容的运行环境或容器。
- **日尺度基线**。预先裁剪数据或单独提供 `clim_data` 时，默认在基线期前后各保留 5 天，基线起止日期仍填写原值。若调整了 `window_half_width`，两端各保留相应天数，以便边界处的窗口取到完整样本。
- **月尺度输出**。`freq="monthly"` 时，`doy` 的 1–12 依次表示 1 月至 12 月。`mx.compute_climatology()` 和 `clim_out` 中的 `seas` 是各日历月的气候平均值，对应检测结果中的 `res.clim`。

## 检测参数说明

下面列出 `mx.detect(data, **kwargs)` 的全部参数。`mx.compute_climatology(...)` 接收输入筛选、`baseline`、阈值参数（`threshold_method`、分位数或 `std_high`/`std_low`）、平滑窗、`mask`、`compat`、`calendar`、`working_dtype`、`memory_limit` 和 `shard`，只输出气候态数据集，不做事件检测（`mx.open_spool(...)` 同样支持 `shard`）。

### 输入、时间与维度参数

| 参数名 | 默认值 | 可选值与含义 |
| --- | --- | --- |
| `data` | 必填 | 输入路径、通配符、路径序列、`xarray.DataArray`、`xarray.Dataset`、`pandas.Series` 或 `numpy.ndarray`。 |
| `var` | `None` | 精确变量名（如 `sst`、`thetao`、`so`、`ph`、`o2`、`spco2`）、CF `standard_name` 或常用海洋别名（`"sst"`、`"temp"`、`"salinity"`、`"chlorophyll"`、`"oxygen"`、`"ph"`、`"pco2"` / `"co2"`）。文件中只有一个主变量时可省略。含多个主变量的文件（如含 `sst`、`anom`、`err`、`ice` 的 OISST）必须指定。 |
| `time` | `None` | 一维时间坐标数组。传入原始 `numpy.ndarray` 时必填；传入 `pandas.Series` 时可用它替换默认索引。 |
| `time_dim` | `"auto"` | 时间维度名。`"auto"` 依次检查 CF `axis="T"`、`cartesian_axis="T"`、`standard_name="time"`、CF 时间单位、`datetime` 类型及常见名（`time`、`valid_time`、`time_counter`、`ocean_time`、`t`、`date`、`dates`）。 |
| `squeeze_singleton` | `False` | `False` 保留全部维度。`True` 在按 `region` 裁剪后压缩长度为 1 的非时间维，但保留因裁剪而只剩一行或一列的水平维。传入维度名（如 `"depth"`）或名称列表可显式压缩指定维度，裁剪后长度不为 1 时报错。 |
| `calendar` | `None` | 显式指定日历（`"standard"`、`"gregorian"`、`"proleptic_gregorian"`、`"noleap"`、`"365_day"`、`"360_day"`、`"all_leap"`、`"366_day"`、`"julian"`）。设为 `None` 时自动读 `cftime` 日历，`datetime64` 默认按公历处理。 |
| `freq` | `"daily"` | 时间步长尺度。`"daily"` 对应 Hobday (2016) 逐日默认参数（`window_half_width=5`、`smooth_width=31`、`min_duration=5`、`max_gap=2`）；`"monthly"` 对应 Jacox (2020) 逐月默认参数（`window_half_width=0`、`smooth_width=1`、`min_duration=1`、`max_gap=0`）。 |
| `detect_period` | `None` | 传入 `(start, end)`（日期字符串、整数年份或 `None` 表示不设上限）限定输出事件与格点时间序列的连续时段，只控制输出窗口，与气候态基准期互不影响；`None` 对全时段检测。按指定的日期精度判断，边界超出输入范围时会发出警告并取交集。没有交集时报错。 |

### 事件、基线与算法参数

| 参数名 | 默认值 | 可选值与含义 |
| --- | --- | --- |
| `event` | `"high"` | `"high"`（别名 `"mhw"`）检测高值事件，`"low"`（别名 `"mcs"`）检测低值事件。`"both"` 对同一变量同时检测两个方向，共用一套气候态。Python 的 `mx.detect()` 默认只检测高值。配置生成器的初始设置、示例 YAML 和 MCP 的 `detect_extremes` 均为 `"both"`。 |
| `baseline` | `None` | 气候态基线定义：`None` 以全时段构建 `FixedBaseline()`；传入 `(start, end)` 二元组等价于 `FixedBaseline(start, end)`；或传入 `FixedBaseline`、`DetrendedBaseline`、`MovingBaseline`、`FixedThreshold`、`ExternalClimatology` 实例。 |
| `threshold_method` | `"percentile"` | 气候态基线的阈值规则：`"percentile"`（Hobday 2016 / Jacox 2020 分位数）或 `"std"`（均值 ± k 倍标准差：`mean + std_high * std` / `mean - std_low * std`，使用 `compat.var_ddof`，默认 `1`）。 |
| `pctile_high` | `0.90` | `threshold_method="percentile"` 且 `"high"`/`"both"` 模式使用的上百分位阈值，支持 `[0, 1]`（如 `0.90`）或 `(1, 100]`（如 `90`）。若两项分位参数均非 `None`，会校验 `pctile_low < pctile_high`；因此在 `event="high"` 下设置 `pctile_high <= 0.10` 时请显式传 `pctile_low=None`。 |
| `pctile_low` | `0.10` | `threshold_method="percentile"` 且 `"low"`/`"both"` 模式使用的下百分位阈值，支持 `[0, 1]` 或 `(1, 100]`。当两项均提供时须满足 `pctile_low < pctile_high`；在 `event="low"` 下设置 `pctile_low >= 0.90` 时请显式传 `pctile_high=None`。 |
| `std_high` | `1.0` | `threshold_method="std"` 且 `"high"`/`"both"` 模式使用的上阈值标准差倍数（须 `> 0`）。 |
| `std_low` | `1.0` | `threshold_method="std"` 且 `"low"`/`"both"` 模式使用的下阈值标准差倍数（须 `> 0`）。 |
| `window_half_width` | `None` | 计算逐日/逐月气候态与分位阈值时，每个年积日前后取样的半窗宽（`+/- w`）。`None` 在 `"daily"` 下取 `5`（11 天窗），在 `"monthly"` 下取 `0`；须 `>= 0`。 |
| `smooth_width` | `None` | 对季节气候态与阈值做跨年循环滑动平均的窗宽。`None` 在 `"daily"` 下取 `31`，在 `"monthly"` 下取 `1`（不平滑）；须 `>= 1`。 |
| `min_duration` | `None` | 构成一次事件所需的最少连续超阈值步数。`None` 在 `"daily"` 下取 `5`，在 `"monthly"` 下取 `1`；须 `>= 1`。 |
| `max_gap` | `None` | 两段同方向的事件各自达到最短持续时间后，若中间间隔不超过此步数，就合并为一次事件。相邻多段可依次合并。`None` 在 `"daily"` 下取 `2`，在 `"monthly"` 下取 `0`（不合并）；须 `>= 0`。 |
| `compat` | `"standard"` | 数值兼容性预设名（`"standard"`、`"m_mhw"`、`"m_mhw_python"`、`"oliver"`、`"heatwaveR"`）或自定义 `mx.CompatProfile(...)` 实例。 |

用 `event_type` 区分高值和低值事件。`int_mean` 和 `int_cum` 计入合并间隔内的有效距平，均值或累积值的符号可能因此反转。低值事件达到 1 级及以上时，格点等级用负数表示；`int_std`、`int_var`、`rate_onset`、`rate_decline` 与 `category_max` 均为非负值。

### 缺测与物理下界保护参数

| 参数名 | 默认值 | 可选值与含义 |
| --- | --- | --- |
| `max_pad_length` | `0` | 只在检测阶段线性填补序列中间不超过该步数的短 `NaN` 缺口（气候态估计不插值，首尾 `NaN` 和更长缺口也不补）；`0` 关闭插值。 |
| `min_valid_fraction` | `0.0` | 某日序取样窗内要求的最少有效像元比例（`0.0` 至 `1.0`，海冰边缘常用如 `0.5`）。低于阈值时该日气候态与阈值记为 `NaN`，且循环平滑阶段不会向邻日扩散 `NaN`。 |
| `min_valid_count` | `0` | 某日序取样窗内要求的最少有效样本个数（非负整数，`0` 表示不限），与 `min_valid_fraction` 同时生效。调用 `detect(..., return_valid_count=True)` 或 `compute_climatology(..., return_valid_count=True)` 可返回过滤前每 DOY 的 `n_valid` 供质控。 |
| `lower_bound` | `None` | 与输入同单位的物理下限（如摄氏度海温冰点 `-1.8`、开尔文海温 `271.35`，或盐度、`pCO2`、溶解氧、叶绿素等非负物理量的 `0.0`）。若单位像开尔文、下界填得像摄氏度，会自动发 `UserWarning` 提醒。 |
| `bound_policy` | `"flag"` | 设定 `lower_bound` 后，`"flag"` 正常检测，只标记接近下界的低值事件（见 `near_lower_bound`）；`"mask"` 在气候态或低阈值不高于 `lb + tol` 时跳过该步的低值检测。float64 取 `tol = 1e-9`，float32 取 `tol = max(1e-9, 4 * eps32 * abs(lb))`；`"floor"` 将观测、`clim` 与阈值统一截断到 `lower_bound` 以上。 |
| `mask` | `None` | 可选布尔掩膜（`numpy.ndarray`、`xr.DataArray` 或 `mx.LazyMask`，`True=保留`、`False=排除`），同样支持传入 `compute_climatology(...)`。默认 `None` 不做额外剔除，只自动跳过全 `NaN` 陆地像元；静态空间掩膜会在 `0 ms` 内跳过 `False` 格点，时变 `LazyMask` 或 Dask 分块掩膜严格按 `memory_limit` 惰性计算。 |
| `region` | `None` | 可选空间子区域，维度 -> `[最小值, 最大值]`（经度按 `[西界, 东界]`，如 `{"lat": [-35, -25], "lon": [145, 160]}`）；自动匹配 `lat`/`latitude`、`lon`/`longitude`、`depth`/`lev`，支持 `0–360°`/`-180–180°` 自动换算及跨 `180°`/`0°` 经线（如 `lon: [170, -170]`）。一维坐标轴和配套掩膜在分块前同步裁剪。非结构网格和曲线网格有成对辅助经纬度时，保留网格形状，屏蔽坐标无效或区域外的格点。事件目录按相同边界筛选。若维度索引已命名为 `lat` 或 `lon`，地理查询优先使用物理经纬度，输出中重名的物理坐标使用 `aux_lat` 或 `aux_lon`，保留原维度索引。 |

### 可选显式掩膜与海冰预处理（`mx.build_mask`）

未传 `data` 时，带维度名的 `mask` 和 `aux` 按维度并集广播。例如，`(lat, lon)` 空间掩膜与 `(time,)` 质控标记组合后，每个日期、每个格点都有一个掩膜值。共享坐标必须能对齐，文件输入仍按需读取。

默认 `mask=None` 时，所有有限海洋观测值原样保留，只自动跳过全 `NaN` 陆地像元。要剔除海冰、过滤质控标记或圈定 ROI，提前调用 `mx.build_mask(...)` 构造惰性布尔掩膜，再传给 `mx.detect(..., mask=...)`。普通单文件 NetCDF/Zarr（不传 `chunks=` / 无需 Dask）会返回零拷贝 `mx.LazyMask` 按分块惰性求值（需要显式数组时调用 `.to_dataarray()` / `.compute()`）；作用于主变量的数值/区间规则直接复用已读入内存的分块、不重复读盘，`config.yaml` 中的单文件未缩放整型 `aux_file` 会保留紧凑整型并自动将 CF `_FillValue` 归入 `aux_na_value`：

```python
import xarray as xr
import marine_extremes as mx

with xr.open_dataset("OISST_1982_2025.nc", chunks={"time": 2000}) as ds:
    sst = ds["sst"].isel(zlev=0)
    # 1. 按专门海冰变量筛选（OISST 无冰开阔海面 ice 为 NaN，必须显式传 aux_nan_as_valid=True；
    #    aux_inclusive=False 可精确表达 SIC < 0.15；原始 uint8 海冰缺测码 255 用 aux_na_value=255 视同 NaN，
    #    强制剔除质控坏值则用 aux_exclude_value）
    ice_mask = mx.build_mask(aux=ds["ice"].isel(zlev=0), aux_max=0.15, aux_inclusive=False, aux_nan_as_valid=True)
    # 2. 或按自定义数值/区间屏蔽整像元或单日（例如屏蔽接近冰点 -1.8 degC 的步长）
    val_mask = mx.build_mask(sst, exclude_value=-1.8, scope="pixel", max_excluded_fraction=0.05)
    # 3. 也可直接传入已有布尔掩膜（若 True 表示剔除，加 invert_mask=True），再传入 detect(..., mask=...)
    res = mx.detect(sst, event="both", mask=ice_mask, out="oisst_ice_free.nc")
```

### 输出控制、精度、内存与落盘参数

| 参数名 | 默认值 | 可选值与含义 |
| --- | --- | --- |
| `return_clim` | `True` | 是否输出/写入 `clim`、`thresh_high` 与 `thresh_low` 格点场（需所用基线生成且输出格式支持格点）。 |
| `return_valid_count` | `False` | 是否输出每个 DOY 的有效样本数 `n_valid`（`int32`，陆地/无效像元为 `0`），同时写入格点输出与 `clim_out`；需使用生成气候态的基线。 |
| `return_intensity_ts` | `True` | 是否输出逐时间步 Hobday 强度（`value - clim`，事件外为 `0.0`，陆地或缺失为 `NaN`）：输出合并的 `intensity_ts`，并在启用相应方向时分别输出高值事件强度 `intensity_high_ts`（`event` 为 `"high"`/`"both"`）与低值事件强度 `intensity_low_ts`（`event` 为 `"low"`/`"both"`）。设 `False` 可节省体积。 |
| `return_daily_category_ts` | `True` | 是否输出 `int8` 逐日 Hobday (2018) 等级格点 `daily_category_ts`（高值 `+1` 至 `+4`，低值 `-1` 至 `-4`，事件外或合并间隔内未达到 1 级的有效时步为 `0`，陆地或缺测为 `-128`）。 |
| `return_event_category_ts` | `False` | 是否输出/写入 `int8` 格点 `event_category_ts`，事件期间每个时间步都记录该事件的最高等级，正负号表示方向。 |
| `return_diagnostics` | `False` | 在结果中加入观测距平、标准化距平、有效性、超阈值和合并事件数组。标准化距平使用检测时段内的有限观测值及总体标准差（`ddof=0`），计算先于检测补值和下界处理。要求内存或格点输出（`.nc`、`.zarr`、`.npz` 或 MATLAB v7.3）；不支持表格和 MATLAB `detectc` 输出。 |
| `working_dtype` | `"float32"` | 默认使用单精度输入缓冲，可将缓冲区与 `transpose_spool` 临时条带的大小减半。CF 解码和 Rust 内核计算使用 `float64`。传 `"float64"` 可保留解码后的双精度，传 `"auto"` 则根据数组类型和原始存储编码选择精度。已经舍入为单精度的数组转回双精度也无法恢复原值。 |
| `clim_dtype` | `"float64"` | `clim`、`thresh_high` 与 `thresh_low` 的存储精度：`"float64"` 或 `"float32"`（设为 `"float32"` 可将气候态体积与写入耗时减半，搭配 4D `MovingBaseline` 尤为明显）。 |
| `intensity_dtype` | `"float64"` | `intensity_ts`、`intensity_high_ts` 与 `intensity_low_ts` 的输出与存储精度：`"float64"` 或 `"float32"`（可将强度时间序列内存与文件体积减半）。 |
| `events_dtype` | `"float64"` | 事件表浮点指标列（`int_max`、`int_mean`、`int_cum`、变化率、等级占比）的存储精度：`"float64"` 或 `"float32"`（Parquet 体积约降 40–50% 且加速下游扫表）。 |
| `align_time` | `"exact"` | 掩膜/辅助变量时间与坐标对齐方式：`"exact"`（默认严格对齐）或 `"date"`（自动对齐 `valid_time`/`time` 等时间维名、按日历日匹配 12:00 与 00:00、兼容 `float32`/`float64` 坐标精度差异；真正跨日错位仍显式报错）。 |
| `memory_limit` | `"auto"` | 空间分块估算的内存上限：`"auto"`（取可用内存的 80%）、整数字节数或字符串（如 `"512MB"`、`"4GB"`、`"8GiB"`）。cgroup/PBS/Slurm 硬限额优先于 80% 可用内存比例与 512 MiB 下限（`R01`）。未设置 `RAYON_NUM_THREADS` 时，Rayon 线程池也会自动按 `$SLURM_CPUS_PER_TASK` / `$PBS_NP` / `$NCPUS` / CPU 亲和度封顶。 |
| `io_strategy` | `"auto"` | `"auto"` 在分块与文件空间块对齐时直接读取。其他情况下，内存占用 `<= 50% memory_limit` 时采用单遍分批内存预读（含时变掩膜）；若内存装不下且检测到压缩全帧 NetCDF（`>= 4` 个分块）且磁盘剩余空间 `>= 1.15x` 则自动切换 `"transpose_spool"` 临时落盘转置，否则退回 `"tile"`。也可显式指定 `"tile"`、`"preread"` 或 `"transpose_spool"`。 |
| `spool_dir` | `None` | `io_strategy="transpose_spool"`（或 `"auto"` 自动触发时）临时未压缩条带文件的存放目录；采用 Rust 后台双缓冲写入器配合本地文件预分配、融合流式读转置（`read_spool_strip_into`）与顺序条带缓存。在支持的 Linux 本地文件系统上，仅当暂存量超过自动探测内存预算的三分之二时，写入器才会请求释放页缓存。为 `None` 时优先使用节点本地高速盘（`$SLURM_TMPDIR`、`$PBS_JOBFS`、`$JOBFS`、`$LOCAL_SCRATCH`、`$LSCRATCH`，需本地文件系统且剩余空间 `>= 1.15x`），其次 `$TMPDIR`/`/tmp`，不足时回退到 `out` 所在目录（若落在 NFS/Lustre/GPFS 等网络盘会发出告警），运行结束或出错时自动清理。若同一数据源需跑多个基线方案（如 `FixedBaseline` + `MovingBaseline`），可用 `with mx.open_spool(data, mask=..., spool_dir=..., progress=True) as sp:` 一次性解压落盘并共享给多次 `mx.detect()` / `mx.compute_climatology()` 调用。 |
| `cache_dir` | `None` | 跨进程保留未压缩条带。仅用于原始输入，要求 `auto` 或 `transpose_spool`，不能同时传 `spool_dir`。 |
| `out` | `None` | 单目标输出路径（`.nc`、`.mat`、`.zarr`、`.npz`、`.parquet`、`.feather`、`.csv`）。`None` 将结果保存在内存中，返回 `DetectResult`。 |
| `output_layout` | `"single"` | 未分片的 NetCDF 输出可按输入文件（`"input"`）、年（`"yearly"`）、月（`"monthly"`）或纬度（`"latitude"`）拆分。 |
| `lat_chunk_size` | `None` | `output_layout="latitude"` 时每个文件的纬度行数，须为正整数，省略时取 20。 |
| `provenance` | `"full"` | 记录完整元数据、仅保留必要标识（`"minimal"`）或省略可选溯源信息（`"off"`）。分片或续跑时只能选 `"full"` 或 `"minimal"`。 |
| `resume` | `False` | 复用通过验证的输出分片，重算缺失或未通过验证的分片。须同时指定 `shard` 和 `out`。 |
| `out_format` | `None` | 强制指定输出格式，优先级高于 `out` 扩展名（若后缀对不上会自动改写成所选格式的后缀）：`"netcdf"`（`"nc"`、`"nc4"`、`"netcdf4"`）、`"mat"`（`"mat73"`、`"matlab"`）、`"mat_detectc"`（`"mat_cell"`、`"detectc"`）、`"zarr"`、`"npz"`（`"numpy"`）、`"parquet"`（`"pq"`）、`"feather"`（`"ipc"`、`"arrow"`）、`"csv"`、`"csv_entries"`（`"entries"`）。 |
| `mat_layout` | `"v73"` | `.mat` 写入布局，两档都是无 2 GB 上限的 v7.3 HDF5：`"v73"` 流式写入格点场、事件结构体与 CSR `grid_offsets`（支持 O(1) 懒查表）；`"detectc"` 缓冲组装并写入兼容 MATLAB `m_mhw1.0` 的 `MHW` 元胞结构。 |
| `clim_out` | `None` | 可选独立气候态副输出路径（`.nc`/`.zarr`），在同一次计算中流式写出 `seas`、`thresh_high`、`thresh_low`（及可选 `n_valid`、`trend_*`），即使主输出 `out` 为表格格式（`.parquet`/`.csv`/`.feather`）或纯内存也可用；格式与 `mx.compute_climatology()` 及 `ExternalClimatology.from_dataset()` 完全一致。 |
| `shard` | `None` | 0 起始空间分片规格（`"auto"`、`"i/N"`、`(i, N)` 或 `mx.ShardSpec(i, N)`，满足 `0 <= i < N`），同样支持 `compute_climatology()`、`open_spool()`、`run_from_config()` 与 `marine-extremes-run --shard`。`"auto"` 自动识别 Slurm 作业数组（`SLURM_ARRAY_TASK_ID`）、PBS 作业数组（`PBS_ARRAY_INDEX`/`PBS_ARRAYID` 配合 `PBS_ARRAY_RANGE` 或 `MX_SHARD_COUNT`）及 MPI rank/size（`OMPI_COMM_WORLD_RANK`/`SIZE`、`PMI_RANK`/`SIZE`）。除非启用 `zarr_region=True`，输出（含 `clim_out`）自动追加 `stem.shard_0000_of_0016.ext` 后缀。已有分片标签的编号和总数必须与请求一致，匹配时直接沿用。Zarr 初始化和各分片的输出精度应保持一致；降精度写入 float32 缓存后，转回 float64 无法恢复已丢失的精度。 |
| `zarr_region` | `False` | Zarr 零合并并发区域写入模式。须配合 `shard=...` 及经 `mx.init_zarr_output(..., shard_count=N)` 或 `marine-extremes-run config.yaml --init-zarr --shards N` 预初始化的 `.zarr` 存储（块边界按分片宽度最大公约数严格对齐，无分块锁冲突）。格点场直接并发写入各自空间区域、免合片；事件表写入配套分片 Parquet（`stem.shard_0000_of_0016.parquet`）。 |
| `progress` | `False` | 定期向 `stderr` 输出分块进度和预计剩余时间（同时写入 `logging.getLogger("marine_extremes")`）。结构化耗时拆解（`io_strategy`、`n_tiles`、`preread_sec`、`io_sec`、`prep_sec`、`compute_sec`、`write_sec`、`total_sec`）始终记录在返回的 `result.metadata["timing_breakdown"]`（落盘元数据记录 finalize 前的分块耗时，`.feather` 仅在内存中保留）。 |

## 基线类型

| 基线类 | 构造参数与作用 |
| --- | --- |
| `FixedBaseline(start=None, end=None, clim_data=None, clim_time=None, clim_var=None)` | 经典 Hobday et al. (2016) 固定参考期气候态，`start`/`end` 省略时默认取全时段；传入 `clim_data`（可选 `clim_time`、`clim_var`）可用外部数据集计算气候态，适合跨情景检测（如 CMIP6 历史期基准用于 SSP 未来情景）。 |
| `DetrendedBaseline(method="linear", start=None, end=None, fit_period=None, deseasonalize=True)` | 在 `fit_period`（默认全时段，忽略 `NaN`）上逐像元拟合线性或二次 OLS 趋势。默认 `deseasonalize=True` 时与各 DOY 季节均值联合拟合，避免非整年时段和海冰掩膜引起斜率偏差；保留均值并减去趋势项后再按 `(start, end)` 求气候态与事件，回归系数保存在 `res.trend`。 |
| `MovingBaseline(window_years=31, center=True, boundary="clamp", clim_data=None, clim_time=None, clim_var=None)` | 多年滑动窗口气候态（如 11 年或 31 年）。在每个格点，起止年份相同的窗口共用一次计算结果。各窗口沿用固定基线算法，直接选取分位数对应的秩。当同时计算高低阈值且有效样本不超过 33 个时，只需一次小数组排序就能得到两个阈值。`center=True` 使用对称中心窗，`center=False` 使用向后滑动窗；`boundary="clamp"` 在序列首尾保持固定 `window_years` 年宽，`"shrink"` 会随可用年份收缩窗口；同样支持外接 `clim_data`、`clim_time`、`clim_var`。 |
| `FixedThreshold(threshold_high=None, threshold_low=None, climatology=0.0)` | 直接指定标量或空间网格阈值（`float`、`numpy.ndarray` 或 `xr.DataArray`）及基准 `climatology`，适合珊瑚白化温度、盐度、pH、`pCO2` 或低氧固定阈值检测。 |
| `ExternalClimatology(seas, thresh_high=None, thresh_low=None)` | 复用内存数组或 NetCDF/Zarr 文件中已算好的季节气候态 `seas` 与高低阈值（支持 `doy`、`(year, doy)` 或 `time` 维度布局）。每个检测方向都需要对应的阈值（双向检测的上下阈值可指向同一文件）。可直接用 `ExternalClimatology.from_dataset(clim_ds)` 从 `mx.compute_climatology(...)` 构造。带标签的时间轴须与完整输入或检测期的日期和顺序一致。`doy` 标签从 1 或 0 开始连续递增，年份标签必须是互不重复的整数。 |

## 跨工具兼容预设

`compat` 可传入下表中的预设名称，也可传入自定义 `mx.CompatProfile(quantile_method=..., strict_inequality=..., feb29_mode=..., smooth_nan_policy=..., var_ddof=...)`：

| 预设名 | 分位数算法 | 超阈值判据 | 闰日（2 月 29 日）处理 | 方差 `ddof` | 对标参考工具 |
| --- | --- | --- | --- | --- | --- |
| `"standard"`（默认） | Type-7 | `>` / `<` | `interp_59_61` | `1` | Hobday (2016/2018) + 样本标准差 |
| `"m_mhw"` | Type-5 (Hazen) | `>=` / `<=` | `interp_59_61` | `1` | MATLAB `m_mhw1.0`（`detect.m` / `detectc.m`） |
| `"m_mhw_python"` | Type-7 | `>=` / `<=` | `interp_59_61` | `1` | `m_mhw` Python 移植口径 |
| `"oliver"` | Type-7 | `>` / `<` | `interp_59_61` | `0` | `ecjoliver/marineHeatWaves.py` |
| `"heatwaveR"` | Type-7 | `>` / `<` | `heatwaver_series` | `1` | R `heatwaveR` / C++ `heatwave3` |

> **说明（`min_valid_count` / `min_valid_fraction` 与循环平滑顺序）**：`marine-extremes` 采用“先掩膜低有效样本 DOY，再做 31 天循环平滑（且平滑后保持低样本 DOY 为 `NaN`，不让邻日跨缺测渗入）”；若自定义 MATLAB `m_mhw` 脚本采用“先平滑再掩膜”，在季节性海冰边缘紧邻 DOY 上会出现微小差异，跨工具复核时需注意此口径。

## 输出格式

同一目录正在批量发布文件时，写入其他目标的任务会等待并重试，最长 30 秒。确认目标同名冲突后立即报错。

默认 `output_layout: single`。如需分文件，在配置生成器中选择输出文件组织方式，或在 YAML、`mx.detect()`、`mx.plan()` 中设置 `output_layout`。仅支持 NetCDF，不能与 `shard` 同用。以 `out: events.nc` 为例，预检会列出文件数量和首尾文件名，已有同名分文件时停止。

| 取值 | 文件名示例 | 划分规则 |
| --- | --- | --- |
| `input` | `events_input_001.nc` | 按输入文件的时间先后编号，仅导出与检测期重叠的部分 |
| `yearly` | `events_2000.nc` | 每个自然年一份 |
| `monthly` | `events_2000_02.nc` | 每个自然月一份 |
| `latitude` | `events_lat_001.nc` | 按原纬度轴顺序，每份 `lat_chunk_size` 行，默认 20 行，最后一份可少于此数 |

程序在完整检测期内识别事件。按时间切分时，逐日或逐月网格随时间切分，跨期事件仅在开始日期所在文件中完整记录。`index_start`、`index_peak`、`index_end` 沿用完整检测期的索引。每份保留所选气候态，单独指定的 `clim_out` 仍为一个文件。按纬度切分时，空间索引从每份文件的零点起算。

输出目录需要同时容纳完整临时结果和分文件。Python 中用 `with mx.detect(...) as result:` 访问完整结果，关闭后释放临时文件。分文件路径在 `result.metadata["output_paths"]` 中，`result.out_path` 为 `None`。可用 `mx.open(path)` 单独读取。

默认情况下，传入 `out="path"`（或调用 `res.save("path")`、`res.to_mat("path")`、`res.events.save("path")`）会按后缀名（或 `out_format=...`）生成单个完整结果，不产生额外伴随文件：

| 扩展名 / `out_format` | 存储内容与适用场景 | 写入与查询方式 | 外部读取工具 |
| --- | --- | --- | --- |
| `out=None`（内存返回） | 返回的 `DetectResult` 包含格点数据（`xr.DataArray`）和内存中的事件表（`EventCatalog`），适合单点时间序列或小网格。 | 纯内存 | Python（`res.events.to_pandas()`、`res.to_dataset()`） |
| `.nc` / `.nc4` / `.cdf`（`"netcdf"`） | 格点数据推荐默认格式：根组存格点场、坐标与全局属性，`/events` 子组存事件表与 CSR `grid_offsets`。 | 流式写入 + O(1) 懒切片 | `xarray.open_dataset`、MATLAB `ncread`、CDO、Panoply |
| `.mat`（`"mat"`，`mat_layout="v73"`） | HDF5 格式 MATLAB v7.3 文件，含格点场、`events` 列向量结构体、`grid_offsets` 与坐标，无 2 GB 上限。 | 流式写入 + O(1) 懒切片 | MATLAB `load()` / `matfile()`、`h5py` |
| `.mat`（`"mat_detectc"`，`mat_layout="detectc"`） | MATLAB v7.3 HDF5 文件，采用 `m_mhw1.0` 布局：`MHW{i,j}` 元胞数组及 `mclim`、`m90`、`m10`、`mhw_ts`、`category_ts`，无 2 GB 上限。 | 缓冲写入（受 `memory_limit` 校验） | MATLAB `load()` 配合 `m_mhw1.0` 脚本、`h5py` |
| `.zarr`（`"zarr"`） | 单个 Zarr v3 存储目录：根组为 zstd 压缩分块格点场，`/events` 子组存事件表与 `grid_offsets`。 | 流式写入 + O(1) 懒切片 | `xarray.open_zarr(..., consolidated=False)`、`zarr` |
| `.npz`（`"npz"`） | 压缩 NumPy 归档文件，包含格点数组、事件列、CSR `grid_offsets` 与 JSON 元数据。 | 缓冲写入（受 `memory_limit` 校验） | `numpy.load()` |
| `.parquet` / `.pq`（`"parquet"`） | 仅存事件表（不保存格点场）；在 Parquet schema 元数据中嵌入 `grid_offsets` 与空间坐标。 | 流式写入 + O(1) 懒切片 | Pandas、Polars、DuckDB、PyArrow、R Arrow |
| `.feather` / `.ipc`（`"feather"`） | 仅存事件表，使用 Apache Arrow IPC 列式格式并内嵌空间元数据，适合高速零拷贝分析。 | 流式写入 | PyArrow、Polars、R Arrow |
| `.csv`（`"csv"`） | 标准 RFC-4180 纯文本事件表，不含格点场与 `grid_offsets`，适合电子表格或轻量交换。 | 流式写入 | Excel、R、Pandas、Polars |
| `.csv`（`"csv_entries"` / `"entries"`） | 按起止时间排序的事件条目表，带 `period`（`YYYYMMDD-YYYYMMDD`）和 `location`（`5°N, 170°W`）列；Python 中也可调用 `res.events.to_entries()`。 | 缓冲写入（受 `memory_limit` 校验） | Excel、R、Pandas、Polars |

在 `detect_period` 中用带符号的 ISO 日期字符串指定负年份，例如 `"-0050-01-02"`。事件涉及负年份时，`to_entries()` 和 `csv_entries` 用 `/` 分隔起止日期，例如 `-00500101/-00500114`。整数存储规则见[日期编码](data-types.zh-CN.md#4-事件表跨格式编码对照表)。

### 格点变量与 `DetectResult` 字段

关于完整精度链路、`NaN` / `-128` / `0` 缺测语义、未完成分片 Zarr 注意事项、事件表跨格式编码及 Python / MATLAB 读取示例，见 [数据类型、缺测编码与跨格式存储规范](data-types.zh-CN.md)。

保存为 `.nc`、`.mat`、`.zarr` 或 `.npz` 时，程序将下表中已启用的变量写入根组，并附上 CF `long_name`、`units` 与 `description` 属性，和内存对象 `res = mx.detect(...)`、`mx.open(...)` 以及 `res.summary()` / `res.events.summary()` 一致。以 3D 海表数据 `(time, lat, lon)` 为例：`FixedBaseline` 和 `DetrendedBaseline` 下的 `clim`、`thresh_high`、`thresh_low` 都是 3D `(lat, lon, doy)`，`MovingBaseline` 为每年单独计算滑动窗口，因此多了 `year` 这一维，数组形状为 `(lat, lon, year, doy)`；逐时间步的结果仍为三维数组 `(lat, lon, time)`。单点时间序列的结果是一维数组，包含深度维度的网格数据则返回四维数组。

| 变量 / 字段 | 维度形状 | 数据类型 | 含义 |
| --- | --- | --- | --- |
| `clim` | `(*spatial, doy)` 或 `(*spatial, year, doy)` | `float64` 或 `float32` | 按年积日（`1..366`/`365`/`360` 或 `1..12`）排列的季节气候态；使用 `MovingBaseline` 时多一维 `year`（精度由 `clim_dtype` 控制）。 |
| `thresh_high` | 与 `clim` 相同 | `float64` 或 `float32` | 上阈值曲线（分位数、标准差或固定绝对阈值，`event` 为 `"high"` 或 `"both"` 时生成）。 |
| `thresh_low` | 与 `clim` 相同 | `float64` 或 `float32` | 下阈值曲线（分位数、标准差或固定绝对阈值，`event` 为 `"low"` 或 `"both"` 时生成）。 |
| `n_valid` | 与 `clim` 相同 | `int32` | 每个 DOY 取样窗内参与计算的有效观测样本数（陆地/无效像元为 `0`；由 `return_valid_count=True` 开启，写入格点输出与 `clim_out`）。 |
| `intensity_ts` | `(*spatial, time)` | `float64` 或 `float32` | 合并 Hobday 强度（事件内 `value - clim`，非事件有效步 `0.0`，陆地/缺失 `NaN`；有效超阈值步覆盖对向事件间隙，纯间隙重叠时高事件优先；相对阈值超额在事件表 `int_*_rel_thresh` 列）。 |
| `intensity_high_ts` | `(*spatial, time)` | `float64` 或 `float32` | 高值事件内的距平（`value - clim`），包括合并间隔。事件外为 `0.0`，陆地或缺测为 `NaN`。`event` 为 `"high"` 或 `"both"` 时输出。 |
| `intensity_low_ts` | `(*spatial, time)` | `float64` 或 `float32` | 低值事件内的距平（`value - clim`），包括合并间隔。事件外为 `0.0`，陆地、缺测或被掩膜的时步为 `NaN`。`event` 为 `"low"` 或 `"both"` 时输出。 |
| `daily_category_ts` | `(*spatial, time)` | `int8` | 逐时步 Hobday (2018) 等级：高值 `+1..+4`，低值 `-1..-4`，事件外或合并间隔内未达到 1 级的有效时步为 `0`，陆地或缺测为 `-128`（`mx.CATEGORY_MISSING`，用 `missing_value_code` 属性声明；省略 NetCDF `_FillValue`，避免 `xarray` 打开时将 `int8` 升格为浮点）。 |
| `event_category_ts` | `(*spatial, time)` | `int8` | 与 `daily_category_ts` 编码一致，但将每次事件的峰值等级填满该事件持续期间的所有时间步（由 `return_event_category_ts=True` 开启）。 |
| `trend_intercept`、`trend_slope_per_step`、`trend_quadratic_per_step2` | `(*spatial)` | `float64` | `DetrendedBaseline` 输出的逐像元 OLS 趋势系数（内存中汇集在 `res.trend` 的 `intercept`、`slope_per_step`、`quadratic_per_step2`）。 |
| `grid_offsets` | `(n_pixels + 1,)` | `int64` | `.nc`、`.mat` v7.3、`.zarr`、`.npz` 与 `.parquet` 内置的 CSR 行偏移数组，用于 O(1) `res.events.isel(...)` 切片及免扫表 `count_map()`。 |

### 逐时步诊断和复合事件

开启 `return_diagnostics=True` 后，以下变量均按 `(*spatial, time)` 排列。大网格建议直接写入 NetCDF 或 Zarr。

- `anomaly_ts` 为检测输入减季节气候态，去趋势基线使用去趋势后的输入。`standardized_anomaly_ts` 对每个格点在检测期内的有限距平减均值、除以总体标准差。标准差为零时返回 NaN。两者均在补值和物理下界处理之前计算。
- `valid_ts` 标记有有效距平的观测。`exceedance_high_ts` 和 `exceedance_low_ts` 标记补值和下界处理后的越阈步。`event_high_ts` 和 `event_low_ts` 标记满足持续时间要求并合并间隔后的事件。五种标记均为 0 或 1。缺测日可能在补值后越阈，或处于合并间隔内，此时 `valid_ts` 仍为 0。
- 合并间隔内，若当天观测有效且未达到 1 级，`daily_category_ts` 为 `0`，对应的 `event_high_ts` 或 `event_low_ts` 仍为 `1`。
- `mx.fit_seasonal(data, period=..., harmonics=2, pool_radius=0)` 逐格点拟合截距与年、半年周期，默认将全年残差的 10% 和 90% 线性插值分位数加回季节曲线。半径大于零时，按二维格点索引汇集方形邻域内的残差，边界截断，不跨边环绕。`n_samples` 记录参与分位数计算的样本数。局地拟合秩不足或未达到 `min_valid_count` 时，该格点曲线为 NaN。Dask 输入请按空间分块，时间轴保留单块。将返回值传给 `mx.ExternalClimatology.from_dataset(fit)` 即可复用。两侧共有的空间坐标和成对辅助经纬度必须数值、顺序一致。无标签的轴按位置读取。
- `mx.compound_events(left, right, lag=2)` 要求两个结果均开启诊断，网格、时间和日历完全一致。默认将左侧高值事件的第 t 步与右侧低值事件的第 t+2 步配对。可用 `left_event` 和 `right_event` 改方向，或设 `basis="exceedance"` 改用越阈步。只统计两侧有效的配对。每个格点的 `n_overlap` 和 `n_joint_valid` 分别为重叠步数和共同有效步数。`left_id`、`right_id` 和 `compound_id` 分别标识两侧的连续区间和连续重叠区间，从 1 开始，非重叠步为 0。NetCDF 和 Zarr 诊断量按块延迟计算。大网格只需统计时，在关闭输入文件前执行 `joint[["n_overlap", "n_joint_valid"]].compute()`，可省去逐时步序列和编号的完整计算。
- `events.sel(lat=..., lon=...)` 在一维非结构网格或二维曲线网格的成对辅助经纬度上按球面距离选最近点，跳过无效坐标。多层数据还须指定其余维度，例如 `events.sel(lat=35, lon=145, depth=10)`。区域筛选会对每个选中深度应用相同的水平边界。查询扫描一次格点坐标，再用 CSR 取事件行。用 `mx.open()` 恢复辅助坐标。CSV 不保存完整网格。
- 安装 `pip install 'marine-extremes[plot]'` 后，`mx.plot_diagnostics(result, y=1, x=2)` 使用维度名和整数下标，返回 Matplotlib Axes。MCP 的 `detect_extremes` 支持 `return_diagnostics`，`query_events` 支持经纬度查询。拟合、配对和绘图见 [Python 示例](../examples/analysis_workflow.py)。

### 事件表字段说明

下表列出 `res.events` 的逻辑结构与默认数据类型。一维时间序列不含空间索引与坐标列。各格式的实际存储方式见[事件表跨格式编码对照表](data-types.zh-CN.md#4-事件表跨格式编码对照表)。

| 列名 | 数据类型 | 含义 |
| --- | --- | --- |
| `pixel_idx` | `int64` | 按行优先展平后的 0 起始空间像元索引。 |
| `event_type` | `dictionary<high, low>` | 事件方向。`"high"` 表示高值，`"low"` 表示低值。例如，海温对应海洋热浪和海洋冷事件，盐度对应高盐和低盐事件。 |
| `<dim>_idx`、`<dim>` | `int32`、坐标类型 | 每个空间/深度维度 `dim` 的整型下标与对应物理坐标值。 |
| `date_start`、`date_peak`、`date_end` | 日期 / 字符串 | 统一对齐到当日零点（`YYYY-MM-DD 00:00:00`），直接返回与 `mx.open()` 读回的格式一致：1678 至 2261 年公历为 `datetime64[ns]`（用 `.dt.year` 提取年份，勿用 `.str[:4]`），超出该区间的公历为 `datetime64[s]`，非公历 `cftime` 为 `"YYYY-MM-DD"` 字符串。 |
| `index_start`、`index_peak`、`index_end` | `int32` | 对应 `detect_period` 内的 0 起始时间步下标。 |
| `duration` | `int32` | 事件持续步数（`index_end - index_start + 1`）。 |
| `int_max`、`int_mean`、`int_cum` | `float64` | 事件期间距平（`value - clim`）的峰值、均值与累积值，包括合并间隔内的有效观测。峰值对高值事件取最大值，对低值事件取最小值。 |
| `int_std`、`int_var` | `float64` | 事件有效步 `value - clim` 的非负标准差与方差（自由度 `ddof` 随 `compat` 设定）。 |
| `int_max_rel_thresh`、`int_mean_rel_thresh`、`int_cum_rel_thresh` | `float64` | 观测值与阈值之差（`value - thresh`）的峰值、均值与累积值，同样计入合并间隔内的有效观测。 |
| `rate_onset`、`rate_decline` | `float64` | `"high"` 与 `"low"` 事件均取非负幅值（单位/步），分别表示起始到峰值、峰值到结束的强度变化速率（有相邻有效步时按 Hobday 半步外插边界计算）。 |
| `category_max` | `int8` | 事件最高 Hobday (2018) 严重程度等级（无符号 `1` 中度、`2` 强、`3` 严重、`4` 极端；格点 `daily_category_ts` 与 `event_category_ts` 对 `"high"` 记 `+1` 至 `+4`、对 `"low"` 记 `-1` 至 `-4`）。 |
| `p_moderate`、`p_strong`、`p_severe`、`p_extreme` | `float64` | 1 至 4 级强度各自占该事件总步数的比例（`0.0` 到 `1.0`）。 |
| `truncated_start`、`truncated_end` | `bool` | 事件是否触及 `detect_period` 的首步或末步。 |
| `near_lower_bound` | `bool` | 只对设置了 `lower_bound` 的低值事件标记。若任一时步的观测值或阈值不高于 `lower_bound + 0.05`，或 `abs(thresh - clim) <= 1e-6`，则为 `True`。 |

## 单机与 HPC 集群分片

每个 `marine-extremes` 进程在单节点内以 Rayon 共享内存多线程并行计算；跨节点扩展采用原生**零通信空间分片**（不涉及 MPI 集合通信）。

### 跨任务复用缓存与直接查询分片

默认临时条带会在关闭时删除。指定 `cache_dir` 后，每次打开会校验来源文件的路径、大小和时间等信息，以及变量、坐标、区域、掩膜、辅助输入、分片、工作精度和条带大小。更换基线或阈值可以复用同一份输入。文件校验不逐字节扫描内容。对本地文件系统上的 Zarr 输入，缓存校验和完整溯源会读取每个数据块的文件元数据，在共享存储上可能增加启动耗时。分片使用 `provenance="minimal"` 时，来源指纹只检查 Zarr 元数据和数组目录，无法发现原地改写的数据块。请在初始化和各分片使用相同设置。请使用可信的独立目录，等所有任务结束后再手动清理。来源无法可靠识别时请传原始文件路径。条带缺失或被截断时会报错，移走损坏目录后可重建。缓存身份规则已更新，旧版本生成的条带不会复用。

```python
import marine_extremes as mx

with mx.open_spool("sst.nc", var="sst", cache_dir="cache") as sp:
    print(sp.cache_hit, sp.cache_path)
    for i in range(2):
        with mx.detect(sp, event="both", shard=(i, 2), out="events.parquet") as result:
            print(result.metadata["io_reason"])

events = mx.open_shards("events.shard_*_of_0002.parquet")
print(events.summary())
print(events.isel(lat=0, lon=0))
```

多节点运行时先建好全幅缓存，再让每个进程重开同一个目录并处理一个分片。直接调用 `detect(path, cache_dir=..., shard=...)` 会分别缓存各片。共享盘的读取速度取决于带宽和负载。

`open_shards` 接受一个目录、通配符或无序路径列表。分片必须齐全，且配置一致。查询单点时只读取相关行组。旧文件如果缺少索引或摘要，程序会分批重建。查询期间请勿修改或删除原文件。如需合并成一个文件，请使用 `merge_shards`。

`mx.open_shards()` 返回 `EventCatalog`，直接调用 `.summary()`、`.sel()`、`.isel()` 或 `.count_map()`。它只提供事件表。普通单文件用 `mx.open()` 返回 `DetectResult`。Zarr 区域写出的事件在同名的配套 Parquet 分片里。

`EventCatalog.iter_filtered(min_duration=..., chunk_rows=...)` 按源顺序逐块返回匹配的 pandas DataFrame；`filter(...)` 只收集匹配行并返回一个 DataFrame，不必先用 `to_pandas()` 加载整个目录。

```python
events = mx.open_shards("events.shard_*_of_0002.parquet")
print(events.aggregate("year", min_duration=7))
print(events.aggregate("season", region={"lon": [170, -170]}))
counts = events.count_map(event_type="low", min_category=2)
slope = events.annual_count_trend(range(1991, 2021), event_type="high")
```

按事件开始时间分组。跨年的事件只在开始年计一次，全部持续时间归入该年。季节按 DJF、MAM、JJA、SON 分组。高值和低值事件分别统计，每个格点事件权重相同。持续时间单位为输入时间步。`by="all"` 合并所有时段。只列出有事件的组。区域范围沿用 `detect` 的经纬度规则。筛选后的计数图保留原网格，范围外计数为零。

`annual_count_trend` 对指定年份的事件数做最小二乘拟合，返回每年变化的事件数。请仅传入至少两个观测完整的年份。传入的年份没有匹配事件时按零计，缺测年应从列表移除。MCP 的 `summarize_result` 可选 `by` 和 `region`，返回相同的分组统计。

有元数据的检测文件记录实际百分位或标准差倍数、检测时间段、软件版本，以及 `input_hash`、`baseline_hash` 和 `experiment_hash`。文件来源由路径和文件状态识别，内存数组按内容计算。换挂载路径或改写文件后应重建整组分片。

`cache_dir` 会让 `auto` 选择条带缓存。它可传给 `detect()` 或 `open_spool()`。计算气候态时先打开缓存，再调用 `mx.compute_climatology(sp)`。运行时看 `result.metadata["io_reason"]` 和 `result.metadata.get("cache_hit")`。后者缺失表示未使用持久缓存。临时盘不足时自动策略会告警并回退，显式指定的缓存目录需要足够的可用空间。

### MCP 数据检查与运行

使用 [marine-extremes](https://github.com/Radianjayjay/marine-extremes) Python 包。用 `import marine_extremes as mx` 导入，或通过 `marine-extremes-run` 运行配置。如需 MCP 服务，请安装 `marine-extremes[io,mcp]`，并将 `marine-extremes-mcp` 注册为 stdio 命令。

可重复传入 `--allow-root /data`，或用环境变量 `MX_MCP_ALLOWED_ROOTS` 指定允许访问的目录（按系统路径分隔符分隔）。两者合并生效，检查配置文件内的路径和通配符匹配项。未设置时沿用当前账户的访问权限。

MCP 服务繁忙时会按需启动并复用一个进程，串行处理只读请求。请只查询已完成的输出，并为该进程预留内存。

`inspect_dataset` 只读取指定输入的元数据和坐标。通配符可能打开多个文件。查看 `data_vars` 中的单位和维度，并结合 `recommended_var`、`time_range` 和 `notes` 判断是否需要补充信息。至少有 3 个时间点且通过相应日历连续性检查时，`recommended_freq` 返回 `daily` 或 `monthly`，否则为 `null`。这个判断只依据时间坐标，无法判断变量是否为日均值或月均值，也无法排除变量内部缺测。

先用 `marine-extremes-run config.yaml --dry-run` 检查配置并估算内存。`run_config` 会按 YAML 或 JSON 配置实际运行检测，并写入指定的输出文件。相对路径以 MCP 服务的工作目录为准。`detect_extremes` 用于直接传参，默认 `event="both"`。两者的 `sample_limit` 只控制返回的示例行数（最多 50 行）。试算小区域请用 `region` 限定空间范围。

### MCP 分片查询

`query_events` 与 `summarize_result` 共用 `result_path`。传入单文件、Zarr 存储、一组 Parquet 分片的目录、通配符或路径列表。分片汇总的 `metadata.source` 为 `parquet_shards`。只统计总数时可给 `query_events` 传 `limit=0`。无筛选和排序时使用索引，只返回请求范围内的记录；匹配总数也由索引取得。以下示例按格点查询。

```json
{"result_path": "events.shard_*_of_0002.parquet", "indices": {"lat": 0, "lon": 0}, "limit": 10}
```

### 自动宿主与调度器资源感知

保持默认配置（`memory_limit="auto"`、`spool_dir=None`）即可同时适配单机工作站、容器和 HPC 计算节点：

- **内存预算（`memory_limit="auto"`）：** 取可用内存的 80%（保底 512 MiB），自动在 Linux `MemAvailable`、cgroup 限额、Slurm（`$SLURM_MEM_PER_NODE`、`$SLURM_MEM_PER_CPU * cpus`）和 PBS（`$PBS_RESC_MEM`）之间取最小值。
- **逐日 `heatwaveR` 滑动基线：** 使用闰日对齐日历时，`plan()` 将共享日历和各年窗索引一次性计入 `baseline_and_mask_bytes`，再按剩余预算划分空间块。若仅窗口计划就耗尽 `memory_limit`，预估和执行都会抛出 `MemoryError`。
- **节点本地高速暂存（`spool_dir=None`）：** 优先使用本地节点暂存盘（`$SLURM_TMPDIR`、`$PBS_JOBFS`、`$JOBFS`、`$LOCAL_SCRATCH`、`$LSCRATCH`，需本地文件系统且剩余空间 `>= 1.15x`），其次本地 `$TMPDIR`/`/tmp`，最后回退到 `out` 所在目录（若位于 NFS/Lustre/GPFS 会发出告警）。
- **Rayon CPU 配额自动封顶：** 未显式设置 `RAYON_NUM_THREADS` 时，自动按 `$SLURM_CPUS_PER_TASK`、`$PBS_NP`、`$NCPUS` 或 Linux CPU 亲和度（`sched_getaffinity`）限制全局线程池大小，避免共享节点超配；如需手动覆盖，设置 `RAYON_NUM_THREADS=<N>` 即可。

### 工作流 A：分片写出 + 无损合片（`marine-extremes-merge`）

用同一份 `config.yaml` 搭配 `--shard auto`（或显式 0 起始 `--shard 0/16`）提交作业数组：

```bash
# 运行单个分片（自动识别 Slurm 作业数组、PBS 作业数组或 MPI rank/size）
marine-extremes-run config.yaml --shard auto

# 所有分片完成后无损合并为单个文件（支持 Parquet、NetCDF、Zarr、Feather、CSV）
marine-extremes-merge "outputs/events.shard_*_of_0016.parquet" \
  -o outputs/events.parquet \
  --clim-out outputs/clim.nc
```

对应的 Python API：

```python
import marine_extremes as mx

# 在各任务进程内运行（mx.compute_climatology、mx.open_spool、mx.run_from_config 同样支持 shard）
mx.detect("data/oisst.nc", var="sst", event="both", shard="auto", out="outputs/events.parquet", clim_out="outputs/clim.nc")

# 全部分片结束后无损合片
mx.merge_shards(
    "outputs/events.shard_*_of_0016.parquet",
    "outputs/events.parquet",
    clim_out="outputs/clim.nc",
)
```

`merge_shards` / `marine-extremes-merge` 会校验分片完整性（无缺片、无重复）、`shard_config_hash` 一致性、空间坐标与连续覆盖范围，并采用原子落盘（只有在合并文件成功替换后，才按 `--delete-shards` 清理分片）。带元数据的分片科学哈希包含来源和掩膜身份。文件身份依据路径及文件统计信息，不会校验文件内容；未经验证的 CSV 或旧版分片无法保证来源可追溯。Parquet 按批次读写事件行，CSR 索引的内存用量随格点数增长，页脚汇总按片归并。

打开独立 Zarr 结果时，若存在分块清单，`mx.open()` 会检查已记录块的路径和大小。没有清单的旧版结果仍可读取，但不能通过合并或续跑校验。合并前会核对各输入清单，合并结果会生成新清单。文件大小校验无法识别等长的内容改动。

### 工作流 B：Zarr 零合并并发区域写入

当输出目标 `out` 为 `.zarr` 时，可先初始化一次全网格容器，将外层空间轴的块边界严格对齐到各分片宽度的最大公约数（确保不同分片绝不共享同一个分块文件，无锁竞争）。请使用全新的输出路径前缀，不能已有 Zarr 存储或配套 Parquet 文件。初始化和所有 worker 必须使用相同的输入、检测设置、区域、掩膜和基线；使用同一 YAML 文件分别运行 `--init-zarr` 和 `--zarr-region`：

```bash
# 1. 提交前在登录节点初始化一次（或调用 mx.init_zarr_output(..., shard_count=16)）
marine-extremes-run config.yaml --init-zarr --shards 16

# 2. 并发运行作业数组，各分片直接写入专属 Zarr 空间区域，无需合并格点场
marine-extremes-run config.yaml --shard auto --zarr-region

# 3. 可选：将各分片生成的配套事件 Parquet（stem.shard_0000_of_0016.parquet）合并为单文件
marine-extremes-merge "outputs/oisst.shard_*_of_0016.parquet" -o outputs/oisst_events.parquet
```

### 可直接复制使用的 Slurm / PBS 作业脚本

**Slurm（`sbatch --array=0-15`）**

```bash
#!/bin/bash
#SBATCH --job-name=mx-detect
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/mx_%A_%a.log

set -euo pipefail
# Rayon 线程数、memory_limit="auto" 与 $SLURM_TMPDIR 节点高速暂存盘均自动生效。
marine-extremes-run config.yaml --shard auto
# 若使用 Zarr 零合并并发写（提前跑过一次 --init-zarr --shards 16）：
# marine-extremes-run config.yaml --shard auto --zarr-region
```

提交数组作业（`JOBID=$(sbatch --parsable run_slurm.sh)`）后，追加依赖合片作业：

```bash
sbatch --dependency=afterok:${JOBID} --cpus-per-task=4 --mem=8G --time=00:30:00 \
  --wrap='marine-extremes-merge "outputs/events.shard_*_of_0016.parquet" -o outputs/events.parquet --clim-out outputs/clim.nc'
```

**PBS（`qsub -J 1-16`）**

```bash
#!/bin/bash
#PBS -N mx-detect
#PBS -J 1-16
#PBS -l select=1:ncpus=16:mem=32gb:jobfs=40gb
#PBS -l walltime=02:00:00
#PBS -j oe

set -euo pipefail
cd "$PBS_O_WORKDIR"
# PBS 作业数组默认从 1 起始，--shard auto 会自动换算为 0 起始。
# 显式导出 MX_SHARD_COUNT，兼容不导出 PBS_ARRAY_RANGE 的 PBS/Torque 版本。
export MX_SHARD_COUNT=16
marine-extremes-run config.yaml --shard auto
```

*（在 `mpirun` / `srun` 环境下存在 `OMPI_COMM_WORLD_RANK`/`SIZE` 或 `PMI_RANK`/`SIZE` 时，`--shard auto` 同样会自动按 rank/size 分配互不通信的独立空间分片。）*

## v1.0 API 新增

### 执行计划：`mx.plan()` / `ExecutionPlan`

`mx.plan(...)` 接受与 `mx.detect(...)` 相同的输入与检测参数，返回 `ExecutionPlan` 预览：解析后的输入策略、分块数与内存估算、生效的 R01 内存/线程配额、缓存复用决定、并行读取策略以及告警（例如常驻内存网格、网络暂存或配额冲突）。规划只读取元数据，不分配分块、不创建输出。

```python
plan = mx.plan("data/sst.nc", var="sst", event="both", memory_limit="auto")
print(plan)
print(plan.summary())
```

命令行同样支持预览：

```bash
marine-extremes-run config.yaml --dry-run
marine-extremes-run config.yaml --dry-run --json
```

### 续跑、provenance 与 Zarr 完成标记

- **分片续跑**：`marine-extremes-run config.yaml --shard auto --resume` 或 Python `resume=True` 会逐一核对独立 Parquet、NetCDF 或 Zarr 分片的运行标识与内容。只有向共享 Zarr 存储分区写入时，才核对 `.mx_shards/` 完成标记和配套的事件文件。缺失或未通过验证的分片会重算。
- **Provenance 级别**：`provenance="full"`（默认为完整元数据）、`"minimal"`（精简身份字段）或 `"off"`（省略可选溯源信息）。检测时的元数据在直接、分片与重开路径上保持一致（`I04`）。
- **Zarr `.mx_shards/` 标记**：Zarr 区域写入会在存储内 `.mx_shards/` 维护完成标记。打开时还会核对共享坐标块清单。若旧候选版生成的存储已有标记但没有坐标清单，请保留原存储，在新路径初始化输出。`allow_incomplete=True` 无法恢复缺失的坐标。`mx.open(...)` 默认拒绝不完整的分片 Zarr 存储；仅在确需检查部分存储时传 `allow_incomplete=True`。没有标记的旧版分片 Zarr 以只读方式打开并给出告警，绝不会被自动修改或删除。

### `EventCatalog` 查询下推与 `query_stats`

`mx.open_shards()` / `mx.open()` 事件目录现使用 CSR 偏移、列裁剪和单行组读取执行窄查询与聚合。可通过 `query_stats` 查看执行计数：

```python
events = mx.open_shards("events.shard_*_of_0002.parquet")
_ = events.sel(lat=0, lon=0)
print(events.query_stats)
```

### 保留事件列与坐标消歧

当空间维或辅助坐标与事件表保留列（如 `pixel_idx`、`event_type`、`duration`）重名时，事件表保留规范事件列，并将冲突的空间坐标/索引列以 `coord_<dim>` / `coord_<dim>_idx`（如 `coord_event_type`、`coord_duration`、`coord_pixel_idx`）可逆消歧（`G02`）。常规空间坐标（如 `lat`、`lon`、`depth`）列名保持不变。

### CSV 字符串坐标与无损重开

CSV 输出在直接读取与重新打开时保留站点坐标字符串（`G04`）；可选的 dtype 与 `keep_default_na` 处理避免站点 ID 或坐标被误转。CSV 适合人工阅读的事件条目；若需坐标、气候态与元数据的无损往返，请优先使用 Parquet/Zarr/NetCDF（或配套文件）。

### 可复现构建（`Cargo.lock`、`--locked`）

`Cargo.lock` 已纳入版本控制，CI 使用 `--locked` 构建/测试。源码构建应运行 `cargo test --locked` / `cargo build --locked`（或在 maturin 支持时传入 `--locked`）。发布流程强制校验锁文件并构建 `manylinux2014`（`GLIBC_2.17`）wheel。

## v0.2.x → v1.0.0 迁移与兼容指南

### 哪些用户需要重跑？

如有以下情况，请将检测/计算重跑到新的输出路径：

- 复用 v0.2.x 的 `cache_dir`：spool 缓存身份升级为 `format > 3` 与 `decode_policy="cf-packed-float64-v2"`；旧条带不会复用，新运行会重建缓存。
- 使用旧版去趋势气候态：将旧版/不完整去趋势气候态用于原始数据（或无效的 `trend_time_origin`/`trend_scale`）现在会报错；请用 `1.0.0` 重算（`S09` 回放元数据带版本）。
- 输入命中下列任一修复项（循环经度/跨日界线、曲线网格掩膜、单层深度、2 月 29 日、混合 dtype、温度单位、`valid_range`、收缩窗口、参数校验、保留列、CSV 字符串坐标、Zarr 标记、成对输出、内存上限）。
- 用 v0.2.x 向共享 Zarr 存储分区写入过数据：旧存储无法验证，打开时会提示警告并设为只读。请用 `--init-zarr` 初始化新的输出路径并重新运行各分片，以获得 `.mx_shards/` 完成标记与续跑支持。

请先只读检查旧文件。旧版成对 NetCDF/Zarr 输出与旧版 Zarr 分片存储绝不会被自动删除或修改：使用 `xr.open_dataset(...)` / `xr.open_zarr(..., consolidated=False)` 检查，保留原件，并将新结果写入新的输出路径。`mx.open()` 默认拒绝不完整的分片 Zarr 存储；`allow_incomplete=True` 是显式的只读应急选项。

### 对比旧版与新版结果

使用流式一致性验证器在不整体载入内存的情况下并排对比事件输出：

```bash
python benchmarks/verify_parity.py old/events.parquet new/events.parquet --level count
python benchmarks/verify_parity.py old/events.parquet new/events.parquet --level spot --json
python benchmarks/verify_parity.py old/events.parquet new/events.parquet --level event
python benchmarks/verify_parity.py old/events.parquet new/events.parquet --level grid --atol 1e-9 --rtol 1e-9
```

证据级别：`count`（行/计数总量）、`spot`（按 `--seed`、`--max-spots` 的确定性抽样行）、`event`（按事件键匹配）、`grid`（在容差内比较完整网格/逐日序列）。详见 `benchmarks/README.md`。

### 修复项迁移对照表

| 编号 | v0.2.x 触发症状 | 1.0.0 行为变化 | 建议检查 / 操作 |
| --- | --- | --- | --- |
| `S01` | `MovingBaseline(..., boundary="shrink", clim_data=...)` 在检测年份超出外部参考期时漏掉有效参考年份。 | 收缩窗口使用饱和 `i64` 精确取 `R ∩ [y - floor((w-1)/2), y + floor(w/2)]`。 | 重跑检测年份超出外部参考期的 `MovingBaseline(..., boundary="shrink")` 任务，并用 `verify_parity.py` 对比。 |
| `S02` | 打包 NetCDF/Zarr 有效值与 `valid_range` 不一致，或缓存顺序影响有效性。 | `valid_range` 掩膜与缓存顺序一致（`cf-packed-float64-v2`）。 | 清理旧 spool 缓存；核对打包输入的被掩膜计数/事件。 |
| `S03` | 曲线 `(y, x)` 网格配合 2D 掩膜时静默错掩或跳过校验。 | 曲线 2D 掩膜会校验形状与坐标。 | 重跑曲线网格掩膜任务；修复报告的掩膜维度/顺序错误。 |
| `S04` | 长度为 1 的深度维在 `squeeze_singleton=True` 时丢失或错序。 | 保留单层深度维及其坐标信息。 | 检查 `squeeze_singleton=True` 时输出维度名与坐标。 |
| `S05` | 跨日历参考（如 `all_leap` 与格里高利）在直接计算和预计算复用间 2 月 29 日不一致，或混用不兼容日历。 | `all_leap` → 格里高利保持 2 月 29 日一致；不兼容组合（如 `360_day` 与格里高利）提前拒绝。 | 重跑跨日历输入；核对闰日气候态/事件。 |
| `S06` | 混用 float32、float64 或整数类型时，数据被截断或程序报错。 | 不同源数据类型先提升为共同类型，工作缓冲区默认用 `float32`。即使解码后为 `float64`，`"auto"` 仍可能根据原始存储编码选用 `float32`。 | 需要保留双精度时设 `working_dtype="float64"`，并核对元数据。 |
| `S07` | 不支持的日历被静默转换或接受。 | 仅接受明确支持的日历，其他清晰报错。 | 将 `calendar=...` 设为受支持日历或规范输入日历。 |
| `S08` | 变量/辅助输入混用 `K`、`°C`、`°F` 而无提示。 | 温度单位冲突会明确报错。 | 统一输入/阈值/气候态单位；检查元数据单位。 |
| `S09` | 旧版去趋势气候态以不同中心化方式回放。 | 去趋势回放带版本；旧版/不完整模型被拒绝。 | 用 1.0.0 重算去趋势气候态；勿复用 v0.2.x 去趋势文件。 |
| `S10` | 整型参数或分位数接受布尔/浮点/非有限值。 | 严格预转换校验拒绝非法类型/范围/配对。 | 修正 YAML/Python 参数类型；使用真实布尔与合法分位数配对。 |
| `S11` | 常量窗口经 `sum / n` 计算可能产生舍入差异。 | 常量窗口现在直接返回样本原值（相对 v0.2.x 差异 ≤1 ULP），且 `sd = 0.0` 精确成立。 | 常量序列气候态最多可能出现 1 ULP 的变化。 |
| `G01` | 跨 180° 经度子集、循环端点、`method="nearest"` 或重过滤按线性经度处理。 | 循环经度使用循环距离/单调性与周期端点。 | 重跑跨日界线/全球循环选择；用 `grid` 一致性对比。 |
| `G02` | 与事件列同名的输入坐标/字段覆盖或丢失事件字段。 | 冲突的空间坐标重命名为 `coord_<dim>`，保留原有事件列。 | 发生冲突时把下游列引用改为 `coord_<dim>`。 |
| `G03` | 位于 Hive 风格目录（如 `model=.../event_type=...`）内的单个 Parquet 文件被误当分区表读取。 | 单文件读取绕过 Hive 目录名解析。 | 直接用 `mx.open()` 打开单文件；无需移动目录规避。 |
| `G04` | 写入或重新打开 CSV 时，字符串形式的站点坐标被转换为数值或 NaN。 | 直接读取或重新打开 CSV 时，站点坐标保留原始字符串。 | 重新生成站点数据的 CSV 文件。如需无损读写，请用 Parquet 或 Zarr。 |
| `I01` | `detect()` 失败会留下部分文件或触碰外来输出目录。 | 保护外来输出目录，失败写入安全回滚。 | 将失败任务重跑到全新/专用输出路径；查看回滚告警。 |
| `I02` | 写 `out` 或 `clim_out` 失败留下不匹配的成对文件。 | 成对 `out`/`clim_out` 发布原子化并支持回滚。 | 重跑成对输出；确认两者存在且元数据/实验哈希一致。 |
| `I03` | 写入进程崩溃后，共享 Zarr 存储看似完整。 | 分区写入时在 `.mx_shards/` 记录完成标记。打开不完整的存储须指定 `allow_incomplete=True`。 | 用 `--init-zarr` 初始化新存储，再用 `--zarr-region` 分区写入。`--resume` 会跳过已验证的分区。 |
| `I04` | 直接 `out=` 与内存 `detect()` + `.save()` 流程的 provenance 元数据不一致。 | 检测时统一写入 `input_hash`、`baseline_hash`、`experiment_hash` 与 `provenance_mode`（`"full"`/`"minimal"`/`"off"`）。 | 核对 `metadata["experiment_hash"]` 与 `metadata["provenance_mode"]`；按需显式指定记录级别。 |
| `I05` | YAML/JSON 重复键静默取后值。 | 重复键（含嵌套）被拒绝。 | 删除配置中的重复键；用 `marine-extremes-run --dry-run` 校验。 |
| `R01` | `memory_limit="auto"` 忽略或被 cgroup/PBS/Slurm 硬限额覆盖。 | 优先遵循硬内存上限，再应用 80% 可用内存比例与 512 MiB 下限。 | 在受限节点重跑；用 `mx.plan()` / `--dry-run --json` 确认计划配额。 |
