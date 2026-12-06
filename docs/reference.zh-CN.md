# marine-extremes 完整参考：输入、参数与输出格式

[English](reference.md) | **简体中文** | [返回 README](../README.zh-CN.md)

这里整理了 `mx.detect()`、`mx.compute_climatology()`、`mx.open_spool()`、`mx.build_mask()`、`mx.merge_shards()`、`mx.init_zarr_output()` 的全部输入写法、参数选项、基线类、`compat` 兼容预设和输出字段定义。不想手写代码或 YAML 的话，直接打开 [可视化配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html?ref=params)，就能边对照这份说明边点出 `config.yaml`；习惯改文本也可以直接编辑根目录自带双语注释的 [config.yaml](../config.yaml)。

- [支持的输入类型](#支持的输入类型)
- [检测参数说明](#检测参数说明)
- [基线类型](#基线类型)
- [跨工具兼容预设](#跨工具兼容预设)
- [输出格式](#输出格式)
- [单机与 HPC 集群分片](#单机与-hpc-集群分片)

## 支持的输入类型

`mx.detect(data, ...)` 与 `mx.compute_climatology(data, ...)` 支持下面七类输入，读入后会整理成“一个时间维 + 零或多个空间/深度维”的统一结构：

| 输入形式 | 示例 | 打开与解析方式 |
| --- | --- | --- |
| 单个 NetCDF 文件（`.nc`、`.nc4`、`.cdf`） | `"data/OISST_1982_2025.nc"` | 用 `xr.open_dataset` 懒加载，自动解析 CF 元数据、打包整型缩放和 `cftime` 日历，不会一次性把整张网格读进内存。 |
| 多文件通配符或路径列表 | `"data/sst.*.nc"` 或 `["2020.nc", "2021.nc"]` | 用 `xr.open_mfdataset(..., combine="by_coords")` 按坐标懒拼接读取。 |
| Zarr 存储目录（或 Zarr 列表/通配符） | `"data/oisst.zarr"` | 用 `xr.open_zarr(..., consolidated=False)` 懒加载（多个存储传 `engine="zarr"` 给 `open_mfdataset`）。 |
| `xarray.DataArray` | `ds["sst"]` | 直接使用内存或 Dask 分块数组，沿用已有维度名与属性。 |
| `xarray.Dataset` | `xr.open_dataset(...)` | 按 `var` 取变量；如果去掉 CF 辅助变量（`bounds`、`climatology`、`ancillary_variables`、`coordinates`、`grid_mapping`、`cell_measures`）后只剩一个科学变量，不传 `var` 也能自动识别。 |
| `pandas.Series` | `pd.Series(sst, index=dates)` | 按 1D 站点序列处理；默认拿 `series.index` 当时间轴，也可用 `time=...` 覆盖。 |
| `numpy.ndarray`（1D 至 N-D） | `arr` 配合 `time=dates` | 必须显式传入一维 `time=...`。多维数组会按 `len(time)` 自动匹配第 `0` 轴（Python/CF 排列）或第 `-1` 轴（MATLAB `m_mhw` 排列）。 |

时间戳支持 `numpy.datetime64`（`[D]`、`[s]`、`[ms]`、`[us]`、`[ns]`）、带时区的 `pandas.DatetimeIndex` 或 Python `datetime`（自动换算成无时区 UTC）、`xarray.CFTimeIndex`、`cftime.datetime`、带 `<unit> since ...` 属性的未解码 CF 数值坐标、8 位整数 `YYYYMMDD`、ISO 日期字符串以及 Python `datetime.date` / `datetime.datetime`。时间戳必须严格递增且不能有 `NaT`；`freq="daily"` 不允许同一天出现多条次日内记录，高频数据请先重采样到逐日。

## 检测参数说明

下面列出 `mx.detect(data, **kwargs)` 的全量参数。`mx.compute_climatology(...)` 接收输入筛选、`baseline`、阈值参数（`threshold_method`、分位数或 `std_high`/`std_low`）、平滑窗、`mask`、`compat`、`calendar`、`working_dtype`、`memory_limit` 和 `shard`，只输出气候态数据集，不做事件检测（`mx.open_spool(...)` 同样支持 `shard`）。

### 输入、时间与维度参数

| 参数名 | 默认值 | 可选值与含义 |
| --- | --- | --- |
| `data` | 必填 | 输入路径、通配符、路径序列、`xarray.DataArray`、`xarray.Dataset`、`pandas.Series` 或 `numpy.ndarray`。 |
| `var` | `None` | 精确变量名（如 `sst`、`thetao`、`so`、`ph`、`o2`、`spco2`）、CF `standard_name` 或常用海洋别名（`"sst"`、`"temp"`、`"salinity"`、`"chlorophyll"`、`"oxygen"`、`"ph"`、`"pco2"` / `"co2"`）。单科学变量文件可省略；多变量文件（如含 `sst`、`anom`、`err`、`ice` 的 OISST）必须指定。 |
| `time` | `None` | 一维时间坐标数组。传入原始 `numpy.ndarray` 时必填；传入 `pandas.Series` 时可用它替换默认索引。 |
| `time_dim` | `"auto"` | 时间维度名。`"auto"` 依次检查 CF `axis="T"`、`cartesian_axis="T"`、`standard_name="time"`、CF 时间单位、`datetime` 类型及常见名（`time`、`valid_time`、`time_counter`、`ocean_time`、`t`、`date`、`dates`）。 |
| `squeeze_singleton` | `False` | 压缩长度为 1 的非时间维：`False` 保留全部维度；`True` 压缩所有长度为 1 的非时间维；传入维度名（如 `"zlev"`）或名称列表仅压缩指定维度（长度不为 1 时报错）。 |
| `calendar` | `None` | 显式指定日历（`"standard"`、`"gregorian"`、`"proleptic_gregorian"`、`"noleap"`、`"365_day"`、`"360_day"`、`"all_leap"`、`"366_day"`、`"julian"`）。设为 `None` 时自动读 `cftime` 日历，`datetime64` 默认按公历处理。 |
| `freq` | `"daily"` | 时间步长尺度。`"daily"` 对应 Hobday (2016) 逐日默认参数（`window_half_width=5`、`smooth_width=31`、`min_duration=5`、`max_gap=2`）；`"monthly"` 对应 Jacox (2020) 逐月默认参数（`window_half_width=0`、`smooth_width=1`、`min_duration=1`、`max_gap=0`）。 |
| `detect_period` | `None` | 传入 `(start, end)`（日期字符串、整数年份或 `None` 表示不设上限）限定输出事件与格点时间序列的连续时段，只控制输出窗口，与气候态基准期互不影响；`None` 对全时段检测。 |

### 事件、基线与算法参数

| 参数名 | 默认值 | 可选值与含义 |
| --- | --- | --- |
| `event` | `"high"` | 检测方向（`"high"`、`"low"` 或 `"both"`）。采用变量中性的 `"high"` 与 `"low"`，适用于海温、盐度、酸度（pH）、溶解氧、`pCO2`/`CO2` 和叶绿素：`"high"`（别名 `"mhw"`）识别偏高事件（如海洋热浪、高盐或高 `pCO2`），`"low"`（别名 `"mcs"`）识别偏低事件（如海洋冷事件、低盐、酸化低 pH 或低氧），`"both"` 只算一次气候态、同时检出高值和低值极端事件。 |
| `baseline` | `None` | 气候态基线定义：`None` 以全时段构建 `FixedBaseline()`；传入 `(start, end)` 二元组等价于 `FixedBaseline(start, end)`；或传入 `FixedBaseline`、`DetrendedBaseline`、`MovingBaseline`、`FixedThreshold`、`ExternalClimatology` 实例。 |
| `threshold_method` | `"percentile"` | 气候态基线的阈值规则：`"percentile"`（Hobday 2016 / Jacox 2020 分位数）或 `"std"`（均值 ± k 倍标准差：`mean + std_high * std` / `mean - std_low * std`，使用 `compat.var_ddof`，默认 `1`）。 |
| `pctile_high` | `0.90` | `threshold_method="percentile"` 且 `"high"`/`"both"` 模式使用的上百分位阈值，支持 `[0, 1]`（如 `0.90`）或 `(1, 100]`（如 `90`）；仅设 `event="low"` 时忽略。 |
| `pctile_low` | `0.10` | `threshold_method="percentile"` 且 `"low"`/`"both"` 模式使用的下百分位阈值，支持 `[0, 1]` 或 `(1, 100]`；`event="both"` 时须满足 `pctile_low < pctile_high`。 |
| `std_high` | `1.0` | `threshold_method="std"` 且 `"high"`/`"both"` 模式使用的上阈值标准差倍数（须 `> 0`）。 |
| `std_low` | `1.0` | `threshold_method="std"` 且 `"low"`/`"both"` 模式使用的下阈值标准差倍数（须 `> 0`）。 |
| `window_half_width` | `None` | 计算逐日/逐月气候态与分位阈值时，每个年内日序前后取样的半窗宽（`+/- w`）。`None` 在 `"daily"` 下取 `5`（11 天窗），在 `"monthly"` 下取 `0`；须 `>= 0`。 |
| `smooth_width` | `None` | 对季节气候态与阈值做跨年循环滑动平均的窗宽。`None` 在 `"daily"` 下取 `31`，在 `"monthly"` 下取 `1`（不平滑）；须 `>= 1`。 |
| `min_duration` | `None` | 构成一次事件所需的最少连续超阈值步数。`None` 在 `"daily"` 下取 `5`，在 `"monthly"` 下取 `1`；须 `>= 1`。 |
| `max_gap` | `None` | 相邻满足时长事件之间允许传递合并的最大非超阈值间隔步数。`None` 在 `"daily"` 下取 `2`，在 `"monthly"` 下取 `0`（不合并）；须 `>= 0`。 |
| `compat` | `"standard"` | 数值兼容性预设名（`"standard"`、`"m_mhw"`、`"m_mhw_python"`、`"oliver"`、`"heatwaveR"`）或自定义 `mx.CompatProfile(...)` 实例。 |

对于 `"low"`（`"mcs"`、低 pH、低氧、低盐等）事件，事件表强度列（`int_max`、`int_mean`、`int_cum`、`int_max_rel_thresh`、`int_mean_rel_thresh`、`int_cum_rel_thresh`）以及格点 `intensity_ts`、`intensity_low_ts`、`daily_category_ts`、`event_category_ts` 均为负值；`int_std`、`int_var`、`rate_onset`、`rate_decline` 与 `category_max` 为非负幅值。

### 缺测与物理下界保护参数

| 参数名 | 默认值 | 可选值与含义 |
| --- | --- | --- |
| `max_pad_length` | `0` | 只在检测阶段线性填补序列中间不超过该步数的短 `NaN` 缺口（气候态估计不插值，首尾 `NaN` 和更长缺口也不补）；`0` 关闭插值。 |
| `min_valid_fraction` | `0.0` | 某日序取样窗内要求的最少有效像元比例（`0.0` 至 `1.0`，海冰边缘常用如 `0.5`）。低于阈值时该日气候态与阈值记为 `NaN`，且循环平滑阶段不会向邻日扩散 `NaN`。 |
| `min_valid_count` | `0` | 某日序取样窗内要求的最少有效样本个数（非负整数，`0` 表示不限），与 `min_valid_fraction` 同时生效。调用 `detect(..., return_valid_count=True)` 或 `compute_climatology(..., return_valid_count=True)` 可返回过滤前每 DOY 的 `n_valid` 供质控。 |
| `lower_bound` | `None` | 与输入同单位的物理下限（如摄氏度海温冰点 `-1.8`、开尔文海温 `271.35`，或盐度、`pCO2`、溶解氧、叶绿素等非负物理量的 `0.0`）。若单位像开尔文、下界填得像摄氏度，会自动发 `UserWarning` 提醒。 |
| `bound_policy` | `"flag"` | 设定 `lower_bound` 后的处理方式：`"flag"` 正常检测，并对事件中观测或阈值进入下界 `0.05` 范围内（或 `abs(thresh - clim) <= 1e-6`）的记录标记 `near_lower_bound=True`；`"mask"` 将 `clim <= lb + 1e-9` 或 `thresh <= lb + 1e-9` 的步长按缺测跳过；`"floor"` 将观测、`clim` 与阈值统一截断到 `lower_bound` 以上。 |
| `mask` | `None` | 可选布尔掩膜（`numpy.ndarray`、`xr.DataArray` 或 `mx.LazyMask`，`True=保留`、`False=排除`），同样支持传入 `compute_climatology(...)`。默认 `None` 不做额外剔除，只自动跳过全 `NaN` 陆地像元；静态空间掩膜会在 `0 ms` 内跳过 `False` 格点，时变 `LazyMask` 或 Dask 分块掩膜严格按 `memory_limit` 惰性计算。 |
| `region` | `None` | 可选空间子区域，维度 -> `[最小值, 最大值]`（经度按 `[西界, 东界]`，如 `{"lat": [-35, -25], "lon": [145, 160]}`）；自动匹配 `lat`/`latitude`、`lon`/`longitude`、`depth`/`lev`，支持 `0–360°`/`-180–180°` 自动换算及跨 `180°`/`0°` 经线（如 `lon: [170, -170]`）。分块前裁剪，配套的 `DataArray` 掩膜（含别名维度及 `config.yaml` 中的惰性 `mask.aux`）也会同步预裁剪。 |

### 可选显式掩膜与海冰预处理（`mx.build_mask`）

默认 `mask=None` 时，所有有限海洋观测值原样保留，只自动跳过全 `NaN` 陆地像元。要剔除海冰、过滤质控标记或圈定 ROI，提前调用 `mx.build_mask(...)` 构造惰性布尔掩膜，再传给 `mx.detect(..., mask=...)`。普通单文件 NetCDF/Zarr（不传 `chunks=` / 无需 Dask）会返回零拷贝 `mx.LazyMask` 按瓦片惰性求值（需要显式数组时调用 `.to_dataarray()` / `.compute()`）；作用于主变量的数值/区间规则直接复用已读入内存的瓦片、不重复读盘，`config.yaml` 中的单文件未缩放整型 `aux_file` 会保留紧凑整型并自动将 CF `_FillValue` 归入 `aux_na_value`：

```python
import xarray as xr
import marine_extremes as mx

with xr.open_dataset("OISST_1982_2025.nc", chunks={"time": 2000}) as ds:
    sst = ds["sst"].isel(zlev=0)
    # 1. 按专门海冰变量筛选（OISST 无冰开阔海面 ice 为 NaN，必须显式传 aux_nan_as_valid=True；
    #    aux_inclusive=False 可精确表达 SIC < 0.15；裸 uint8 海冰缺测码 255 用 aux_na_value=255 视同 NaN，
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
| `return_daily_category_ts` | `True` | 是否输出/写入 `int8` 逐日 Hobday (2018) 等级格点 `daily_category_ts`（高值 `+1` 至 `+4`，低值 `-1` 至 `-4`，非事件 `0`，陆地/缺失 `-128`）。 |
| `return_event_category_ts` | `False` | 是否输出/写入 `int8` 格点 `event_category_ts`，把每次事件的峰值等级（含正负号）填满该事件的全部时间步。 |
| `working_dtype` | `"auto"` | 送进 Rust 内核的瓦片缓冲精度（`"auto"`、`"float32"`、`"float64"`）。`"auto"` 遇到原始数据或 CF 打包编码为 `float32`/`float16`/`int16`/`uint16` 的输入时使用紧凑 `float32` 瓦片，内核累加仍全程用 `f64`。 |
| `clim_dtype` | `"float64"` | `clim`、`thresh_high` 与 `thresh_low` 的存储精度：`"float64"` 或 `"float32"`（设为 `"float32"` 可将气候态体积与写入耗时减半，搭配 4D `MovingBaseline` 尤为明显）。 |
| `intensity_dtype` | `"float64"` | `intensity_ts`、`intensity_high_ts` 与 `intensity_low_ts` 的输出与存储精度：`"float64"` 或 `"float32"`（可将强度时间序列内存与文件体积减半）。 |
| `events_dtype` | `"float64"` | 事件表浮点指标列（`int_max`、`int_mean`、`int_cum`、变化率、等级占比）的存储精度：`"float64"` 或 `"float32"`（Parquet 体积约降 40–50% 且加速下游扫表）。 |
| `align_time` | `"exact"` | 掩膜/辅助变量时间与坐标对齐方式：`"exact"`（默认严格对齐）或 `"date"`（自动对齐 `valid_time`/`time` 等时间维名、按日历日匹配 12:00 与 00:00、兼容 `float32`/`float64` 坐标尾差；真正跨日错位仍显式报错）。 |
| `memory_limit` | `"auto"` | 空间分块估算的内存上限：`"auto"`（取可用内存的 80%，保底 512 MiB；同时感知 Linux `MemAvailable`、cgroup、Slurm `$SLURM_MEM_PER_NODE` / `$SLURM_MEM_PER_CPU` 与 PBS `$PBS_RESC_MEM`）、整数字节数或字符串（如 `"512MB"`、`"4GB"`、`"8GiB"`）。未设置 `RAYON_NUM_THREADS` 时，Rayon 线程池也会自动按 `$SLURM_CPUS_PER_TASK` / `$PBS_NP` / `$NCPUS` / CPU 亲和度封顶。 |
| `io_strategy` | `"auto"` | 文件型输入的读取策略：`"auto"` 在内存占用 `<= 50% memory_limit` 时采用单遍分批内存预读（含时变掩膜）；若内存装不下且检测到压缩全帧 NetCDF（`>= 4` 瓦片）且磁盘剩余空间 `>= 1.15x` 则自动切换 `"transpose_spool"` 临时落盘转置，否则退回 `"tile"`。也可显式指定 `"tile"`、`"preread"` 或 `"transpose_spool"`。 |
| `spool_dir` | `None` | `io_strategy="transpose_spool"`（或 `"auto"` 自动触发时）临时未压缩条带文件的存放目录；采用 Rust 后台双缓冲写入器配合本地文件系统 `posix_fallocate` 预分配与 Linux `posix_fadvise(DONTNEED)` 页缓存驱逐，并结合融合流式读转置（`read_spool_strip_into`）与顺序条带缓存。为 `None` 时优先使用节点本地高速盘（`$SLURM_TMPDIR`、`$PBS_JOBFS`、`$JOBFS`、`$LOCAL_SCRATCH`、`$LSCRATCH`，需本地文件系统且剩余空间 `>= 1.15x`），其次 `$TMPDIR`/`/tmp`，不足时回退到 `out` 所在目录（若落在 NFS/Lustre/GPFS 等网络盘会发出告警），运行结束或出错时自动清理。若同一数据源需跑多个基线方案（如 `FixedBaseline` + `MovingBaseline`），可用 `with mx.open_spool(data, mask=..., spool_dir=..., progress=True) as sp:` 一次性解压落盘并共享给多次 `mx.detect()` / `mx.compute_climatology()` 调用。 |
| `out` | `None` | 单目标输出路径（`.nc`、`.mat`、`.zarr`、`.npz`、`.parquet`、`.feather`、`.csv`）。`None` 返回纯内存 `DetectResult`；传入路径后按空间瓦片流式写出，不产生伴随副文件。 |
| `out_format` | `None` | 强制指定输出格式，优先级高于 `out` 扩展名（若后缀对不上会自动改写成所选格式的后缀）：`"netcdf"`（`"nc"`、`"nc4"`、`"netcdf4"`）、`"mat"`（`"mat73"`、`"matlab"`）、`"mat_detectc"`（`"mat_cell"`、`"detectc"`）、`"zarr"`、`"npz"`（`"numpy"`）、`"parquet"`（`"pq"`）、`"feather"`（`"ipc"`、`"arrow"`）、`"csv"`、`"csv_entries"`（`"entries"`）。 |
| `mat_layout` | `"v73"` | `.mat` 写入布局，两档都是无 2 GB 上限的 v7.3 HDF5：`"v73"` 流式写入格点场、事件结构体与 CSR `grid_offsets`（支持 O(1) 懒查表）；`"detectc"` 缓冲组装并写入兼容 MATLAB `m_mhw1.0` 的 `MHW` 元胞结构。 |
| `clim_out` | `None` | 可选轻量化气候态副输出路径（`.nc`/`.zarr`），同遍流式写出 `seas`、`thresh_high`、`thresh_low`（及可选 `n_valid`、`trend_*`），即使主输出 `out` 为表格格式（`.parquet`/`.csv`/`.feather`）或纯内存也可用；格式与 `mx.compute_climatology()` 及 `ExternalClimatology.from_dataset()` 完全一致。 |
| `shard` | `None` | 0 起始空间分片规格（`"auto"`、`"i/N"`、`(i, N)` 或 `mx.ShardSpec(i, N)`，满足 `0 <= i < N`），同样支持 `compute_climatology()`、`open_spool()`、`run_from_config()` 与 `marine-extremes-run --shard`。`"auto"` 自动识别 Slurm 作业数组（`SLURM_ARRAY_TASK_ID`）、PBS 作业数组（`PBS_ARRAY_INDEX`/`PBS_ARRAYID` 配合 `PBS_ARRAY_RANGE` 或 `MX_SHARD_COUNT`）及 MPI rank/size（`OMPI_COMM_WORLD_RANK`/`SIZE`、`PMI_RANK`/`SIZE`）。除非启用 `zarr_region=True`，输出（含 `clim_out`）自动追加 `stem.shard_0000_of_0016.ext` 后缀。 |
| `zarr_region` | `False` | Zarr 零合并并发区域写入模式。须配合 `shard=...` 及经 `mx.init_zarr_output(..., shard_count=N)` 或 `marine-extremes-run config.yaml --init-zarr --shards N` 预初始化的 `.zarr` 存储（块边界按分片宽度最大公约数严格对齐，无分块锁冲突）。格点场直接并发写入各自空间区域、免合片；事件表写入配套分片 Parquet（`stem.shard_0000_of_0016.parquet`）。 |
| `progress` | `False` | 向 `stderr` 节流打印分块进度与 ETA（同时写入 `logging.getLogger("marine_extremes")`）。结构化耗时拆解（`io_strategy`、`n_tiles`、`preread_sec`、`io_sec`、`prep_sec`、`compute_sec`、`write_sec`、`total_sec`）始终记录在返回的 `result.metadata["timing_breakdown"]`（落盘元数据记录 finalize 前瓦片耗时，`.feather` 仅在内存中保留）。 |

## 基线类型

| 基线类 | 构造参数与作用 |
| --- | --- |
| `FixedBaseline(start=None, end=None, clim_data=None, clim_time=None, clim_var=None)` | 经典 Hobday et al. (2016) 固定参考期气候态，`start`/`end` 省略时默认取全时段；传入 `clim_data`（可选 `clim_time`、`clim_var`）可用外部数据集计算气候态，适合跨情景检测（如 CMIP6 历史期基准用于 SSP 未来情景）。 |
| `DetrendedBaseline(method="linear", start=None, end=None, fit_period=None, deseasonalize=True)` | 在 `fit_period`（默认全时段，忽略 `NaN`）上逐像元拟合线性或二次 OLS 趋势。默认 `deseasonalize=True` 时与各 DOY 季节均值联合拟合，避免非整年时段和海冰掩膜引起斜率偏差；保留均值并减去趋势项后再按 `(start, end)` 求气候态与事件，回归系数保存在 `res.trend`。 |
| `MovingBaseline(window_years=31, center=True, boundary="clamp", clim_data=None, clim_time=None, clim_var=None)` | 多年滑动窗口气候态（如 11 年或 31 年），Rust 内核对相邻年份采用零误差增量分位数归并加速。`center=True` 使用对称中心窗，`center=False` 使用向后滑动窗；`boundary="clamp"` 在序列首尾保持固定 `window_years` 年宽，`"shrink"` 会随可用年份收缩窗口；同样支持外接 `clim_data`、`clim_time`、`clim_var`。 |
| `FixedThreshold(threshold_high=None, threshold_low=None, climatology=0.0)` | 直接指定标量或空间网格阈值（`float`、`numpy.ndarray` 或 `xr.DataArray`）及基准 `climatology`，适合珊瑚白化温度、盐度、pH、`pCO2` 或低氧固定阈值检测。 |
| `ExternalClimatology(seas, thresh_high=None, thresh_low=None)` | 复用内存数组或 NetCDF/Zarr 文件中已算好的季节气候态 `seas` 与高低阈值（支持 `doy`、`(year, doy)` 或 `time` 维度布局），可直接用 `ExternalClimatology.from_dataset(clim_ds)` 从 `mx.compute_climatology(...)` 构造。 |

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

传入 `out="path"`（或调用 `res.save("path")`、`res.to_mat("path")`、`res.events.save("path")`）会按后缀名（或 `out_format=...`）生成单个完整结果，不产生额外伴随文件：

| 扩展名 / `out_format` | 存储内容与适用场景 | 写入与查询方式 | 外部读取工具 |
| --- | --- | --- | --- |
| `out=None`（内存返回） | 返回 `DetectResult`，直接持有格点 `xr.DataArray` 与内存 `EventCatalog`，适合 1D 站点或小网格。 | 纯内存 | Python（`res.events.to_pandas()`、`res.to_dataset()`） |
| `.nc` / `.nc4` / `.cdf`（`"netcdf"`） | 格点数据推荐默认格式：根组存格点场、坐标与全局属性，`/events` 子组存事件表与 CSR `grid_offsets`。 | 流式写入 + O(1) 懒切片 | `xarray.open_dataset`、MATLAB `ncread`、CDO、Panoply |
| `.mat`（`"mat"`，`mat_layout="v73"`） | HDF5 格式 MATLAB v7.3 文件，含格点场、`events` 列向量结构体、`grid_offsets` 与坐标，无 2 GB 上限。 | 流式写入 + O(1) 懒切片 | MATLAB `load()` / `matfile()`、`h5py` |
| `.mat`（`"mat_detectc"`，`mat_layout="detectc"`） | MATLAB v7.3 HDF5 文件，采用 `m_mhw1.0` 布局：`MHW{i,j}` 元胞数组及 `mclim`、`m90`、`m10`、`mhw_ts`、`category_ts`，无 2 GB 上限。 | 缓冲写入（受 `memory_limit` 校验） | MATLAB `load()` 配合 `m_mhw1.0` 脚本、`h5py` |
| `.zarr`（`"zarr"`） | 单个 Zarr v3 存储目录：根组为 zstd 压缩分块格点场，`/events` 子组存事件表与 `grid_offsets`。 | 流式写入 + O(1) 懒切片 | `xarray.open_zarr(..., consolidated=False)`、`zarr` |
| `.npz`（`"npz"`） | 压缩 NumPy 归档文件，包含格点数组、事件列、CSR `grid_offsets` 与 JSON 元数据。 | 缓冲写入（受 `memory_limit` 校验） | `numpy.load()` |
| `.parquet` / `.pq`（`"parquet"`） | 仅存事件表（不保存格点场）；在 Parquet schema 元数据中嵌入 `grid_offsets` 与空间坐标。 | 流式写入 + O(1) 懒切片 | Pandas、Polars、DuckDB、PyArrow、R Arrow |
| `.feather` / `.ipc`（`"feather"`） | 仅存事件表，使用 Apache Arrow IPC 列式格式并内嵌空间元数据，适合高速零拷贝分析。 | 流式写入 | PyArrow、Polars、R Arrow |
| `.csv`（`"csv"`） | 标准 RFC-4180 纯文本事件表，不含格点场与 `grid_offsets`，适合电子表格或轻量交换。 | 流式写入 | Excel、R、Pandas、Polars |
| `.csv`（`"csv_entries"` / `"entries"`） | 按起止时间排序的事件条目表，带 `period`（`YYYYMMDD-YYYYMMDD`）和 `location`（`5°N, 170°W`）列；Python 中也可调用 `res.events.to_entries()`。 | 缓冲写入（受 `memory_limit` 校验） | Excel、R、Pandas、Polars |

### 格点变量与 `DetectResult` 字段

支持格点的格式（`.nc`、`.mat`、`.zarr`、`.npz`）把下表变量写在根组里，并带上 CF `long_name`、`units` 与 `description` 属性，和内存对象 `res = mx.detect(...)`、`mx.open(...)` 以及 `res.summary()` / `res.events.summary()` 一致。以 3D 海表数据 `(time, lat, lon)` 为例：`FixedBaseline` 和 `DetrendedBaseline` 下的 `clim`、`thresh_high`、`thresh_low` 都是 3D `(lat, lon, doy)`，只有逐年滑窗的 `MovingBaseline` 会多出一维 `year` 变成 4D `(lat, lon, year, doy)`；逐时间步数组保持 3D `(lat, lon, time)`（1D 站点对应 1D，带深度维对应 4D）。

| 变量 / 字段 | 维度形状 | 数据类型 | 含义 |
| --- | --- | --- | --- |
| `clim` | `(*spatial, doy)` 或 `(*spatial, year, doy)` | `float64` 或 `float32` | 按年内日序（`1..366`/`365`/`360` 或 `1..12`）排列的季节气候态；使用 `MovingBaseline` 时多一维 `year`（精度由 `clim_dtype` 控制）。 |
| `thresh_high` | 与 `clim` 相同 | `float64` 或 `float32` | 上阈值曲线（分位数、标准差或固定绝对阈值，`event` 为 `"high"` 或 `"both"` 时生成）。 |
| `thresh_low` | 与 `clim` 相同 | `float64` 或 `float32` | 下阈值曲线（分位数、标准差或固定绝对阈值，`event` 为 `"low"` 或 `"both"` 时生成）。 |
| `n_valid` | 与 `clim` 相同 | `int32` | 每个 DOY 取样窗内参与计算的有效观测样本数（陆地/无效像元为 `0`；由 `return_valid_count=True` 开启，写入格点输出与 `clim_out`）。 |
| `intensity_ts` | `(*spatial, time)` | `float64` 或 `float32` | 合并 Hobday 强度（事件内 `value - clim`，非事件有效步 `0.0`，陆地/缺失 `NaN`；有效超阈值步覆盖对向事件间隙，纯间隙重叠时高事件优先；相对阈值超额在事件表 `int_*_rel_thresh` 列）。 |
| `intensity_high_ts` | `(*spatial, time)` | `float64` 或 `float32` | 高值方向 Hobday 强度（`value - clim`，正值；如热浪 MHW、高盐、高 `pCO2`；仅高值事件内非零，`event` 为 `"high"` 或 `"both"` 时输出）。 |
| `intensity_low_ts` | `(*spatial, time)` | `float64` 或 `float32` | 低值方向 Hobday 强度（`value - clim`，负值；如冷事件 MCS、低 pH、低氧；仅低值事件内非零，被下界掩膜时记 `NaN`，`event` 为 `"low"` 或 `"both"` 时输出）。 |
| `daily_category_ts` | `(*spatial, time)` | `int8` | 逐时间步 Hobday (2018) 等级：高值 `+1..+4`，低值 `-1..-4`，非事件 `0`，陆地或缺失记 `-128`（`mx.CATEGORY_MISSING`，用 `missing_value_code` 属性声明；省略 NetCDF `_FillValue`，避免 `xarray` 打开时将 `int8` 升格为浮点）。 |
| `event_category_ts` | `(*spatial, time)` | `int8` | 与 `daily_category_ts` 编码一致，但将每次事件的峰值等级填满该事件持续期间的所有时间步（由 `return_event_category_ts=True` 开启）。 |
| `trend_intercept`、`trend_slope_per_step`、`trend_quadratic_per_step2` | `(*spatial)` | `float64` | `DetrendedBaseline` 输出的逐像元 OLS 趋势系数（内存中汇集在 `res.trend` 的 `intercept`、`slope_per_step`、`quadratic_per_step2`）。 |
| `grid_offsets` | `(n_pixels + 1,)` | `int64` | `.nc`、`.mat` v7.3、`.zarr`、`.npz` 与 `.parquet` 内置的 CSR 行偏移数组，用于 O(1) `res.events.sel(...)` 切片及免扫表 `count_map()`。 |

### 事件表字段说明

所有输出格式的 `res.events` 使用统一列结构（1D 时间序列不含空间索引与坐标列）：

| 列名 | 数据类型 | 含义 |
| --- | --- | --- |
| `pixel_idx` | `int64` | 按行优先展平后的 0 起始空间像元索引。 |
| `event_type` | `dictionary<high, low>` | 事件类型：`"high"`（温度 MHW，或高盐、高 `pCO2`/`CO2` 等高值事件）或 `"low"`（温度 MCS，或低盐、低 pH 酸化、低氧等低值事件）。 |
| `<dim>_idx`、`<dim>` | `int32`、坐标类型 | 每个空间/深度维度 `dim` 的整型下标与对应物理坐标值。 |
| `date_start`、`date_peak`、`date_end` | 日期 / 字符串 | 统一截齐到当日零点（`YYYY-MM-DD 00:00:00`），直接返回与 `mx.open()` 读回的格式一致：1678 至 2261 年公历为 `datetime64[ns]`（用 `.dt.year` 提取年份，勿用 `.str[:4]`），超出该区间的公历为 `datetime64[s]`，非公历 `cftime` 为 `"YYYY-MM-DD"` 字符串。 |
| `index_start`、`index_peak`、`index_end` | `int32` | 对应 `detect_period` 内的 0 起始时间步下标。 |
| `duration` | `int32` | 事件持续步数（`index_end - index_start + 1`）。 |
| `int_max`、`int_mean`、`int_cum` | `float64` | 事件期间 `value - clim` 的峰值异常（绝对幅值最大的那一步）、均值与累积值；`"high"` 事件为正，`"low"` 事件为负。 |
| `int_std`、`int_var` | `float64` | 事件有效步 `value - clim` 的非负标准差与方差（自由度 `ddof` 随 `compat` 设定）。 |
| `int_max_rel_thresh`、`int_mean_rel_thresh`、`int_cum_rel_thresh` | `float64` | 相对超阈值异常（`value - thresh`）的峰值、均值与累积值；`"high"` 事件为正，`"low"` 事件为负。 |
| `rate_onset`、`rate_decline` | `float64` | `"high"` 与 `"low"` 事件均取正幅值（单位/步），分别表示起始到峰值、峰值到结束的强度变化速率（有相邻有效步时按 Hobday 半步外插边界计算）。 |
| `category_max` | `int8` | 事件最高 Hobday (2018) 严重程度等级（无符号 `1` 中度、`2` 强、`3` 严重、`4` 极端；格点 `daily_category_ts` 与 `event_category_ts` 对 `"high"` 记 `+1` 至 `+4`、对 `"low"` 记 `-1` 至 `-4`）。 |
| `p_moderate`、`p_strong`、`p_severe`、`p_extreme` | `float64` | 1 至 4 级强度各自占该事件总步数的比例（`0.0` 到 `1.0`）。 |
| `truncated_start`、`truncated_end` | `bool` | 事件是否触及 `detect_period` 的首步或末步。 |
| `near_lower_bound` | `bool` | 当设置 `lower_bound` 时，事件内是否存在观测或阈值落在 `lower_bound + 0.05` 以内，或 `abs(thresh - clim) <= 1e-6`。 |

## 单机与 HPC 集群分片

每个 `marine-extremes` 进程在单节点内以 Rayon 共享内存多线程并行计算；跨节点扩展采用原生**零通信空间分片**（不涉及 MPI 集合通信）。

### 自动宿主与调度器资源感知

保持默认配置（`memory_limit="auto"`、`spool_dir=None`）即可同时适配单机工作站、容器和 HPC 计算节点：

- **内存预算（`memory_limit="auto"`）：** 取可用内存的 80%（保底 512 MiB），自动在 Linux `MemAvailable`、cgroup 限额、Slurm（`$SLURM_MEM_PER_NODE`、`$SLURM_MEM_PER_CPU * cpus`）和 PBS（`$PBS_RESC_MEM`）之间取最小值。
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
  --clim-out outputs/clim.nc \
  --delete-shards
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
    delete_shards=True,
)
```

`merge_shards` / `marine-extremes-merge` 会校验分片完整性（无缺片、无重复）、`shard_config_hash` 一致性、空间坐标与连续覆盖范围，并采用原子落盘（只有在合并文件成功替换后，才按 `--delete-shards` 清理分片）。对于 `.parquet`，合片过程以 O(1) 内存流式拼接行组、重接 CSR `grid_offsets`，并以 O(1) 归并页脚缓存汇总。

### 工作流 B：Zarr 零合并并发区域写入

当输出目标 `out` 为 `.zarr` 时，可先初始化一次全网格容器，将外层空间轴的块边界严格对齐到各分片宽度的最大公约数（确保不同分片绝不共享同一个分块文件，无锁竞争）：

```bash
# 1. 提交前在登录节点初始化一次（或调用 mx.init_zarr_output(..., shard_count=16)）
marine-extremes-run config.yaml --init-zarr --shards 16

# 2. 并发运行作业数组，各分片直接写入专属 Zarr 空间区域，无需合并格点场
marine-extremes-run config.yaml --shard auto --zarr-region

# 3. 可选：将各分片生成的配套事件 Parquet（stem.shard_0000_of_0016.parquet）合并为单文件
marine-extremes-merge "outputs/oisst.shard_*_of_0016.parquet" -o outputs/oisst_events.parquet --delete-shards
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
  --wrap='marine-extremes-merge "outputs/events.shard_*_of_0016.parquet" -o outputs/events.parquet --clim-out outputs/clim.nc --delete-shards'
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
