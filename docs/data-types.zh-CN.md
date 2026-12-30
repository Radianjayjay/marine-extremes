# 数据类型、缺测编码与跨格式存储规范

[English](data-types.md) · [完整参数手册](reference.zh-CN.md) · [中文首页](../README.zh-CN.md)

本文档记录 `marine-extremes` 的精度链路、格点变量数据类型、缺测值约定以及事件表在不同文件格式下的底层编码。所有格式均保持稳定的磁盘表示，方便直接用 `mx.open()`、`xarray`、`pyarrow` 或 MATLAB 读取，不会出现隐式升格或语义错位。

---

## 1. 输入、计算与输出精度链路

`mx.plan()` 显示解码精度 `decoded_dtype` 和工作精度 `working_dtype`。检测结果的 `result.metadata` 记录以下四个环节的精度。

| 环节 | 元数据 / 参数 | 默认值 | 可选值 | 作用说明 |
| --- | --- | --- | --- | --- |
| CF 解包 | `decoded_dtype`、`decode_policy`（`"cf-packed-float64-v2"`） | 打包数据为 `float64`；未打包保持原始精度 | 内部固定策略 | 先按 `float64` 应用 NetCDF/Zarr 的 `valid_range`、`_FillValue`、`scale_factor` 与 `add_offset`，避免先截断再缩放带来的临界点偏移。 |
| 输入工作缓冲 | `working_dtype` | `"float32"` | `"float32"`、`"float64"`、`"auto"` | 控制分块缓冲、内存预读与 `transpose_spool` 临时条带的精度。默认 `"float32"` 可将缓冲区与临时条带的大小减半；`"float64"` 保留解码后的双精度。选择 `"auto"` 时，若数组或原始存储的数据类型为 `int16`、`uint16`、`float16` 或 `float32`，则用 `float32`，其余用 `float64`。 |
| Rust 计算核 | `compute_dtype` | `"float64"` | 恒为 `float64` | 分位数、滑动平滑、去趋势 OLS、Hobday 强度、方差及增减速率在 Rust 内部一律按 64 位双精度累加与计算。 |
| 结果落盘存储 | `clim_dtype`、`intensity_dtype`、`events_dtype` | `"float64"` | `"float64"`、`"float32"` | 控制气候态与阈值场、逐时步强度场以及事件表浮点指标列的磁盘精度。设为 `"float32"` 可在双精度计算完成后将落盘体积减半。 |

如果输入数组在传入前已经被舍入为 `float32`，再转为 `float64` 无法恢复丢失的临界精度。对打包 NetCDF/Zarr 需要双精度阈值边界一致性时，请在原始文件上直接指定 `working_dtype="float64"`（复用 `open_spool` / `cache_dir` 时同样需指定）。

[全球 OISST 核对结果](../benchmarks/oisst-8core/README.md)显示，使用 `float64` 和 `compat="m_mhw"` 时，本工具与 MATLAB `m_mhw detectc_cpu` 均检出 4,344,899 次热浪。其中 4,344,897 次的格点和起止日期完全一致，另有一次开始日期相差一天、一次结束日期相差一天。另一项核对使用 500 个格点的数据，预先解码为 `float32`，事件匹配率为 100%。

---

## 2. 格点变量字典表

支持格点的主输出（`.nc`、`.zarr`、`.mat` v7.3、`.npz`）及气候态副输出 `clim_out` 包含以下变量，空间维顺序与输入一致（记作 `*spatial`）：

| 变量名 | 写入位置 | 维度形状 | 数据类型 | 缺测 / 非事件编码 | 含义 |
| --- | --- | --- | --- | --- | --- |
| `clim` | 主格点输出 | `(*spatial, doy)` 或 `(*spatial, year, doy)` | `clim_dtype`（默认 `float64`） | `NaN` | 季节气候态（日尺度 `doy` 为 `1..366`/`365`/`360`，月尺度 `1..12`；`MovingBaseline` 多一维 `year`）。 |
| `seas` | `clim_out`、`compute_climatology()` | 同 `clim` | `clim_out` 用 `clim_dtype`（默认 `float64`） | `NaN` | 季节气候态。`compute_climatology()` 始终返回 `float64`，不接受 `clim_dtype` 参数。 |
| `thresh_high`、`thresh_low` | 主格点与 `clim_out` | 同 `clim` | `clim_dtype`（默认 `float64`） | `NaN` | 已启用检测方向的上下阈值曲线。 |
| `n_valid` | 主格点与 `clim_out`（`return_valid_count=True`） | 同 `clim` | `int32` | `0` | 每个 DOY 取样窗内的有限样本数（陆地或掩膜像元为 `0`）。 |
| `intensity_ts` | 主格点（`return_intensity_ts=True`） | `(*spatial, time)` | `intensity_dtype`（默认 `float64`） | 陆地/缺测 `NaN`，非事件有效步 `0.0` | 合并 Hobday 强度（事件内 `value - clim`）。 |
| `intensity_high_ts`、`intensity_low_ts` | 主格点（`return_intensity_ts=True`） | `(*spatial, time)` | `intensity_dtype`（默认 `float64`） | 陆地/缺测 `NaN`，非事件有效步 `0.0` | 分别记录高值和低值事件的距平（`value - clim`），包括合并间隔内的有效观测。 |
| `daily_category_ts` | 主格点（`return_daily_category_ts=True`） | `(*spatial, time)` | `int8` | `-128`（`mx.CATEGORY_MISSING`） | Hobday (2018) 逐时步等级：高值 `+1..+4`，低值 `-1..-4`，事件外或合并间隔内未达到 1 级的有效时步为 `0`，陆地或缺失为 `-128`。 |
| `event_category_ts` | 主格点（`return_event_category_ts=True`） | `(*spatial, time)` | `int8` | `-128`（`mx.CATEGORY_MISSING`） | 将每次事件的峰值有符号等级填满该事件全部时间步（非事件 `0`，陆地或缺失 `-128`）。 |
| `anomaly_ts`、`standardized_anomaly_ts` | 主格点（`return_diagnostics=True`） | `(*spatial, time)` | `intensity_dtype`（默认 `float64`） | `NaN` | 补值与下界处理前的观测距平与标准化距平（总体标准差 `ddof=0`）。 |
| `valid_ts`、`exceedance_high_ts`、`exceedance_low_ts`、`event_high_ts`、`event_low_ts` | 主格点（`return_diagnostics=True`） | `(*spatial, time)` | `int8` | `0` | 逐时步二值标记（`0` 或 `1`），分别表示有效观测、越阈步与合并后的事件成员步。 |
| `trend_intercept`、`trend_slope_per_step`、`trend_quadratic_per_step2` | 主格点与 `clim_out`（`DetrendedBaseline`） | `(*spatial)` | `float64` | `NaN` | 逐像元 OLS 趋势系数（`clim_out` 另存内部 `trend_*` 回放参数）。 |
| `grid_offsets` | `.nc`（`/events`）、`.zarr`（`events/`）、`.mat` v7.3、`.npz`、`.parquet` 元数据 | `(n_pixels + 1,)` | `int64` | 无（单调递增偏移） | CSR 行偏移索引，用于按 `pixel_idx` 在 O(1) 时间内定位单个格点的事件切片。 |

---

## 3. 缺测值语义（`NaN`、`-128`、`0`）与未完成分片 Zarr 说明

格点数组有意区分三类缺测与非事件编码：

1. **`NaN`（浮点格点）**：用于 `clim`/`seas`、`thresh_*`、`intensity_*`、`anomaly_*`、`trend_*` 中的陆地、掩膜步或有效样本不足的 DOY。在 `intensity_*` 中，有效的非事件海洋步为 `0.0`，不是 `NaN`。
2. **`-128`（`mx.CATEGORY_MISSING`，`int8` 等级格点）**：`daily_category_ts` 和 `event_category_ts` 均用 `-128` 标记陆地或缺测，并附带属性 `missing_value_code = -128`。合并间隔内，若当天观测有效且未达到 1 级，`daily_category_ts` 为 `0`，对应的 `event_high_ts` 或 `event_low_ts` 为 `1`，`event_category_ts` 仍记录带正负号的事件最高等级。
   - **NetCDF4**：有意省略 `int8` 和 `int32` 变量的 `_FillValue` 属性，防止 `xarray.open_dataset()` 打开时把紧凑整型自动升格为 `float32`/`float64`。
   - **Zarr**：出于同样的原因，`int8` 等级数组在元数据中保留 `fill_value = 0`，并在计算阶段对全陆地或空分块显式写入 `-128`。
3. **`0`（`int32` 计数与 `int8` 诊断标记）**：用于 `n_valid` 的陆地/无效像元，以及 `valid_ts`、`exceedance_*_ts`、`event_*_ts` 的假值步。

### 未完成的分片 Zarr 存储

通过 `--init-zarr` / `init_zarr_output` 预初始化的 Zarr 并发区域存储会在 `.mx_shards/` 下记录各分片完成标记。某个分片尚未完成写入前，该区域未写入的块保持 Zarr 的数组默认 `fill_value`（浮点为 `NaN`，`int8`/`int32` 为 `0`，而**不是** `-128`）。

- `mx.open(store)` 会核验 `.mx_shards/`，只要存在缺失或未验证分片就会直接报错。
- 若使用 `mx.open(store, allow_incomplete=True)` 或直接调用 `xr.open_zarr(store)` 读取未完成存储，尚未写入分片区域内的 `daily_category_ts` / `event_category_ts` 会显示为 `0`。正式统计前请先确认所有分片已完成。

---

## 4. 事件表跨格式编码对照表

`int_mean` 和 `int_cum` 计入合并间隔内的有效距平，均值或累积值的符号可能因此反转。请用 `event_type` 区分高值和低值事件。

负年份的负号作用于整个 `YYYYMMDD` 数值，例如 `-0050-01-02` 存为 `-500102`。请用 `mx.open()` 解码后的日期排序，直接按整数排序会颠倒同一负年份内的日期顺序。读取时也兼容旧文件中的 `年 × 10000 + 月 × 100 + 日` 编码（同一天为 `-499898`）。非负年份的编码不变。

所有输出格式的事件表具有统一的逻辑结构（`res.events`），由 `mx.open()` 与 `mx.open_shards()` 自动还原为一致的 Arrow / Pandas 类型：

`detectc` 元胞内的矩阵各列均为 `float64`。NPZ 事件列统一带 `event__` 前缀，例如 `event__duration`。

| 字段组 | 内存 / Parquet / Feather | NetCDF4（`/events`） | Zarr（`events/`） | MATLAB v7.3（`.mat`） | MATLAB `detectc`（`.mat`） | NPZ（`.npz`） | CSV（`.csv`） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pixel_idx` | `int64` | `int64` | `int64` | `int64` | 省略（由元胞格点位置表示） | `int64` | 十进制整数 |
| `event_type` | 内存和 Parquet 用 Arrow 字典，Feather 展平为 UTF-8 `string` | `int8`（`+1` 高值，`-1` 低值） | `int8`（`+1` 高值，`-1` 低值） | `int8`（`+1` 高值，`-1` 低值） | `MHW` 元胞末列，高值 `+1`，低值 `-1` | `int8`（`+1` / `-1`） | `"high"` / `"low"` |
| `date_start`、`date_peak`、`date_end` | `timestamp[ns]`（1678–2261）、`timestamp[s]`（其他公历）、UTF-8 `"YYYY-MM-DD"`（非公历 `cftime`） | `int32` `YYYYMMDD` | `int32` `YYYYMMDD` | `int32` `YYYYMMDD` | 仅 `mhw_onset`、`mhw_end`，格式为 `YYYYMMDD` | `int32` `YYYYMMDD` | `"YYYY-MM-DD"` |
| `index_*`、`duration`、`<dim>_idx` | `int32` | `int32` | `int32` | `int32` | `mhw_dur` 与从 1 开始的 `<dim>_loc` | `int32` | 十进制整数 |
| 浮点指标列（`int_*`、`rate_*`、`p_*`） | `events_dtype`（默认 `float64`，可选 `float32`） | `events_dtype` | `events_dtype` | `events_dtype` | `int_max`, `int_mean`, `int_std`, `int_cum` | `events_dtype` | 十进制浮点 |
| `category_max` | `int8`（`1..4`，无符号） | `int8`（`1..4`） | `int8`（`1..4`） | `int8`（`1..4`） | 峰值等级 | `int8`（`1..4`） | `1`–`4` |
| `truncated_*`、`near_lower_bound` | `bool` | `int8`（`0`/`1`） | `bool` | `uint8`（`0`/`1`） | 省略 | `bool` | `True` / `False` |
| 字符串空间坐标（如站点编号） | UTF-8 字符串 | 定长 `S1` 字符数组（`utf-8`） | UTF-8 字符串数组 | `/events` 跳过字符串列并警告 | 省略 | Unicode 数组 | 纯文本字符串 |
| `grid_offsets` CSR 索引 | Parquet 文件元数据（zlib 压缩计数）；Feather 省略 | `/events/grid_offsets`（`int64`） | `events/grid_offsets`（`int64`） | `/grid_offsets`（`int64`） | `/grid_offsets`（`int64`） | `grid_offsets`（`int64`） | 省略 |

---

## 5. 最小正确读取示例（Python 与 MATLAB）

### Python：推荐 `mx.open()` 及直接用 `xarray` / `pyarrow` 读取

```python
import xarray as xr
import pyarrow.parquet as pq
import marine_extremes as mx

# 1. 推荐方式：统一还原格点场、事件表、CSR 索引与元数据
with mx.open("outputs/oisst_mhw.nc") as res:
    df = res.events.sel(lat=-42.0, lon=150.0)
    cat = res.daily_category_ts  # int8，-128 表示陆地或缺失

# 2. 直接用 xarray 读取：统计等级时显式过滤 -128
with xr.open_dataset("outputs/oisst_mhw.nc") as ds:
    cat = ds["daily_category_ts"]
    ocean_cat = cat.where(cat != mx.CATEGORY_MISSING)  # 保留 0 与 ±1..±4
    # 达到 1 级及以上的逐日热浪天数（合并间隔内 daily_category_ts == 0）。
    # 若需统计包含合并间隔日的完整事件成员天数，请开启 return_diagnostics=True 并累加 ds["event_high_ts"]。
    n_cat_mhw_days = (cat > 0).sum("time").where(ocean_cat.notnull().any("time"))

# 3. 直接按列读取 Parquet 事件表
table = pq.read_table("outputs/oisst_mhw.parquet", columns=["event_type", "date_start", "duration", "int_max"])
```

### MATLAB：读取 NetCDF4 与 `.mat`（v7.3 / `detectc`）

```matlab
% 1. 读取 NetCDF4 格点场（MATLAB 维度顺序与 Python 相反）
clim = ncread('outputs/oisst_mhw.nc', 'clim');
cat  = ncread('outputs/oisst_mhw.nc', 'daily_category_ts');  % int8
valid_ocean = (cat ~= int8(-128));
% 达到 1 级及以上的逐日热浪天数；若需包含合并间隔日的完整事件成员天数，
% 请在检测时设置 return_diagnostics=True 并累加 ncread(..., 'event_high_ts')。
cat_mhw_days = sum(cat > 0, 1);  % MATLAB 中 time 位于第 1 维
cat_mhw_days(~any(valid_ocean, 1)) = NaN;

% 2. 读取 NetCDF4 的 /events 组事件列
ev_type = ncread('outputs/oisst_mhw.nc', '/events/event_type'); % +1 高值，-1 低值
d_start = ncread('outputs/oisst_mhw.nc', '/events/date_start'); % int32 YYYYMMDD
int_max = ncread('outputs/oisst_mhw.nc', '/events/int_max');

% 3. 用 h5read 读取 MATLAB v7.3 输出（mat_layout="v73"）
% v7.3 写入前已转置格点场。h5read 读出时 time 在末维，ncread 读取 NetCDF 时在首维。
int_ts = h5read('outputs/oisst_mhw.mat', '/intensity_ts');
ev_dur = h5read('outputs/oisst_mhw.mat', '/events/duration');

% 4. 读取兼容 m_mhw 的输出（mat_layout="detectc"）
S = load('outputs/oisst_detectc.mat');  % 包含 MHW 元胞数组
```
