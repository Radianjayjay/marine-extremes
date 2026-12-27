<h1 align="center">
  <img src="docs/figures/marine-extremes.png" width="96" height="96" alt=""><br>
  marine-extremes
</h1>

<p align="center">从单站到全球网格，用 Python 一次检测海洋热浪与冷事件。</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/"><img src="docs/figures/overview-zh.svg" alt="官网门户与交互演示" width="136" height="40"></a>
  &nbsp;
  <a href="https://radianjayjay.github.io/marine-extremes/docs/config-builder.html"><img src="docs/figures/builder-zh.svg" alt="配置生成器" width="136" height="40"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/marine-extremes/"><img src="https://img.shields.io/pypi/v/marine-extremes.svg" alt="PyPI"></a>
  <a href="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml"><img src="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24579203"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24579203.svg" alt="DOI"></a>
</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/#workbench">交互演示</a> ·
  <a href="docs/reference.zh-CN.md">参数手册</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/#workbench">
    <img src="docs/figures/hero-overview-zh.png" alt="marine-extremes 单站判定曲线与全球 1° OISST 2024 热浪分布图" width="100%">
  </a>
</p>

<a id="性能与精度验证"></a>

## 全球 OISST 性能实测

**44 年全球逐日海温，耗时中位数 44.97 秒，峰值内存 1.74 GiB。** 0.2.3 用 8 个线程处理 1° 网格，逐格点累计检出 **7,554,464** 次热浪和冷事件。三次实测均包含数据读取、事件检测和结果写出。

在 **0.25° 全球网格**上，0.1.7 用 **18.0 分钟**完成检测并将 **1.23 亿**条事件流式写入 Parquet，峰值内存 **5.13 GiB**。

![同机双向检测，marine-extremes 0.1.7、heatwave3 和 MATLAB m_mhw 分别耗时 46.99、227.86 和 889.55 秒，峰值 PSS 分别为 1.44、16.18 和 40.23 GiB](docs/figures/performance-zh.svg)

上图比较同一台服务器上的三种工作流。`marine-extremes` 一次扫描检测高低值并写出 Parquet，另外两种工具分别运行高值和低值检测。各工具的输出格式与事件判定细节有差异。

<details>
<summary>查看三次实测记录、七款工具对比图、精度验证与复现命令</summary>

**0.2.3 本地实测** · Intel Core i9-10920X，8 个 Rayon 线程，`memory_limit="4GB"`。输入为 1982–2025 年 NOAA OISST v2.1，固定基准期为 1982–2011 年。每次使用独立的临时条带，写出 Parquet 事件表和含有效样本数的 NetCDF 气候态，关闭逐日强度与等级网格。

| 运行 | 总耗时 | 其中预读 | 峰值 RSS |
|---|---:|---:|---:|
| 1 | 66.25 秒 | 46.79 秒 | 1.74 GiB |
| 2 | 33.43 秒 | 13.56 秒 | 1.72 GiB |
| 3 | 44.97 秒 | 25.45 秒 | 1.72 GiB |

三次均检出 7,554,464 条事件。逐列核对事件表并检查格点索引、气候态和阈值，结果均与留存的 0.2.1 输出一致。连续运行时未清空操作系统文件缓存，存储速度和缓存状态会影响耗时。

从仓库根目录运行以下命令。请准备含 `sst` 和单层 `zlev` 维度的 1° 文件，每次使用新的输出目录。

```bash
RAYON_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python benchmarks/bench_oisst_shards.py single OISST_1982_2025_r360x180.nc results-1deg --memory 4GB
```

**历史对比** · 0.1.7，双路 Intel Xeon Gold 6132，28 个物理核，220 GiB 内存。七款工具在独立进程中运行。图中的内存指标采用 PSS，按比例分摊共享内存。0.25° 实测使用同一服务器和 16 GB 分块预算，共写出 123,147,189 条事件。

![七款工具在全球网格上的耗时、内存和扩展性](docs/figures/benchmark_perf_zh.png)

**精度验证** · 在塔斯曼海 619 个海洋格点上，`compat="m_mhw"` 与 MATLAB `detectc.m` 的 70,852 条事件全部匹配，气候态最大差值为 2.1 × 10⁻¹⁴ °C。

![跨工具气候态误差和事件匹配情况](docs/figures/benchmark_accuracy_zh.png)

[查看官网的 0.2.1 单次实测与历史版本对比](https://radianjayjay.github.io/marine-extremes/#bench)

</details>

<a id="demo"></a>

## 快速开始

| 你想做什么 | 从这里开始 |
|---|---|
| 先看真实海温数据，无需安装 | [在线切换站点、基线和阈值](https://radianjayjay.github.io/marine-extremes/#workbench) |
| 用自己的文件，尽量少写代码 | [生成配置](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html) · [运行 YAML](#运行-yaml) |
| 用 Python 验证安装 | [13 天模拟海温示例](#python-示例) |
| 让 AI 助手带我操作 | [复制提示词](#ai-助手) |
| 处理全球网格或提交集群任务 | [滑动基线、复合事件与 Slurm](#进阶示例) |

**最近更新** · `1.0.0rc2` 强化科学正确性（循环经度、2 月 29 日跨日历、单位与参数校验、去趋势回放）、数据安全与可验证续跑（`.mx_shards/` 完成标记、成对原子回滚、provenance），新增 `mx.plan()` / `--dry-run [--json]` 与 `--locked` 可复现构建。升级前请阅读[迁移与兼容指南](docs/reference.zh-CN.md#v02x--v100-迁移与兼容指南)与[更新日志](CHANGELOG.md)。[基准测试](benchmarks/README.md)

<a id="install"></a>

### Python 示例

Python 3.11 或更高版本。Python 示例和 YAML 命令行共用这条安装命令。

```bash
python -m pip install -U "marine-extremes[io]"
```

`1.0.0` 正式发布到 PyPI 后，这条命令会安装最新正式版。`1.0.0rc2` 是本地构建的候选版本（尚未发布到 PyPI），请安装本地 wheel 或从源码可编辑安装：

```bash
# 本地 wheel（由当前检出/候选版本构建）
python -m pip install "dist/marine_extremes-1.0.0rc2-"*.whl
# 或从源码可编辑安装（需要 Rust 工具链与 maturin）
maturin develop --release --extras io
```

不用下载数据。下面用固定阈值演示检测流程，阈值仅用于这组模拟海温。

```python
import pandas as pd
import marine_extremes as mx

sst = pd.Series(
    [20.0] + [24.0] * 5 + [20.0] + [16.0] * 5 + [20.0],
    index=pd.date_range("2001-01-01", periods=13),
)
rule = mx.FixedThreshold(threshold_high=23, threshold_low=17, climatology=20)
with mx.detect(sst, event="both", baseline=rule) as res:
    print(res.events.to_pandas()[["event_type", "date_start", "date_end", "duration"]])
```

预期输出中，`high` 是热浪，`low` 是冷事件。持续时间包含起止两天。

```text
  event_type date_start   date_end  duration
0       high 2001-01-02 2001-01-06         5
1        low 2001-01-08 2001-01-12         5
```

### 运行 YAML

在[配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)中选择数据预设，核对变量名、单位、时间尺度和基准期，填写输入路径与新的输出路径。下载 `config.yaml`，在装好上述 Python 包且能访问数据的机器上执行：

```bash
marine-extremes-run config.yaml
```

相对路径请按运行命令时的工作目录填写。生成器在浏览器本地运行，检测由命令行执行。[带注释的配置模板](config.yaml)

<a id="prompts"></a>
<a id="结合-ai-agent-使用skill-与-mcp"></a>

### AI 助手

任选一段复制给 Claude Code、Codex 或 Cursor。使用真实数据时，把 `/data/sst.nc` 换成自己的路径。

**还没有数据**

```text
请帮我安装 marine-extremes，用 13 天模拟海温演示一次热浪和一次冷事件。
画出海温和阈值，解释结果表里的日期、持续时间和强度。无需下载真实数据。
```

**已有 NetCDF 文件**

```text
请用 marine-extremes 分析 /data/sst.nc。先只读元数据，核对变量、单位、
日历、时间范围和网格维度，推荐基线并等我确认。确认后先选一小片海域试算，
将结果写入新文件，说明如何核对事件。等我确认后再跑全网格。
```

**在服务器上计算**

```text
请为 marine-extremes 规划 /data/sst.nc 的全球计算。检查可用 CPU、内存、
磁盘和调度器，估算资源需求，给出缓存、分片方案和 config.yaml 草稿。
先说明如何试算与核验分片，暂不提交作业。
```

<a id="agent-setup"></a>

<details>
<summary>可选安装 · Agent Skill、SSH 工作流和本地 MCP 服务</summary>

要让助手按项目手册检查数据和准备配置，可在有 Node.js 的机器上安装全局 Skill。

```bash
npx skills add Radianjayjay/marine-extremes --skill marine-extremes --global
```

如需 MCP，在同一 Python 环境中安装服务，然后在客户端配置中加入以下条目。

```bash
python -m pip install "marine-extremes[io,mcp]"
```

```json
{ "mcpServers": { "marine-extremes": { "command": "marine-extremes-mcp" } } }
```

[Skill 手册与 SSH 工作流](skills/marine-extremes/SKILL.md) · [MCP 使用说明](docs/reference.zh-CN.md#mcp-数据检查与运行)

</details>

## 如何选择基线

同一个南海格点（20°N，115°E），2024 年有多少个热浪日？在 P90 阈值下，1982–2011 固定基线得到 **161 天**，31 年滑动基线得到 **56 天**，去趋势基线得到 **12 天**。[在线切换基线查看差异](https://radianjayjay.github.io/marine-extremes/#workbench)

| 研究问题 | 建议基线 |
|---|---|
| 相对于同一段历史时期，极端事件如何变化？ | 固定 `FixedBaseline` |
| 相对于各时期的背景气候，哪些事件异常？ | 滑动 `MovingBaseline` |
| 去除长期趋势后，还剩哪些异常？ | 去趋势 `DetrendedBaseline` |
| 水温或溶解氧何时越过指定的生态阈值？ | 绝对阈值 `FixedThreshold` |
| 如何复用已有气候态和阈值文件？ | 外部气候态 `ExternalClimatology` |

[基线参数与适用条件](docs/reference.zh-CN.md#基线类型) · [跨工具兼容预设](docs/reference.zh-CN.md#跨工具兼容预设)

## 进阶示例

<details>
<summary>全球 OISST · 31 年滑动基线与单格点查询</summary>

准备下方路径对应的 1° OISST 文件，确认 `sst` 使用摄氏度、`zlev` 长度为 1，输出目录可写且目标文件名未占用。

```python
from pathlib import Path
import marine_extremes as mx

Path("outputs").mkdir(exist_ok=True)

with mx.detect(
    "data/OISST_1982_2025_r360x180.nc",
    var="sst",
    squeeze_singleton="zlev",
    event="both",
    baseline=mx.MovingBaseline(window_years=31, center=True, boundary="clamp"),
    lower_bound=-1.8,
    bound_policy="flag",
    working_dtype="auto",
    clim_dtype="float32",
    events_dtype="float32",
    memory_limit="8GB",
    progress=True,
    out="outputs/oisst_mhw.parquet",
    clim_out="outputs/oisst_clim.nc",
) as res:
    print(res.summary())
    print(res.events.sel(lat=-42.0, lon=150.0).head())
    print(res.events.count_map().shape)
```

</details>

<details>
<summary>复合事件 · 高温与低氧是否同步发生？无需外部文件</summary>

两条逐日序列共用同一时间轴。模拟海温在 1 月 4–8 日超过 29 °C，溶解氧在 1 月 6–10 日低于 2 mg/L。使用真实数据时，两组诊断的时间和空间坐标需要完全一致。

```python
import marine_extremes as mx
import pandas as pd
import xarray as xr

time = pd.date_range("2001-01-01", periods=15)
sst = xr.DataArray([26] * 3 + [31] * 5 + [26] * 7, coords={"time": time})
oxygen = xr.DataArray([6] * 5 + [1] * 5 + [6] * 5, coords={"time": time})

hot = mx.FixedThreshold(threshold_high=29, climatology=26)
hypoxic = mx.FixedThreshold(threshold_low=2, climatology=6)
with (
    mx.detect(sst, event="high", baseline=hot, return_diagnostics=True) as heat,
    mx.detect(oxygen, event="low", baseline=hypoxic, return_diagnostics=True) as low,
):
    for lag in (0, 2):
        joint = mx.compound_events(heat, low, lag=lag)
        print(lag, joint.n_overlap.item())
```

输出 `0 3` 和 `2 5`。同日比较时重叠 3 天。将海温当天与两天后的溶解氧配对时，有 5 天匹配。

</details>

<details>
<summary>Slurm · 运行 16 个空间分片并合并结果</summary>

在 `config.yaml` 中设置 `out: outputs/oisst.parquet`，然后提交数组任务。

```bash
sbatch --array=0-15 --wrap="marine-extremes-run config.yaml --shard auto"
```

全部 16 个任务成功结束后，再运行一次合并命令。

```bash
marine-extremes-merge "outputs/oisst.shard_*_of_0016.parquet" -o outputs/oisst.parquet
```

</details>

## 核心能力速览

`marine-extremes` 使用 Rust 和 Rayon 并行处理海温、盐度、pCO₂、pH 和溶解氧等标量数据。`event="both"` 让高值和低值检测共用同一套气候态。

- **时间与阈值**　支持逐日和逐月数据、分位数和均值 ± k·σ，可处理 `360_day` 与 `noleap` 日历。
- **掩膜与复合事件**　用 `mx.build_mask` 过滤海冰和质控标记，启用 `return_diagnostics=True` 后可比较两种事件的重叠与滞后。
- **兼容预设**　`standard`、`m_mhw`、`m_mhw_python`、`oliver` 和 `heatwaveR` 可调整分位数算法、阈值比较和闰日处理。
- **存储与查询**　支持 NetCDF、Zarr、MAT、NPZ、Parquet、Feather 和 CSV。用 `mx.open_shards()` 直接查询 Parquet 分片，无需先合并。

**文档导航**：[官网门户](https://radianjayjay.github.io/marine-extremes/) · [配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html) · [完整参数手册](docs/reference.zh-CN.md) · [配置示例 YAML](config.yaml) · [更新日志](CHANGELOG.md) · [问题反馈 Issues](https://github.com/Radianjayjay/marine-extremes/issues) · [参与贡献](CONTRIBUTING.md)

---

## 引用方式

若你在学术论文或业务工作流中使用了 `marine-extremes`，请在引用基础方法学文献（如 Hobday et al., 2016, 2018；Jacox et al., 2020；Schlegel et al., 2021）的同时引用本软件包：

> Ren, J. (2026). *marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes* (Version 1.0.0rc2) [Computer software]. [Zenodo](https://doi.org/10.5281/zenodo.24579203)

```bibtex
@software{marine_extremes,
  author    = {Ren, Jie},
  title     = {marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes},
  version   = {1.0.0rc2},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24579203},
  url       = {https://github.com/Radianjayjay/marine-extremes}
}
```

<details>
<summary>主要方法学参考文献与作者信息</summary>

- Hobday et al. (2016), *Prog. Oceanogr.*, 141, 227–238；Hobday et al. (2018), *Oceanography*, 31(2), 162–173。
- Schlegel et al. (2017), *Prog. Oceanogr.*, 151, 189–205；Schlegel & Smit (2018), *JOSS*, 3(27), 821；Schlegel et al. (2021), *Prog. Oceanogr.*, 198, 102684。
- Oliver et al. (2018), *Prog. Oceanogr.*, 161, 116–130；Zhao & Marin (2019), *JOSS*, 4(33), 1124；Jacox et al. (2020), *Nature*, 584, 82–86；Reynolds et al. (2007), *J. Clim.*, 20(22), 5473–5496。
- **作者**：任杰（Jie Ren），中国科学院南海海洋研究所 / 中国科学院大学（`renjie22@mails.ucas.ac.cn` · [ORCID](https://orcid.org/0009-0000-2806-6771) · [ResearchGate](https://www.researchgate.net/profile/Jie-Ren-126)）。

</details>

<p align="center">
  <a href="https://github.com/Radianjayjay/marine-extremes">
    <img src="docs/figures/star-wave-zh.svg" width="560" alt="点亮 Star 关注 marine-extremes">
  </a>
</p>

## 许可证

当前源码采用 [MIT + NO CLAUDE 许可证（MITNC-1.0）](LICENSE)。第 2 条将 Anthropic 及条款所列相关方排除在授权范围外。独立用户为自身目的、且不为 Anthropic 服务时，仍可自行选择工具。

已发布的 [v0.2.3](https://github.com/Radianjayjay/marine-extremes/blob/v0.2.3/LICENSE) 仍采用 MIT 许可证。

<details>
<summary>Agent Guide · 供 AI 编程/科研助手速查的操作约定</summary>

1. **先检查后计算**：执行检测前务必先读取 NetCDF/Zarr 元数据（变量名、单位、日历、时间范围、单长度维如 `zlev=1`），确认基线后再输出配置或运行。
2. **防止静默错误**：开尔文单位不可直接搭配摄氏度 `lower_bound=-1.8`；主数据与辅助掩膜存在时刻偏移时传 `align_time="date"`；日尺度默认 `min_duration=5`，月尺度 `freq="monthly"` 默认 `min_duration=1`。
3. **大网格先试算**：优先在 `outputs/` 下用小 `region` 试算核验，再扩至全网格；大网格建议 `working_dtype="auto"` + `.parquet`（可配 `clim_out`），重复跑不同基线启用 `cache_dir`，集群使用 `--shard auto`。
4. **完整技能手册**：见 [`skills/marine-extremes/SKILL.md`](skills/marine-extremes/SKILL.md)。

</details>
