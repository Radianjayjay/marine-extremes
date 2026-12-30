<h1 align="center">
  <img src="docs/figures/marine-extremes.png" width="96" height="96" alt=""><br>
  marine-extremes
</h1>

<p align="center">从单点时间序列到全球网格数据，检测海温、盐度、溶解氧、pH、pCO₂、叶绿素等变量的高值和低值事件。</p>

<p align="center">
  <a href="https://radianjayjay.github.io/marine-extremes/"><img src="docs/figures/overview-zh.svg" alt="项目总览" width="136" height="40"></a>
  &nbsp;
  <a href="https://radianjayjay.github.io/marine-extremes/docs/config-builder.html"><img src="docs/figures/builder-zh.svg" alt="配置生成器" width="136" height="40"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/marine-extremes/"><img src="https://img.shields.io/badge/PyPI-marine--extremes-3775A9" alt="PyPI"></a>
  <a href="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml"><img src="https://github.com/Radianjayjay/marine-extremes/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24579203"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24579203.svg" alt="DOI"></a>
</p>

<p align="center">
  <a href="docs/reference.zh-CN.md">参数手册</a> ·
  <a href="docs/data-types.zh-CN.md">数据类型与缺测规范</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#prompts">AI 提示词</a> ·
  <a href="README.md">English</a>
</p>

<a id="性能与精度验证"></a>

## 全球 OISST 性能实测

使用 8 个物理核和默认的单精度输入缓冲（`working_dtype="float32"`），marine-extremes **用 13.49 秒检出 4,344,043 次海洋热浪**，峰值 PSS 为 **5.07 GiB**；切换为双精度（`working_dtype="float64"`）后，**用 14.93 秒检出 4,344,899 次热浪**（峰值 PSS 8.88 GiB）。两组测试均设为 `compat="m_mhw"`，预先将 44 年的全球 1° OISST 逐日海温数据读入内存，结果也保存在内存中。

双精度检测的全球事件总数与 MATLAB `m_mhw detectc_cpu` 一致。4,344,899 次事件中，4,344,897 次的格点和起止日期完全吻合，另有一次开始日期相差一天、一次结束日期相差一天。另一项核对将 500 个格点的数据预先解码为单精度，事件匹配率为 100%。

<picture>
  <source media="(max-width: 680px)" srcset="docs/figures/oisst-zh-mobile.svg">
  <img src="docs/figures/oisst-zh.svg" alt="marine-extremes 单精度（默认）和双精度分别耗时 13.49 秒和 14.93 秒，峰值 PSS 分别为 5.07 和 8.88 GiB，检出 4,344,043 和 4,344,899 次热浪。" width="100%">
</picture>

[查看测试方法、6 次精度对照和 48 次归档运行记录](https://github.com/Radianjayjay/marine-extremes/blob/main/benchmarks/oisst-8core/README.md)

## 核心能力速览

`marine-extremes` 使用 Rust 和 Rayon 并行处理海温、盐度、pCO₂、pH 和溶解氧等标量数据。设置 `event="both"` 时，高值与低值检测共用同一套气候态。

- **时间与阈值**　可按日或按月检测，阈值可选分位数或均值 ± k·σ。支持 `360_day` 和 `noleap` 日历。
- **掩膜与复合事件**　用 `mx.build_mask` 过滤海冰和质控标记，启用 `return_diagnostics=True` 后可比较两种事件的重叠与滞后。
- **兼容预设**　`standard`、`m_mhw`、`m_mhw_python`、`oliver` 和 `heatwaveR` 可调整分位数算法、阈值比较和闰日处理。
- **存储与查询**　支持 NetCDF、Zarr、MAT、NPZ、Parquet、Feather 和 CSV。用 `mx.open_shards()` 直接查询 Parquet 分片，无需先合并。

<a id="demo"></a>

## 快速开始

<table width="100%" align="center">
  <thead>
    <tr><th width="500" align="center">你想做什么</th><th width="500" align="center">从这里开始</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">分析自己的数据</td><td align="center"><a href="https://radianjayjay.github.io/marine-extremes/docs/config-builder.html">填写配置</a> → <a href="#运行-yaml">运行检测</a></td></tr>
    <tr><td align="center">请 AI 助手指导我操作</td><td align="center"><a href="#ai-助手">复制提示词</a></td></tr>
    <tr><td align="center">先用模拟数据练习</td><td align="center"><a href="#python-示例">13 天模拟海温示例</a></td></tr>
    <tr><td align="center">处理全球网格或提交集群任务</td><td align="center"><a href="#进阶示例">滑动基线、复合事件与 Slurm</a></td></tr>
  </tbody>
</table>

[选择基线](#如何选择基线) · [引用方式](#引用方式)

<a id="prompts"></a>
<a id="结合-ai-agent-使用skill-与-mcp"></a>

### AI 助手

**第一次使用时**，复制下面整段文字发给 AI 助手。它会发来配置页链接，并引导你填写参数。已有配置时，直接发送配置页生成的提示词或 `config.yaml` 即可。

```text
marine-extremes · https://github.com/Radianjayjay/marine-extremes
Python 包：marine-extremes
如需安装：python -m pip install "marine-extremes[io]"
Python 导入：import marine_extremes as mx
命令行：marine-extremes-run

请用 marine-extremes 帮我分析海洋极端事件。

先发给我一个能直接打开的配置页链接。
有本地源码时，请链接到 docs/config-builder.html。否则请用在线配置页
https://radianjayjay.github.io/marine-extremes/docs/config-builder.html

带我填写输入路径、变量名和输出路径，选择高值、低值或两者，并确定基准期。
提醒我点击“复制 AI 提示词”并粘贴到这里，或下载 config.yaml 发给你。

收到配置后，请用 marine-extremes-run config.yaml --dry-run 预检。
告诉我预计需要多少内存、检测范围和输出路径，等我确认后再运行。
如果我选择先试算，请另存试算结果，再问我是否正式运行。最后请解释结果。
```

勾选“AI 小规模试算”后，请发送**复制的提示词**。这个选项不会写入 `config.yaml`。分享前请核对文件路径。

**其他场景**　展开后复制所需的提示词。请将示例路径 `/data/sst.nc` 换成自己的文件路径。

<details>
<summary>没有数据，先用 13 天模拟数据练习</summary>

```text
marine-extremes · https://github.com/Radianjayjay/marine-extremes
Python 包：marine-extremes
如需安装：python -m pip install "marine-extremes[io]"
Python 导入：import marine_extremes as mx
命令行：marine-extremes-run

请先让我选择一个海洋变量，再模拟 13 天的逐日数据，无需下载真实数据。
按该变量的单位设置固定阈值（FixedThreshold），演示一次高值和一次低值事件。
请画出时间序列和阈值线，解释每次事件的起止日期、持续时间和强度。
```

</details>

<details>
<summary>检查已有的 NetCDF 文件</summary>

```text
marine-extremes · https://github.com/Radianjayjay/marine-extremes
Python 包：marine-extremes
如需安装：python -m pip install "marine-extremes[io]"
Python 导入：import marine_extremes as mx
命令行：marine-extremes-run

请先只读取 /data/sst.nc 的元数据，核对变量、单位、日历、时间范围和网格维度。
推荐基准期并生成 config.yaml，用 marine-extremes-run config.yaml --dry-run 预检。
告诉我预计内存用量、检测范围和输出路径。等我确认后再运行，只有我要求时才试算。
将结果写入新文件，并说明如何核对事件。
```

</details>

<details>
<summary>规划集群任务，暂不提交</summary>

```text
marine-extremes · https://github.com/Radianjayjay/marine-extremes
Python 包：marine-extremes
如需安装：python -m pip install "marine-extremes[io]"
Python 导入：import marine_extremes as mx
命令行：marine-extremes-run

请为 marine-extremes 规划 /data/sst.nc 的全球计算。检查可用 CPU、内存、
磁盘和调度器，估算资源需求，给出缓存、分片方案和 config.yaml 草稿。
先说明如何试算与核验分片，暂不提交作业。
```

</details>

<a id="agent-setup"></a>

<details>
<summary>可选工具 · 安装 Skill 或连接 MCP 服务</summary>

要让助手按项目手册检查数据和准备配置，可在有 Node.js 的机器上安装全局 Skill。

```bash
npx skills add Radianjayjay/marine-extremes --skill marine-extremes --global
```

如需 MCP，请在源码目录运行下方安装命令。若客户端使用 `mcpServers`，将服务条目合并到已有配置。其他客户端可将 `marine-extremes-mcp` 注册为 stdio 命令。

```bash
python -m pip install -e ".[io,mcp]"
```

```json
{ "mcpServers": { "marine-extremes": { "command": "marine-extremes-mcp" } } }
```

如需限制 MCP 访问目录，见 [`--allow-root` 和 `MX_MCP_ALLOWED_ROOTS`](docs/reference.zh-CN.md#mcp-数据检查与运行)。

[Skill 手册与 SSH 工作流](skills/marine-extremes/SKILL.md) · [MCP 使用说明](docs/reference.zh-CN.md#mcp-数据检查与运行)

</details>

<details>
<summary>AI 助手操作指南</summary>

使用 [marine-extremes](https://github.com/Radianjayjay/marine-extremes) Python 包。用 `import marine_extremes as mx` 导入，或通过 `marine-extremes-run` 运行配置。

1. **引导填写配置。** 初次使用时，先发给用户[配置页链接](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)，再带用户选择变量、检测方向和基线。根据指定文件的元数据核对单位、日历、时间范围和长度为 1 的维度（如 `zlev`）。请用户发回页面生成的 AI 提示词或 `config.yaml`。
2. **核对单位和时间。** 海温单位为 K 时，不能直接使用摄氏温标下的 `lower_bound=-1.8`。主数据和掩膜日期一致、仅时刻不同时，可用 `align_time="date"`。默认最短持续时间为 5 天（逐日数据）或 1 个月（逐月数据）。
3. **按确认的范围运行。** 试算可选。若用户选择试算，用独立配置和新输出路径，试算后再确认是否执行原配置。大网格默认使用 `working_dtype="float32"` 可将缓冲和临时盘占用减半（需要保留解码后的双精度数值时，设置 `working_dtype="float64"`）；将事件表保存为 Parquet，另用 `clim_out` 保存气候态。比较多种基线时可启用 `cache_dir`，集群作业数组可用 `--shard auto`。
4. **项目 Skill 手册。** 完整的参数、MCP 与集群流程见 [`skills/marine-extremes/SKILL.md`](skills/marine-extremes/SKILL.md)。

</details>

<a id="install"></a>

### Python 示例

使用 Python 3.11 或更高版本。安装一次即可使用 Python 接口和命令行。

```bash
python -m pip install -U "marine-extremes[io]"
```

<details>
<summary>从源码安装</summary>

上面的命令安装的是 PyPI 正式版。如需从当前源码安装，请先安装 Rust 和 maturin，再在仓库根目录运行以下命令。

```bash
maturin develop --release --extras io
```

</details>

<details>
<summary>升级现有安装</summary>

运行前可用 `mx.plan()` 或 `--dry-run [--json]` 查看执行计划。近期改动包括按需以 `float64` 解码 CF 打包数据、默认使用 `float32` 输入缓冲区（可选 `working_dtype="float64"`）、跨日界线区域选择、不同日历下的闰日处理、单位与参数校验、去趋势回放校验、`.mx_shards/` 分片完成核验、成对输出的原子回滚以及 `--locked` 构建。

升级前请阅读[迁移与兼容指南](docs/reference.zh-CN.md#v02x--v100-迁移与兼容指南)与[更新日志](CHANGELOG.md)。[基准测试](benchmarks/README.md)

</details>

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

这组数据中有一次热浪（`high`）和一次冷事件（`low`），各持续 5 天，包含起止两天。

```text
  event_type date_start   date_end  duration
0       high 2001-01-02 2001-01-06         5
1        low 2001-01-08 2001-01-12         5
```

### 运行 YAML

1. 在[配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html)中选择变量、检测方向和时间尺度。核对单位和基准期，填写输入路径和新的输出路径，下载 `config.yaml`。
2. 在能访问数据的机器上[安装软件包](#install)，进入配置文件所在目录，运行下方预检命令。相对路径以运行命令的目录为准。

```bash
marine-extremes-run config.yaml --dry-run
```

核对预计内存用量、检测范围和输出路径，确认后运行 `marine-extremes-run config.yaml`。

NetCDF 默认输出单个文件。可将 `output_layout` 设为 `input`、`yearly`、`monthly` 或 `latitude`，在检测后按输入时段、按年、按月或按纬度行分文件保存。[文件命名和跨年事件归属](docs/reference.zh-CN.md#输出格式) · [配置模板](config.yaml)

## 如何选择基线

2024 年，南海 20°N、115°E 这个格点有多少个热浪日？同样以第 90 百分位数（P90）为阈值，1982–2011 固定基线得到 **161 天**，31 年滑动基线得到 **56 天**，去趋势基线得到 **12 天**。[在线切换基线查看差异](https://radianjayjay.github.io/marine-extremes/#workbench)

<table width="100%" align="center">
  <thead>
    <tr><th width="500" align="center">研究问题</th><th width="500" align="center">建议基线</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">相对于同一段历史时期，极端事件如何变化？</td><td align="center">固定 <code>FixedBaseline</code></td></tr>
    <tr><td align="center">相对于各时期的背景气候，哪些事件异常？</td><td align="center">滑动 <code>MovingBaseline</code></td></tr>
    <tr><td align="center">去除长期趋势后，还剩哪些异常？</td><td align="center">去趋势 <code>DetrendedBaseline</code></td></tr>
    <tr><td align="center">水温或溶解氧何时越过指定的生态阈值？</td><td align="center">绝对阈值 <code>FixedThreshold</code></td></tr>
    <tr><td align="center">如何复用已有气候态和阈值文件？</td><td align="center">外部气候态 <code>ExternalClimatology</code></td></tr>
  </tbody>
</table>

[基线参数与适用条件](docs/reference.zh-CN.md#基线类型) · [跨工具兼容预设](docs/reference.zh-CN.md#跨工具兼容预设)

## 进阶示例

<details>
<summary>全球 OISST · 用 31 年滑动基线检测，查询一个格点的结果</summary>

将 1° OISST 文件放在下方代码指定的路径。确认 `sst` 的单位是 °C，`zlev` 维度的长度为 1，输出目录可写，且两个输出文件名都未被占用。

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
    working_dtype="float32",  # 默认单精度；需要无损双精度时改 "float64"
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

输出为 `0 3` 和 `2 5`。按同一天比较，高温和低氧重叠 3 天。将每天的海温与两天后的溶解氧配对，5 个高温日都对应低氧日。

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

**文档导航**：[官网](https://radianjayjay.github.io/marine-extremes/) · [配置生成器](https://radianjayjay.github.io/marine-extremes/docs/config-builder.html) · [完整参数手册](docs/reference.zh-CN.md) · [数据类型与缺测规范](docs/data-types.zh-CN.md) · [配置示例 YAML](config.yaml) · [更新日志](CHANGELOG.md) · [反馈问题](https://github.com/Radianjayjay/marine-extremes/issues) · [参与贡献](CONTRIBUTING.md)

---

## 引用方式

若你在学术论文或业务工作流中使用了 `marine-extremes`，请在引用基础方法学文献（如 Hobday et al., 2016, 2018；Jacox et al., 2020；Schlegel et al., 2021）的同时引用本软件包：

> Ren, J. (2026). *marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes* [Computer software]. [Zenodo](https://doi.org/10.5281/zenodo.24579203)

```bibtex
@software{marine_extremes,
  author    = {Ren, Jie},
  title     = {marine-extremes: Rust-accelerated detection of marine heatwaves, marine cold spells, and marine extremes},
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

[此前发布的版本](https://github.com/Radianjayjay/marine-extremes/blob/v0.2.3/LICENSE) 仍采用 MIT 许可证。
