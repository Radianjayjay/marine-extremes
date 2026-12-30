# 如何选择测试

在仓库根目录运行，使用与当前源码匹配的 Rust 扩展。目录表示要验证的行为，标记表示运行范围。可组合使用，例如 `PYTHONPATH="$PWD/python" python -m pytest -q tests/baselines -m l1`。

| 范围 | 入口 | 覆盖 |
| --- | --- | --- |
| L1 快速 | `python -m pytest -q -m l1` | 小型确定性案例，覆盖科学参照、参数与主要读写路径 |
| L2 完整回归 | `python -m pytest -q -m l2` | 包含 L1、本地多进程与属性测试。另运行 `cargo test --lib --locked` 检查 Rust 内核 |
| L3 真实小窗 | `python -m pytest -q -m l3` | 仓库根目录的 `OISST_1982_2025_r360x180.nc`，缺少数据会明确跳过 |
| L4 大规模验收 | [基准说明](../benchmarks/README.md) | 单独安排全球 OISST、分片对照和资源测量，记录版本、硬件、线程、耗时与峰值内存 |

不传标记时 pytest 仍收集全部 Python 用例。新增普通用例自动进入 L2，快速案例额外标记 `l1`。真实小窗标记 `l3`，集群用例预留 `hpc`。属性测试在各自目录内用 `-m property` 选择。外部旧版样本由 `MX_LEGACY_SAMPLES_DIR` 指定，属于输出兼容性检查。

## 用例放在哪里

- `science` 用手算、独立区间算法和不导入产品计算代码的 `oracle.py` 验证科学结果。`compatibility` 核对第三方数值约定和自定义配置，记录各参照的适用范围。
- `inputs` 负责 CF 解码、区域和多文件输入。多个文件只能在同一空间网格和深度层上沿时间拼接，验证乱序、重叠、静态场和允许的坐标舍入误差。空间分块需先拼好。
- `detection` 负责事件规则、参数、精度和诊断。`baselines`、`masking`、`calendars` 分别负责基线、掩膜和日历语义。
- `planning` 检查策略选择和预算估算，`cache` 检查转置暂存、复用与失效，`sharding` 检查空间分片、合并、区域写入和续跑。
- `output` 验证保存、重开、旧格式和事件索引，`workflows` 验证公开接口、配置、命令行、MCP、网页与发布流程。
- `consistency` 在同一科学设置下比较不同计算路径。`stability` 验证故障、清理与回滚，`resources` 验证读写上限和基准记录，`real_data` 运行北极冰缘和南海多文件小窗。

每条用例按主要断言归入一个目录。数据生成与逐字段比较复用 `support`。同精度无损路径用 `assert_result_equal(..., strict=True)` 比较完整事件表、CSR 偏移、空间坐标及全部网格。仅在格式允许日期或类型转换时使用非严格模式。跨路径一致性不能替代独立科学参照。
