# SMD 参数来源与实现范围

## 导数实现边界（2026-10-09）

参数化且密度无关的 SMD CDS 现在通过球冠暴露弧解析积分计算面积，并结合固定
系数面积导数与 COT 系数导数得到 Cartesian 梯度；原先 CDS tessera 重建的
`1e-4 Å` 面积中心差分已被替代。默认 CDS 能量/梯度不再使用 Fibonacci 点阵
积分。数学、局部数值核对与可微性边界见 [SAS 面积实现](sasa_area.md)。

静电部分仍复用选定 PCM 离散的固定暴露点集解析梯度，在点集增删处可能不平滑。
硬球 CDS 在相切、重合或无法判定的退化几何处也不能保证唯一导数，解析梯度
请求会保守拒绝；这不是全局 C1 空腔。密度驱动 CDS 和未参数化旧 SMD 保留完整
能量差分，Hessian 继续是梯度差分参考。

本库的 SMD CDS 参数来自以下参考文件。原始 Fortran、数据库 PDF 和提取文本不随仓库分发；取得固定 Fortran 版本和官方数据库的方法见[参考输入说明](reference_inputs.md)。

- `下载的参考文献/smd/mnsol.F`（SHA256 `77afecb6d856e4de2b69291c295ecb139b325533f57696780cb2706582faac54`）：[NWChem 的 Minnesota CDS 实现](https://github.com/nwchemgit/nwchem/blob/be3ca06d848c13a75d231afc7b1392a92f0e02bf/src/solvation/mnsol.F) 中的 `SMD_CDS_AQ` 和 `SMD_CDS_NAQ` 数据表，包含水溶液原子表面张力、非水溶剂的 `n/alpha/beta` 线性系数、氢原子一阶修正，以及分子表面张力系数。
- `下载的参考文献/smd/mnsddb.pdf`：Minnesota Solvent Descriptor Database，定义并给出 `n`、Abraham `alpha/beta`、`gamma`、介电常数、芳香性和卤素性。

理论来源是 Marenich、Cramer、Truhlar 的 SMD 论文（J. Phys. Chem. B 2009,
DOI [10.1021/jp810292n](https://doi.org/10.1021/jp810292n)）。

`solvent_parameters()` 现在内置 `mnsddb.txt` 中解析出的 179 条 Minnesota 溶剂记录，并保留 water、`meoh`、`mecn`、`dcm`、`dmso`、`dmf` 和 `thf` 等常用别名。编译期表由 `tools/generate_smd_database.py` 从下载的数据库生成到 `libsolvent/src/smd_database.hpp`，运行时不依赖外部参数文件；重新生成时可以审计源文本与生成结果的对应关系。自定义溶剂需要同时设置 `smd_parameterized=true`。每条记录的 `n`、`alpha`、`beta`、`gamma`、介电常数、芳香性和卤素性均直接来自 `mnsddb.txt` 表格；`available_solvents()` 返回内置的规范名称。参数化 SMD 默认使用 `SmdRadiiMode::Intrinsic`：电静力表面采用专用 Coulomb 半径且不加 PCM 探针，CDS 表面使用独立范德华表和 `smd_probe_radius=0.4 Å`。具体来源与自定义选项见下节。默认 CDS 用交圆暴露弧解析计算扩展球并集的 solvent-accessible surface（SASA）；电静力及 CDS 辅助点表面仍使用暴露 tessera。两者都没有加入重入的 SES 表面块。SMD 能量对每个原子表面面积使用零阶原子系数，并接入 NWChem SMXCDS 中用于 SMD 的 H-C、H-O、O-C、O-N、O-O、C-C 直接修正，C-N 的平方 COT 项，N-C 的 `RTKKS^1.3` 分支和水相 N-C 三键项；COT 权重使用 SMD 的 O-C/O-O 特殊阈值以及 RKKVAL 连续平滑公式。非水溶剂额外加入：

```
CSSIGM = 0.35*gamma - 4.19*aromaticity^2 - 6.68*halogenicity^2
```

生成头文件记录的当前 `mnsddb.txt` SHA256 为 `ef199e397f70e0c320aa451bb7cac977a286ce5e4e116e1afa700e6385a8cce6`，见 [smd_database.hpp](../src/smd_database.hpp)。

重新生成表的命令为：

```bash
python3 tools/generate_smd_database.py \
  下载的参考文献/smd/mnsddb.txt libsolvent/src/smd_database.hpp
```

生成后可运行 `tools/verify_smd_database.py`，或在源文本已就位后重新配置 CPU 预设，再运行
`cmake --build --preset cpu --target libsolvent_verify_smd_database`。校验器比较源文件
SHA256、声明的 179 条记录和生成表中的名称顺序；安装后的消费者不需要携带源文本。
运行时也可以通过 `smd_database_source_sha256()` 和
`smd_database_record_count()` 读取同一份构建元数据，用于结果和性能日志追踪。
`examples/smd_crosscheck.cpp` 会把这两个字段写入交叉验证输出的首行。


所有 CDS 系数以 `cal mol^-1 A^-2` 存储，进入公共结果前先转换为 `kcal/mol`，再转换为公共能量单位 eV。`use_density_cavity=true` 可以用电子密度对 tessera 面积做平滑修正，但仍不是 Gaussian/NWChem 的原生等密度面复刻；完整显式连接关系推断仍由上层程序提供，因此当前参数表和 COT 实现保持可审计的原子表面参考路径。

如果上层量化学程序已经有键图，可以填入 `Molecule::bonds`（原子下标、键级）。此时 COT 只在显式连接的原子对上计算，N-C 的 RTKKS 邻接项也只遍历显式连接的 C 邻居；传入空键图则使用 RKKVAL 距离阈值以保持旧接口兼容。库目前不会从距离自动恢复键级；电子密度 cavity 需要上层程序填入 `electron_density` 并显式打开 `use_density_cavity`。

## 电静力空腔与 CDS 半径

参数化 SMD 的默认 `request.smd_radii_mode = SmdRadiiMode::Intrinsic` 使用两套独立半径，电静力与 CDS 不共享同一个探针扩展。`density_cavity_surface(request)` 根据模型和选项生成电静力 Fibonacci 点表面；`smd_cds_surface(request)` 提供同样保留原始原子索引的 CDS 辅助点表面和密度驱动参考入口。默认密度无关 CDS 能量/梯度直接使用 `weighted_sasa()` 的解析面积，不再通过该辅助点表面积分。

电静力半径的十个优化值来自 SMD 2009 参数，按 [NWChem `cosmo_def_radii.F`](https://github.com/nwchemgit/nwchem/blob/be3ca06d848c13a75d231afc7b1392a92f0e02bf/src/solvation/cosmo_def_radii.F) 核对：

| 原子 | Coulomb 半径 / Å |
| --- | --- |
| H | 1.20 |
| C | 1.85 |
| N | 1.89 |
| O | `1.52 + 1.80 * max(0, 0.43-alpha)` |
| F | 1.73 |
| Si | 2.47 |
| P | 2.12 |
| S | 2.49 |
| Cl | 2.38 |
| Br | 3.06 |

`alpha` 是 `solvent.smd_hbond_acidity`，必须为非负有限值。氧半径在 `alpha >= 0.43` 时为 1.52 Å，在 `alpha=0` 时为 2.294 Å。Br 使用原始 3.06 Å，没有切换到 SMD18 的 2.60 Å。这里仅复用数值参数，电静力仍通过本库的 IEFPCM 边界求解器计算；NWChem 自身使用的 COSMO/York–Karplus 电静力和表面算法不等同于本库。

CDS 范德华半径来自已下载的 [NWChem `mnsol.F` 中 `VDWRAD`](https://github.com/nwchemgit/nwchem/blob/be3ca06d848c13a75d231afc7b1392a92f0e02bf/src/solvation/mnsol.F)，使用其 Bondi/Mantina 扩展表，再加默认 0.4 Å 探针。原论文在未给定半径时建议使用 2.0 Å；本实现对 Z=1–102 使用归档 NWChem 表中明确的数值（优化十元素以外采用 Mantina 扩展，不是原论文未定义元素统一 2.0 Å 的设置），对 Z=103–118 使用 2.0 Å 回退。Z=0 不对应真实原子半径，Intrinsic 参数化 SMD 会拒绝它。半径扩展不代表这些重元素的 CDS 系数经过重新拟合。

```cpp
request.model = libsolvent::ModelKind::SMD;
request.solvent = libsolvent::solvent_parameters("water");
request.smd_radii_mode = libsolvent::SmdRadiiMode::Intrinsic;
// 参数化 SMD 的电静力半径不读取 Atom::radius 或 solvent.probe_radius。
// 公共辅助函数可以检查每种半径（单位 Å）：
const double oxygen_coulomb = libsolvent::smd_intrinsic_coulomb_radius(
    8, request.solvent.smd_hbond_acidity);
const double oxygen_cds = libsolvent::smd_vdw_radius(8);
```

显式设置 `request.smd_radii_mode = SmdRadiiMode::AtomProvided`，电静力恢复使用 `Atom::radius + solvent.probe_radius`，CDS 使用 `Atom::radius + solvent.smd_probe_radius`。未参数化的旧 SMD 也使用调用方半径。选择模式不改写原子或溶剂输入；半径只在表面生成时临时选取。连续介质示例支持 `--smd-radii intrinsic|provided` 并记录该模式。

能量、解析梯度和 Hessian 位移使用一致的半径选择。CDS 面积与张力的计算见 [SAS 面积](sasa_area.md)。启用电子密度空腔扩展时，径向搜索下限使用选中的原子半径，CDS 继续走点表面参考路径；这仍是本库的参考空腔扩展，并非原生量子化学 SMD 的完整复刻。

`tools/generate_smd_radii.py` 从归档 Fortran DATA 段提取两组数值，生成 `src/smd_radii.hpp`，记录输入 SHA256；生成表随 C++ 库编译，不需要运行时读表或链接 NWChem。第三方软件仍由 CPM 管理。重新生成命令：

```bash
python3 tools/generate_smd_radii.py \
  下载的参考文献/smd/mnsol.F \
  下载的参考文献/smd/cosmo_def_radii.F libsolvent/src/smd_radii.hpp
```
