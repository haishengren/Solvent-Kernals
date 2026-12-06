# 3D-RISM 体相响应方程

`RismEquation::OrnsteinZernike` 是公共请求的默认 3D-RISM 方程，使用显式体相响应。未提供位点及完整响应时会报错，不会自动选择旧参考模式。`ReferenceFunctional` 仍可显式选择，用于六邻居/自定义核参考；两者有不同的势函数、迭代变量和自由能表达式。论文及结果表必须记录方程模式。默认迁移见 [默认物理路径](default_physics.md)。

## 位点预设与外部体相响应

`rism_solvent_parameters("tip3p")` 和 `rism_solvent_parameters("spc")`
分别提供 TIP3P 与 SPC 两位点的电荷、密度和 Lennard-Jones 参数。它们只是
溶剂分子模型，不包含 `chi(k)`；必须从匹配模型的 1D-RISM/Amber XVV 文件
导入体相响应。[外部参考输入](reference_inputs.md)给出了 298 K TIP3P 与 SPC 两个固定版本的下载命令及上游许可证。文件不随库分发。

`tools/verify_rism_models.py` 先用 `libsolvent_rism_oz_demo --describe-only`
检查两个 XVV 的站点数、温度、介电常数、压缩率和密度加权互易导入，再比较
相同耦合两站点参考请求的 CPU 与 Kokkos 能量。该脚本的后端差异只衡量离散
实现一致性；如果额外传入 `--amber-output` 和
`--external-libsolvent-output`，还会把同一固定网格的 AmberTools
`rism3d.snglpnt` 结果按 eV 换算并单独报告物理模型差异。当前归档的中性 c3/KH
案例差为 `0.0358371675589158 eV`（`11.2697888%`），所以不能把后端一致性写成
与 Amber、gmx_MMPBSA 或其他 3D-RISM 软件的物理结果一致；带电案例仍未收敛。

参考泛函中的静电惩罚系数由 `SolvationRequest::rism_reference_electrostatic_scale` 显式给出，默认值为 `0.02` 以保持历史结果。它是无量纲的参考模型参数；标准 OZ 使用 `-u/(kBT)`，不读取该字段。

## 方程与输入约定

每个位点保存无量纲直接相关函数 `c` 和总相关函数 `h`：

```
h_target = sum_source chi[target,source] * c_source
t = h - c
d = -u/(kB*T) + t
g_HNC = exp(d)
g_KH  = exp(d) (d < 0), 1+d (d >= 0)
c_new = g - 1 - t
```

闭合计算使用 `expm1(d)` 得到 `g-1`，避免接近体相时的相减损失。直接相关函数使用阻尼固定点更新；收敛依据未混合的 `max|g-1-h|`，不会因混合系数很小而误报收敛。最终状态重新计算方程缺陷；不收敛或闭合溢出返回异常。

`SolventParameters::rism_bulk_susceptibility` 必须包含完整响应，包括分子内 delta/shell 项，布局为 `[target][source][z][y][x]`，长度 `S*S*N³`。数组存的是**积分权重**：平滑响应乘过 `grid_spacing³`，单个单位 delta 在原点的权重为 1。它直接作用于 `c`，没有额外的 bulk 密度除法。输入坐标原点为数组 `(0,0,0)`，位移周期包装；目标网格位于以原点为中心的立方盒内。

完整响应和径向响应必须满足密度加权互易关系：

```
rho_target * chi[target,source](r)
    = rho_source * chi[source,target](-r)
```

入口检查有限值、尺寸、正温度和正混合系数；完整/径向响应还检查互易关系。响应核不能与旧参考模式的核同时给出。真实溶剂响应应来自同温度、同位点模型的 1D-RISM/DRISM 或外部数据库。当前没有内置的物理水响应或 1D-RISM 求解器；中性溶剂可通过下述 Amber `.xvv` 导入器提供体相响应。文本加载器 `load_rism_bulk_susceptibility()` 接受空白分隔数值及 `#` 注释，并严格检查数量；实际求解网格每轴至少四点。

## 径向频域响应与 Amber XVV

`SolventParameters::rism_radial_susceptibility` 是完整实空间权重的替代输入，两种输入只能选择一种。它保存均匀波数表：`sample_count=K`、`wave_number_spacing=dk`（Å⁻¹）、`values[target][source][sample]`，采样从 `k=0` 开始。数值为直接映射 `c_hat` 到 `h_hat` 的无量纲 Fourier 响应，**不再乘体积、密度或位点重数**。

在 Cartesian FFT 点上计算 `|k| = 2*pi/(N*spacing) * sqrt(mx²+my²+mz²)`，其中各频率指标按周期折叠，再对径向表线性插值。表格必须覆盖盒内所有波数，包含三维角点；不足时入口报错。仅允许覆盖判断的浮点舍入误差，不对缺失高频数据外推或置零。径向表仍需满足密度加权互易关系。CPU 小网格参考使用分轴直接 DFT，每次响应约 `O(S*N⁴ + S²*N³)`，缓存 Cartesian 响应；Kokkos-FFT 上传 `S²*K` 径向采样表，在执行空间内构造并缓存插值谱。每个频率点的波数、样本索引和插值系数由全部位点对复用。CPU 参考和设备构造使用同一频率坐标公式。

`load_amber_xvv(path)` 支持 Amber XVV `V0001.000` 和 `V0001.001`，返回体相温度、介电常数、位点、重数、物种分组及径向响应。`apply_amber_xvv(solvent, data)` 应用这些数据，并清除旧 RISM 响应。单位转换约定：

| XVV 字段 | 库内约定 |
| --- | --- |
| `THERMO` 第 1、2、3、4、5、6 项 | 温度 K、介电常数、逆 Debye 长度 Å⁻¹、压缩率 Å³、1D 径向步长 Å、电荷展宽长度 Å |
| `POINTERS` 的 NR、NV、NSP | 径向采样数、约化位点数、分子物种数 |
| `RHOV` | 已含位点重数的位点密度 Å⁻³，直接保存 |
| `QV` | `sqrt(kBT*Å)` → 元电荷，乘 `sqrt(kBT / ke)` |
| `EPSV` | `kBT` → eV，乘 `kBT` |
| `RMIN2V` | `Rmin/2` Å → sigma Å，乘 `2 / 2^(1/6)` |
| `QSPV` | 每个位点对应的母体分子电荷，`sqrt(kBT*Å)` → 元电荷 |
| `XVV(k, source, target)` | 内存顺序直接对应 `[target][source][sample]` |

`THERMO` 的压缩率和展宽分别按 Amber 的 Å³、Å 保存。`BACKGROUND_CORRECTION`、`DELHV0` 和 `DELHV0_DT` 是按位点保存的 XVV 内部 `k=0` 修正数组；解析器不对它们做能量单位换算，也不把它们合并成总能量。

如果需要使用 Amber 的有限盒 `k=0` 修正，必须显式设置：

```cpp
request.rism_apply_xvv_k0_correction = true;
```

启用后，优先使用 `BACKGROUND_CORRECTION`；没有该数组时，如果 XVV 提供 `DELHV0`、`QSPV` 且逆 Debye 长度为正，则采用 Amber 的
`(DELHV0 - QSPV * 4*pi/(epsilon*kappa^2)) * Qsolute/Vbox` 形式。修正以均匀的实空间 `h` 项加入闭合、密度和梯度路径；自由能同时使用 Amber 的 `hk0=1+huvk0/2` 直接相关项。没有对应 XVV 数组时显式开关不会生成经验修正。

`dk = pi/(NR*DR)`，第一个样本为 k=0。电荷/LJ 单位转换使用库的 `kB=8.617333262145e-5 eV/K` 和 `ke=14.3996454784255 eV Å`；历史 Amber 版本中舍入常数产生的小差别应在跨软件对照中记录。XVV 自带分子内响应及源位点密度，不再另加 delta 或密度。

解析器遵循固定宽度字段，支持单个重复 `A/I/E/D/F` 编辑描述符和可选 `P` 缩放，处理 `D` 指数及省略 `E` 的三位指数。复合格式、旧 `V0000.001`、缺失必需字段、尺寸/有限值错误明确报错。各分子物种的 `RHOV/MTV` 必须一致。

仅 Amber 导入的成对密度加权响应采用混合容差。令每个样本的
`left=rho_target*chi_target,source`、`right=rho_source*chi_source,target`，
`pair_peak=max(1e-14 Å^-3, max_k(|left|,|right|))`，要求
`|left-right| <= 1e-7*pair_peak + 5e-7*max(1e-14 Å^-3,|left|,|right|)`。
接受后以共同加权平均投影到互易矩阵，超过此界的输入报错；核心 OZ 入口的
`1e-10` 逐样本互易检查保持不变。

峰值尺度绝对项处理等价位点归并的微小几何/数值差，避免在谱零点以相对误差放大。
[Amber 的 calcXvv](https://github.com/Amber-MD/AmberClassic/blob/main/src/rism/rism1d_closure_c.F90)
由分子内 W 与源位点密度加权的 H 构造响应，
[W 的等价位点构造](https://github.com/Amber-MD/AmberClassic/blob/main/src/rism/rism1d_potential_c.F90)
依赖输入坐标。本库没有复制该求解实现。固定 TIP3P 文件的两条 O-H 距相差
`1.42447e-9 Å`；只读数据分析得到原始加权互易误差最大 `5.26828e-11 Å^-3`，
这一差异可由两条距离的 sinc 响应差解释到 `1.42e-17 Å^-3`。该分析定位输入精度，
不替代 OZ 求解的数值验证。

`AmberXvvData::reciprocity_max_absolute_error` 保存投影前最大加权差，单位 Å⁻³；
`reciprocity_max_relative_correction` 保存 `0.5*|left-right|/pair_peak` 的最大值，
为无量纲峰值尺度修正量。OZ 示例分别输出
`xvv-reciprocity-max-absolute-error-A-3` 和 `xvv-reciprocity-max-relative-correction`，
使导入修正可审计，原 XVV 文件及其固定摘要保持不变。

XVV 的离子元数据也会被保留：`apply_amber_xvv()` 将 `THERMO` 中的逆 Debye 长度、压缩率和电荷展宽长度分别写入 `SolventParameters::rism_inverse_debye_length`、`rism_compressibility` 和 `rism_charge_smearing`，并保留带电位点。调用方仍需把确认后的展宽长度显式写入 `SolvationRequest::rism_charge_smearing`，以选择求解器采用的长程正则化。`BACKGROUND_CORRECTION`、`DELHV0` 以及存在时的 `DELHV0_DT` 按位点解析并原样保留在 `SolventParameters` 中；设置 `rism_apply_xvv_k0_correction` 后，这些数据按 Amber 的 `k=0` 规则进入有限盒闭合、自由能、密度和梯度。未设置该开关时它们只作为输入元数据，不会改变旧的数值路径。带电 XVV 必须显式选择 `RismLongRangeTreatment::IonicSolvent`；未选择时入口拒绝请求，避免把有屏蔽的体相响应当成中性周期卷积。中性文件可选择 `NeutralSolvent`，默认 `Disabled` 保持原有有限周期盒路径。本接口不等同于完整 Amber 非周期/离子计算。溶质的电荷和 LJ 参数仍由调用方提供。

### Coulomb 长程渐近分离

离子 Gaussian-screened Yukawa 实空间尾项现在共用稳定 erfcx 形式，避免直接
计算 `exp((κ*η/2)^2)*erfc(...)` 产生 Inf×0；宽 Gaussian 不再按 `κ*r>=40`
一律截断。大参数 erfcx 使用 [NIST DLMF 7.12.1](https://dlmf.nist.gov/7.12.E1)
渐近级数，接近参数的差使用代数递推降低相消。频域 Gaussian 采用
`exp(-(η*|k|/2)^2)`，避免在零频由 η² 溢出产生 NaN。
CPU 完整 c 响应分支跳过不会消费的 h_lr，减少 `8*S*N³` 字节数组及额外源点求和。
上述调整已通过主机配置编译，数值精度、极端参数及 GPU 执行尚未验证。

`RismLongRangeTreatment::NeutralSolvent` 和 `IonicSolvent` 为标准 OZ 增加 CPU 串行参考分支。它按高斯电荷展宽长度 `request.rism_charge_smearing`（Å）构造解析的 `c^(lr)` 尾项。为保持 OZ 方程 `h=χ*c` 的物理闭合，求解器先从闭合得到的 `c` 中扣除 `c^(lr)`，然后在响应卷积前把同一尾项加回；离子模式还会在频域卷积结果中扣除屏蔽的 `h^(lr)`，逆变换后再加回其实空间解析值。非中性设备回退直接在实空间使用完整 `c`，不重复添加 `h^(lr)`。最终导出的 `c`、`h` 包含完整相关函数。典型设置为：

```cpp
request.rism_long_range_treatment =
    libsolvent::RismLongRangeTreatment::IonicSolvent;
request.rism_charge_smearing = 1.0; // Å
```

该分支对应 [3D-RISM 长程修正的实空间/频域分离公式](https://deepblue.lib.umich.edu/bitstream/handle/2027/42/172852/jcc26889_am.pdf?sequence=2) 以及 [小分子水合能的 3D-RISM 长程处理说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC5118872/)。CPU 参考路径直接采样实空间解析尾项；中性体系的 Kokkos 路径可构造频域尾项并使用逆 FFT；非中性体系改用实空间渐近核。结果的 `rism_long_range_path` 区分 disabled、reciprocal-fft 和 real-space-asymptotic。

格式与约定核对自官方源码：[XVV 写出](https://github.com/Amber-MD/AmberClassic/blob/main/src/rism/rism1d_driver.F90)、[XVV 读入与波数](https://github.com/Amber-MD/AmberClassic/blob/main/src/rism/rism3d_solvent_c.F90)、[k=0 修正](https://github.com/Amber-MD/AmberClassic/blob/main/src/rism/rism3d_c.F90)、[体相响应构造](https://github.com/Amber-MD/AmberClassic/blob/main/src/rism/rism1d_closure_c.F90)、[位点重数与密度](https://github.com/Amber-MD/AmberClassic/blob/main/src/rism/rism1d_potential_c.F90)。仅用于查阅格式与单位，没有复制或链接 Amber 求解源码，没有新增第三方依赖。

## 相互作用和导数

势函数 `u` 使用 eV，包含溶质静电源与位点电荷的 Coulomb 势，以及原子和位点的 12–6 Lennard–Jones 势。
`Atom::rism_lj_sigma` / `RismSite::lj_sigma` 使用 Å，epsilon 使用 eV；采用 Lorentz 算术 sigma、Berthelot 几何 epsilon 混合。零 epsilon 关闭对应 LJ 相互作用。参数需要由调用方按选用的力场提供，库不会从连续介质空腔半径推测 LJ 参数。

`rism_minimum_distance` 默认 `0.1 Å`，显式规定距离下限：下限内势函数保持常数，坐标导数为零。该数值正则化仍有边界导数不连续问题，需要扫描网格与距离下限。辅助 ESP 和电子密度积分点保持固定，原子点电荷或电子密度输入对应的核电荷随原子移动；LJ 中心也随原子移动。

自由能使用与闭合一致的离散泛函：

```
mu_HNC = kB*T * sum_site rho_site * integral(0.5*h*h - c - 0.5*h*c)
mu_KH  = kB*T * sum_site rho_site * integral(0.5*h*h*Theta(-h) - c - 0.5*h*c)
gradient_atom = sum_site integral(rho_site*g_site * d(u_site)/d(R_atom))
```

启用 XVV `k=0` 修正时，Amber 的有限盒泛函在上述每个位点积分中再加入
`-0.5*huvk0*c`；`h` 已包含同一个均匀 `huvk0` 项。

该有限盒修正依赖溶质总电荷。令 `b_site=huvk0_site=B_site*Q_solute`，在固定
体相响应、网格和展宽参数下，对收敛的互易 OZ 与 KH/HNC 闭合微分得到：

```
d(mu) = sum_site integral(rho_site*g_site*d(u_site))
        - kB*T * sum_site integral(rho_site*c_total_site*d(b_site))
phi(query) = phi_Coulomb(query)
             - kB*T * sum_site integral(rho_site*c_total_site*B_site)
```

因此 `reaction_potential` 含有一个对所有 query 相同的有限盒常量。这个常量同时
包括 `h` 的隐式变化，不能只对显式 `-0.5*b*c` 项微分而少取一半。`B_site` 的单位
为每元电荷的相关函数变化，按 XVV 原生电荷转换与盒体积计算；`Q_solute=0` 时仍有
定义，不能用 `b/Q_solute` 求它。固定盒、固定电荷的坐标位移满足
`d(b)/d(R_atom)=0`，故上述原子梯度无需增加该常量项。没有启用修正或没有有效
XVV 修正系数时，这一项为零。这是当前有限盒泛函的导数，不代表完整无限域
3D-RISM 的电势或压力修正。

互易响应及收敛闭合下使用上述溶剂力梯度；Hessian 中心差分该梯度，固定外部体相响应。返回的能量为 eV、梯度为 eV/Å、Hessian 为 eV/Å²。`SolvationResult` 返回 site-major `rism_direct_correlation`、`rism_total_correlation` 和 `solvent_density=rho*g`。输出、力和反应势统一使用闭合映射的正密度：令 `A=-u/(kT)+h-c_total`，HNC 或 `A<0` 时直接计算 `g=exp(A)`，KH 的 `A>=0` 分支计算 `g=1+A`。收敛时该值在闭合误差范围内等于 `1+h`；直接计算指数避免硬排斥格点将极小的 `1+h` 残差乘以巨大势导数而产生伪力。`c_total` 已包含恢复的长程项，`h` 已包含启用的 k=0 修正，不重复加入二者。仍拒绝未收敛解、非有限密度以及明显低于 `h=-1` 的相关函数。该密度约定与 [Amber KH/HNC 闭合入口](https://github.com/Amber-MD/AmberClassic/blob/main/src/rism/rism3d_closure_c.F90) 中由闭合构造 `guv` 后用于溶剂力的流程一致。

## 数值执行

Kokkos-FFT 对各位点的场作批量变换，在每个波矢上应用 susceptibility 矩阵，再作逆变换得到实空间响应。Kokkos 执行势场、闭合、混合和热力学归约。小网格直接 DFT 或周期卷积作为同离散的参考。网格大小与位置见 [网格准备](rism_grid.md)，仅开启 DIIS 时需要 [残差历史](oz_diis.md)。
