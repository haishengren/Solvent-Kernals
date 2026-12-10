# SWIG 静电空腔与 MatrixFree 路径

## 当前接口与范围

默认连续介质路径仍为 `HardSphere` 空腔和 `MatrixFree` 求解器。SWIG 需要显式选择空腔；以下请求选择新的矩阵自由路径：

```cpp
request.continuum_cavity = SolventKernals::ContinuumCavity::SWIG;
request.continuum_solver = SolventKernals::ContinuumSolver::MatrixFree;
request.parallel.backend = SolventKernals::ParallelBackend::Kokkos;
request.swig.lebedev_points = 302;
request.use_density_cavity = false;
request.use_density_isosurface = false;
```

IEFPCM、COSMO 和 SMD 支持静电能量、反作用势采样及解析一阶几何梯度；参数化 SMD 加入独立精确 SAS/COT 解析响应，未参数化旧版 SMD 保留完整能量差分梯度。Hessian 是所选梯度的中心差分参考。

Kokkos 请求在宿主初始化的执行空间中执行。`DenseCollocation` 仍仅接受显式 `ParallelBackend::Serial` 和 `Accelerator::CPU` 或 `Auto`，作为 CPU 主机 LU 参照。SWIG 不支持 `SurfaceChargeApproximation`、密度驱动空腔或其他 Lebedev 点数。

固定电子密度积分点或显式 ESP 源可作为 Gaussian 耦合的电荷输入；它们遵循现有源电荷语义。坐标差分移动原子，外部源和电子密度积分点保持固定。本路径不求电子密度的自洽响应。

SWIG 静电网格使用 `swig.lebedev_points`；旧 `surface_points_per_atom` 不决定其分辨率，仍供旧 CDS 参考面积路径使用。设固定点数 P=302 N_atoms：Dense 存储为 O(P²)，直接 LU 为 O(P³)；MatrixFree 不分配边界矩阵，每次算子应用仍直接求和 O(P²)。固定重启长度 m 时 Krylov 存储为 O(mP)。

## 固定网格与切换权重

原子 I 半径为 R_I，Lebedev 单位方向为 n_i，角权重 w_i 满足 Σw_i=4π。每个原子始终保留完整 302 个点，位置和未衰减面积为：

\[
s_i=r_I+R_I n_i,\qquad A_i^0=w_i R_I^2,\qquad
\zeta_i=\frac{4.90498088169}{R_I\sqrt{w_i}}.
\]

Gaussian 指数常数来自 [Gregersen–York 2005 表 II](https://doi.org/10.1063/1.1899146)。302 点规则使用随库分发的 IntegratorXX Lebedev 常数表（[BSD-3-Clause 许可](../src/data/IntegratorXX-LICENSE.txt)），适配时检查网格点数、单位方向、正权重和 4π 归一化。

切换壳采用 [Lange–Herbert 2010 的 SWIG 定义](https://doi.org/10.1063/1.3511297)，具体参数与 [PySCF 官方实现](https://pyscf.org/_modules/pyscf/solvent/pcm.html) 一致：

\[
R_{sw,J}=R_J\sqrt{14/302},\quad
\alpha_J=\tfrac12+t-\sqrt{t^2-1/28},\quad t=\sqrt{302/14},\quad
R_{in,J}=R_J-\alpha_J R_{sw,J}.
\]

源码用等价有理化形式计算 α，以避免大数相减。设 x_iJ=(|s_i-r_J|-R_in,J)/R_sw,J，除去其所属原子后：

\[
F_i=\prod_{J\ne I} h(x_{iJ}),\qquad A_i=A_i^0 F_i,
\]

其中 h(x)=0（x≤0）、h(x)=x³(10−15x+6x²)（0<x<1）、h(x)=1（x≥1）。原论文式 (3.19) 漏印系数 6；PySCF 官方源码标注并修正了该排印错误。h 的一、二阶导数在端点为零，所以延拓为 C² 函数。

公开 `swig_cavity_surface()` 返回 F、R、A⁰、ζ 和稀疏 ∇F 元数据。`contract_swig_exposure_gradient()` 可收缩 Σc_i∇F_i；几何生成使用前后缀乘积，包含 F=0 情况，不进行 F 或单个 h 的除法。Dense 解析梯度直接调用该收缩器；MatrixFree 按点所有权收缩同一导数元数据，Kokkos 将其编成带正负原子贡献的 CSR，并包含 Gaussian 边界算子及源势的响应。

## Gaussian 边界核和零权重体系

设 Δ=s_i−s_j、r=|Δ|、ζ_ij=ζ_iζ_j/√(ζ_i²+ζ_j²)。非对角项为：

\[
G_{ij}=\frac{\operatorname{erf}(\zeta_{ij}r)}r,\quad
\kappa_{ij}=\frac{\operatorname{erf}(\zeta_{ij}r)-2\zeta_{ij}r\exp[-(\zeta_{ij}r)^2]/\sqrt\pi}{r^3},\quad
D_{ij}=\kappa_{ij}(n_j\cdot\Delta).
\]

自积分 c_i=ζ_i√(2/π)；未变换的 S_ii=c_i/F_i，而 D_ii=−c_i/(2R_I)，D 的自积分不除以 F。源码在小 ζr 处使用解析 Taylor 展开，包含 r=0 有限极限，不使用硬距离下限。

为避免零权重对角项无限大，取物理电荷 q=F u，构造 S′=S F：S′_ii=c_i，S′_ij=G_ij F_j（i≠j），并保持 B=D A⁰ F。全固定网格体系中 F_i=0 的列只有有限自积分，物理电荷 q_i=0；没有依据小 F 阈值删除点。

矩阵自由乘法在主机和 Kokkos 执行空间都利用这一列结构。正向乘法略过严格满足 F_j=0 的非对角项；转置乘法中对应的行只需算单层自项或介电算子的单位项。若 P 个点中有 Z 个零暴露点，每次乘法要评价的非对角 Gaussian 配对从 P(P−1) 降至 (P−Z)(P−1)，无需保存配对矩阵。所有非零 F（包括切换壳中很小的正值）仍参与计算。自项、真实残差和解析梯度仍在完整固定表面上计算。

乘法只需要势核或一阶径向系数。当 t=ζ_ij r≥8 时，erfc(t)+2t exp(−t²)/√π < 1.5×10⁻²⁷，两个核的分子在双精度下均舍入为 1，因此可直接使用 1/r 或 1/r³，省去 erf/exp 而不引入距离截断。近场和重合点仍使用原 Gaussian 表达式与小参数级数；稠密 LU 保留独立的完整核作为数值参照。

IEFPCM 的 f=(ε−1)/(ε+1)，M=I−f B/(2π)，R_op=−f(I−B/(2π))。依次求解：

\[
M y=R_{op}V,\qquad S' u=y,\qquad q=F u,\qquad
E_{el}=\tfrac12 k V^T q.
\]

COSMO 求解 S′u=−V，能量只应用一次现有有限介电修正 (ε−1)/(ε+offset)。S′及 M 一般不对称，不能使用原硬球 S 的对称假设。Dense LU 提供实际转置求解；MatrixFree 按索引交换应用实际转置核，而非把正向算子当作转置。

源电荷 a 对表面点 i 的耦合为 q_a erf(ζ_i|s_i−r_a|)/|s_i−r_a|，指数为单个表面 Gaussian ζ_i。反作用势采用同一单 Gaussian 核和能量的对称响应电荷：令 z=S′^(−T)(F V)、λ=M^(−T)z，则响应系数为 ½[q+R_op^Tλ]。利用 R_op=(1−f)I−M，实际实现为 ½[q+(1−f)λ−z]；COSMO 为 ½(q−z)，利用导体体系的 z=−q 可直接简化为 q。因此采样值对应固定空腔下 dE_el/dq_source，并非只用未经伴随修正的表面电荷。

## 导数与模型区别

当前 IEFPCM/COSMO 静电梯度为解析伴随响应，完整包含 dF、dS′、dB 和 dV。能量、梯度及反作用势共享同一原始/伴随状态；IEFPCM/SMD 静电部分总计四次线性求解，COSMO 利用 z=−q 复用导体电荷。解析收缩遍历边界点对，使用线性向量与稀疏暴露导数，没有坐标索引的稠密导数张量；这说明算法工作量，尚无性能计时结论。参数化 SMD 再加入独立精确 SAS/COT 梯度。未参数化旧版 SMD 仍对完整能量做 10⁻⁴ Å 中心差分。

Hessian 对公开梯度做 2×10⁻⁴ Å 中心差分，再按公共契约对称化；它仍是数值参考。固定 ESP 源不随核坐标移动；无显式 ESP 时原子电荷或自动生成的核源前缀随所属原子移动，电子密度积分点保持固定。高斯核在零点保留有限导数，重合点双层算子的 κ(0)n 项没有被跳过。

变换体系在固定半径、线性系统非奇异的区域，当前解析实现使用以下能量微分：

\[
\frac{dE_{el}}{k/2}=(q+R_{op}^T\lambda)^T dV
 +(V\odot u)^T dF-z^T(dS')u
 +\frac f{2\pi}\lambda^T(dB)(V+y),
\]

其中 dS′ 的非对角项为 dG_ij F_j+G_ij dF_j、对角项为零，dB=dD A⁰F+D A⁰dF。实现将点对平移响应分给两点所属原子，并收缩完整暴露权重响应，包含自积分的 dB 项。COSMO 的暴露响应可简化为 −c_i u_i²，无需除以 F_i，也避免相消的点乘。

SWIG 平滑的是静电原子球离散，在固定半径且线性系统非奇异时能量具有由切换函数保证的连续导数。SMD 静电空腔仍使用其内禀 Coulomb 半径且不加 CDS 探针；其他模式使用 Atom::radius+PCM 探针。SMD CDS 保留独立的精确硬球 SAS 面积及参数含义，没有改为 SWIG 面积。总 SMD 能量因 CDS 物理相切等退化构型仍可能不具备唯一解析导数，不能把静电部分的平滑性外推到整个 CDS 模型。
