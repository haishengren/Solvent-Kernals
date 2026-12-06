# 连续介质边界积分离散

默认 `ContinuumSolver::MatrixFree` 和小体系参考 `DenseCollocation` 使用同一单层及双层边界算子。
`SurfaceChargeApproximation` 是需要显式选择的局部半径参考近似。小体系稠密对照可选择：

```cpp
request.parallel.backend = libsolvent::ParallelBackend::Serial;
request.continuum_solver = libsolvent::ContinuumSolver::DenseCollocation;
request.model = libsolvent::ModelKind::IEFPCM; // 或 COSMO、SMD
auto result = libsolvent::solve(request);
```

## 算子与单位

表面块中心为 `r_i`，外法线为 `n_i`，面积为 `a_i`，其所属球的局部半径为 `R_i`。
未知量 `q_i` 是表面块的积分电荷，单位为电子电荷；不是电荷密度。
源电势 `V_i = sum_a Q_a/|r_i-r_a|` 的单位为 `e/Å`，由同一核电荷、电子密度或 ESP 源接口生成。

对非对角元素：

\[
S_{ij}=\frac{1}{|r_i-r_j|},\qquad
B_{ij}=(D A)_{ij}=a_j\frac{(r_i-r_j)\cdot n_j}{|r_i-r_j|^3}.
\]

`S` 单位为 `Å⁻¹`，`B` 无量纲。面积乘在**源列**上，法线也属于源表面块。
对角项采用同面积均匀圆盘的单层自积分及局部球面曲率：

\[
S_{ii}=2\sqrt{\pi/a_i},\qquad
B_{ii}=-\frac{a_i S_{ii}}{2R_i}.
\]

这替换了旧版 `4π/a_i` 自项，旧自项与非对角 Coulomb 核的量纲不一致。
实现位于 `src/continuum_boundary.cpp`；CPU 和 Kokkos 使用相同公式。
Kokkos 路径在执行空间中并行生成算子及电势，再返回主机矩阵供现有求解接口使用。

## IEFPCM 与 SMD 电静力项

令 `f=(ε−1)/(ε+1)`，采用如下离散方程：

\[
\left(I-\frac{f B}{2\pi}\right)S q
=-f\left(I-\frac{B}{2\pi}\right)V.
\]

实现先解 `M t = -f(V-BV/(2π))`，其中 `M=I-fB/(2π)`，再解 `S q=t`。
两个系统与直接构造 `K=M S` 的方程等价，避免显式计算 `B S` 的三重循环。
CPU 高斯消元仍需三次方时间；这种分解不等于整个求解器已达到二次方复杂度。
SMD 在同一 IEFPCM 电静力结果上加现有 CDS 项。

## COSMO

先解导体方程 `S q_conductor = -V`，再将能量乘以

\[
f_\mathrm{COSMO}=\frac{\epsilon-1}{\epsilon+x}.
\]

`SolventParameters::cosmo_dielectric_offset` 默认 `x=0.5`；设为 `0` 使用 C-PCM 的介电修正。
该修正同时用于 MatrixFree、稠密边界解及显式表面近似的能量和梯度。
原来 IEFPCM 与 COSMO 共用 `(ε−1)/ε` 修正的历史结果不能作为此次修改后的 COSMO 结果。

## 固定原子球表面的解析梯度

IEFPCM 的原始求解给出 `t=S*q`。另外解 `S^T*u=V`、`M^T*lambda=u`，
即 `lambda=K^-T*V`。`S` 的当前离散是对称的，第一次伴随求解可以直接使用 `S`。
令 `R=-f*(I-B/(2π))=(1-f)*I-M`，能量微分为：

\[
dE=\frac{k_e}{2}\left[
\left(q+(1-f)\lambda-u\right)^T dV
-u^T(dS)q
+\frac{f}{2\pi}\lambda^T(dB)(V+t)
\right].
\]

这里保留原始离散响应的非对称性，没有将 IEFPCM 的电势响应项简化为 `2*q`。
COSMO 因 `S*q=-V` 且 `S` 对称，可令 `u=-q`，省略伴随线性求解：

\[
dE_\mathrm{COSMO}=\frac{k_e f_\mathrm{COSMO}}{2}
\left[2q^T dV+q^T(dS)q\right].
\]

表面块随所属原子平移；在暴露表面块集合不变时，其面积、法线及局部半径固定，自项没有坐标导数。
非对角 Coulomb 核和法向核直接解析求导，按表面块的行、列两类贡献归并到原子。
原子电荷随原子移动，外部 `electrostatic_sources` 保持调用方输入的位置不变；
`electron_density` 与默认原子中心空腔组合时，自动生成的核源随原子移动，密度
quadrature 点保持调用方坐标，因而仍可使用解析源响应。打开
`use_density_cavity` 或 `use_density_isosurface` 后，面积/位置对密度的响应未纳入
该收缩，公开梯度会回到完整能量差分。
距离下限以内采用与夹断能量一致的导数：Coulomb 核导数为零，双层核保留其分子中的线性位移项。

`src/continuum_boundary.cpp` 同时实现 CPU 及 Kokkos 收缩，额外导数工作区只包含线性大小的点/原子数组，
不创建每个坐标的稠密导数矩阵。Kokkos 先汇总每个点的行列贡献，再按所属原子归并，避免浮点原子加法。
公开能量与梯度请求共用一次原始边界求解；Hessian 对同一梯度分派做中心差分，
但固定、互不相交的 HardSphere 原子点电荷表面近似已经改用显式二阶核收缩。
结果中的 `SolvationResult::hessian_source` 会报告实际来源。
参数化 SMD 在边界梯度上加已有 CDS 梯度；未参数化旧版 SMD 与密度驱动空腔请求保留完整能量的数值梯度。
无密度输入的单次能量+梯度请求，IEFPCM/SMD 电静力项总计四次线性求解，COSMO 一次；次数不随原子坐标数增长。
这些是路径调用数量，尚无实际速度或精度结论。

## 固定表面近似的解析 Hessian

对 `ContinuumSolver::SurfaceChargeApproximation`、`ContinuumCavity::HardSphere`
且所有扩展原子球互不相交的 IEFPCM/COSMO 原子点电荷请求，表面点位置写成
`s_i=R_{o(i)}+d_i`，其中 `d_i`、面积 `A_i` 和局部半径 `r_i` 在固定点集区间内不变。
该离散的能量可写成

\[
E_i=-\frac{k_e f A_i}{8\pi r_i}\,\Phi_i^2,
\qquad
\Phi_i=\sum_a\frac{q_a}{|s_i-R_a|}.
\]

实现直接累加
\[
H_{jk}=2C_i\left[(\partial_j\Phi_i)(\partial_k\Phi_i)
                 +\Phi_i\,\partial_{jk}^2\Phi_i\right],
\]
其中二阶 Coulomb 核为
`q*(3*u*u^T/r^5-I/r^3)`；表面拥有者与其自身点电荷的距离随整体平移保持不变，
因此该项的一阶、二阶导数为零。IEFPCM 使用 `f=(epsilon-1)/epsilon`，COSMO 使用
`f=1` 并乘以 `cosmo_dielectric_scale`。

这个公式只覆盖暴露点集不变的局部几何区间。重叠或相切原子球、DenseCollocation、
MatrixFree、外部 ESP/电子密度源及 SMD 仍安全回退到
`finite_difference_hessian_reference`；这些路径的 `hessian_source` 为
`CentralDifferenceReference`。验证程序在三个相距较远的原子上用 `3e-4 Å` 中心差分
回归解析 IEFPCM/COSMO Hessian，当前误差均低于 `1.4e-10 eV/Å²`。

连续介质性能入口可选择导数级别，例如 `--dense --model iefpcm --gradient` 或
`--dense --model cosmo --hessian`；输出记录导数级别、最大原子梯度范数和 Hessian 元素数量。
这些参数提供计算入口，不构成数值精度验证。

## 能量、求解与当前限制

公共能量为 `0.5*k_e*V^T*q`，其中 `k_e=14.3996454784255 eV Å/e²`。
COSMO 的修正只应用一次。`ε≤1` 沿用原接口的真空钳制规则。
支持 Kokkos Kernels 时优先用 GMRES；未收敛或实际相对残差检查失败时使用带主元的主机高斯消元。
主机解也检查残差，失败会返回异常。残差阈值为 `1e-8*max(||rhs||₂,1e-14)`。

- 稠密路径仅支持单进程，存储为 `O(N_surface²)`；可用 [MatrixFree](continuum_matrix_free.md) 避免存储稠密边界矩阵。
- 固定原子球表面的梯度已有解析伴随实现。参数化 SMD 的 COT 距离项及球并集 CDS 面积项均使用解析导数，面积来自可见边界弧积分。面积不依赖 Fibonacci 点数，详见 [SAS 面积](sasa_area.md)。密度无关原子球空腔的电子密度输入可复用解析伴随梯度（自动生成的核源随原子移动、quadrature 点固定）；密度驱动空腔及未参数化旧版 SMD 仍用完整能量数值梯度。固定、互不相交 HardSphere 原子点电荷表面近似的 IEFPCM/COSMO Hessian 已接入解析二阶核；其余连续介质和 SMD Hessian 仍是梯度中心差分参考。
- 表面为 Fibonacci 探针扩展原子球并集（SAS），没有 SES 的凹入探针接触面。遮蔽判定是离散的；几何变化导致表面块增删时，差分导数可能不平滑。
- 同面积自项和局部曲率并非 PySCF 的 Gaussian/SWIG 离散，不能要求逐位相同；密度加权/径向等密度表面也没有严格曲率重建。
## 来源

边界方程、源法线方向及 COSMO 修正约定参照
[PySCF 官方 PCM 实现](https://pyscf.org/_modules/pyscf/solvent/pcm.html)。
伴随微分的通用形式参照 [PySCF 官方梯度实现](https://pyscf.org/_modules/pyscf/solvent/grad/pcm.html)，上面的分解与点配点导数针对本库的离散推导。
本库使用点配点及同面积自项，自行实现上述分解；PySCF 没有加入运行时或 CPM 依赖。
