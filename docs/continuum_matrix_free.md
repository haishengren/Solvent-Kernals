# 矩阵自由连续介质求解

`ContinuumSolver::MatrixFree` 提供 HardSphere 和显式 SWIG 两种空腔的完整边界方程。
本页的 `1/r` 核、面积自项和下列设备状态细节默认指 `ContinuumCavity::HardSphere`；
它使用与同空腔 `DenseCollocation` 相同的点配点边界核、面积自项及局部曲率。
每次迭代直接评价 `S*x`、`B*x`、`B^T*x` 或 `M*x`，不保存稠密边界矩阵。
IEFPCM/SMD 的两个原始系统和两个伴随系统均调用同一个算子；COSMO 使用单层系统。
因此它修改存储和线性求解策略，没有用径向表面近似替换 IEFPCM 方程。

SWIG 使用固定 302 点/原子的 Gaussian/Lebedev 变换系统，保留全部零 F 点，
单层 S′ 与介电 M 一般不对称，必须使用实际转置。它也调用下面的共享 GMRES
核心；两种空腔的生产 Kokkos 路径均直接衔接原始/伴随设备解，但最终梯度状态不同。
Gaussian 公式、Jacobi 对角、signed atom CSR 以及设备驻留范围见
[SWIG 实现说明](swig_pcm.md)。

```cpp
request.continuum_solver = SolventKernals::ContinuumSolver::MatrixFree;
request.continuum_iteration.restart = 30;
request.continuum_iteration.max_iterations = 400;
request.continuum_iteration.relative_tolerance = 1e-10;
request.derivatives = SolventKernals::DerivativeLevel::Gradient;
auto result = SolventKernals::evaluate(request);
```

## HardSphere 原始及转置算子

对 `i != j`，单层核为 `1/r_ij`，双层面积加权核为
`B_ij=a_j*(r_i-r_j)·n_j/r_ij³`。转置核则为
`(B^T)_ij=-a_i*(r_i-r_j)·n_i/r_ij³`。
法线和面积一起切换到原始列，不能仅交换核的方向。
自项与 [稠密离散](continuum_boundary.md) 完全共用约定。
介电算子 `M*x=x-f*B*x/(2π)`，其转置用于 IEFPCM 伴随求解。

几何、源电势和对角预条件项在一次请求内缓存。
Kokkos 的表面几何按列连续存储为 `LayoutLeft`；矩阵向量积和源电势在所选执行空间计算。
设备矩阵向量积的输入/输出视图在各次应用之间复用；没有 `N_surface²` 的设备算子缓冲区。

## GMRES 与收敛

- 重启 GMRES 默认保留 30 个 Krylov 方向，并采用左 Jacobi 预条件。
- 串行参考使用两遍 modified Gram–Schmidt；Kokkos 执行空间采用两遍 classical Gram–Schmidt，使用 Kokkos Kernels 的 `KokkosBlas::dot` 求活动 Krylov 列的投影，再在同一内核完成向量修正。小型 Hessenberg 最小二乘问题使用 Givens 旋转。
- 小残差估计或 happy breakdown 只触发当前重启周期结束；更新解后重新计算原始 `rhs-A*x`。
- 成功要求 `||rhs-A*x||₂ <= tolerance*max(||rhs||₂,1e-14)`，没有把左预条件残差当作最终精度。
- 不收敛、非有限数值或奇异 Arnoldi 因子返回异常。不会转而分配稠密矩阵。

`SolvationResult::iterations` 是基础几何请求中所有原始及伴随系统的 Arnoldi 步数之和，
`residual` 是这些系统的最大真实归一化残差。Hessian 位移或数值梯度位移的系统没有汇入这些字段。
能量、解析梯度及梯度差分 Hessian 已接入统一接口；密度无关原子球空腔的电子密度输入可走解析梯度，密度驱动空腔和旧版未参数化 SMD 仍走数值梯度适配。

算法约定可参照 [PETSc GMRES 文档](https://petsc.org/release/manualpages/KSP/KSPGMRES/)
与 [PETSc 预条件及残差说明](https://petsc.org/main/manual/ksp/)。本库的矩阵自由 GMRES 是内部实现，
PETSc 没有加入 CPM 或运行时依赖；现有 Kokkos 等第三方依赖仍使用 CPM 固定提交。

## HardSphere 的设备状态与 E/G/φ 数据流

`src/continuum_matrix_free.cpp` 以内部 `LocalVector` 保存主机数组或设备 View。
生产 Kokkos 分支直接调用 `device_boundary_gmres_view()`：局部源电势 `V`、
单层和介电 Jacobi 对角、RHS、原始解 `y/q`、伴随解 `z/lambda` 和电势响应
均留在所选执行空间。RHS 构造、系统间衔接和能量乘积归约也在设备完成；
主机接收能量标量、范数及投影系数等小型控制量。
旧的 host RHS/solution GMRES 兼容适配器仍保留，但生产 HardSphere MatrixFree
已经不调用它，没有每个线性系统结束后回读完整局部解。

表面点与静电源在每次几何求解开始时各上传一次，随后算子、电势查询和梯度共用
这些 Views。缓存限于这次几何求解；数值 Hessian 的每次位移仍建立新求解和新几何，
不跨位移复用旧点或旧源。能量及仅查询请求不分配完整梯度状态和 atom CSR。

Kokkos 核从已有点和响应计算查询势。采用原子点电荷或自动生成的核源时，源随原子移动；调用方显式给出的辅助电荷和电子密度积分点保持固定。对每次几何，矩阵自由算子的直接点对工作量是 O(P²)，重启长度 m 固定时 Krylov 存储为 O(mP)。
