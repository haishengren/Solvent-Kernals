# 默认物理路径与旧请求迁移

公共 `SolvationRequest` 默认使用以下求解路径：

| 模型 | 默认 | 必需输入 |
| --- | --- | --- |
| IEFPCM、COSMO、SMD 电静力 | `ContinuumCavity::HardSphere` + `ContinuumSolver::MatrixFree` | 分子/静电源、空腔及溶剂参数 |
| 3D-RISM | `RismEquation::OrnsteinZernike` | 溶质电荷/LJ 参数、溶剂位点及完整体相 susceptibility |

MatrixFree 使用与 DenseCollocation 相同的单层/双层边界方程，以重启 GMRES 求解；
默认重启 30、单系统最多 400 步、真实归一化残差容差 `1e-10`。
迭代失败会报错，没有用局部表面近似替换边界方程。
标准 OZ 使用体相响应与 Coulomb/LJ 势闭合；缺失响应数据会报错，
不会生成经验响应或改派到旧参考泛函。

## 标准 3D-RISM 请求

`solvent_parameters("water")` 只提供连续介质/SMD 溶剂描述符，不自动提供完整
物理水响应。标准 3D-RISM 也提供两个显式位点预设：
`rism_solvent_parameters("tip3p")` 和 `rism_solvent_parameters("spc")`。
它们给出与下述参考 XVV 一致的两位点电荷、密度和 LJ 参数，但不猜测体相
响应；调用方必须加载同一模型、温度和密度的 Amber XVV：

```cpp
SolventKernals::SolvationRequest request;
request.model = SolventKernals::ModelKind::RISM3D;
request.molecule = solute; // 调用方设置电荷、sigma（Å）及 epsilon（eV）
request.solvent = SolventKernals::rism_solvent_parameters("tip3p");
const auto bulk = SolventKernals::load_amber_xvv(xvv_path);
SolventKernals::apply_amber_xvv(request.solvent, bulk);
request.rism_mixing = 0.1;
request.max_iterations = 2000;
const auto result = SolventKernals::evaluate(request);
```

要运行水模型对照，请先按[参考输入说明](reference_inputs.md)下载固定版本的 TIP3P 和 SPC 文件。`tools/verify_rism_models.py` 会分别检查两个 XVV 的导入元数据，并用
同一耦合两位点参考请求比较 CPU 与 Kokkos 的数值结果。这个后端对照只证明
离散实现一致性。`tools/verify_rism_models.py` 也支持把 AmberTools
`rism3d.snglpnt` 输出作为独立物理交叉核对；当前中性 c3/KH 小体系与库的差为
`0.0358371675589158 eV`，因此尚不能写成 Amber/gmx_MMPBSA 的水合自由能精度通过。

网格大小、盒边界、长程处理及混合/DIIS 参数仍需按实际体系选择，默认参数没有保证任意体系收敛。

## 保留旧参考请求的含义

旧算例必须显式选择其物理模式：

```cpp
request.continuum_solver = SolventKernals::ContinuumSolver::SurfaceChargeApproximation;
// 或对旧 RISM stencil/custom-kernel 泛函：
request.rism_equation = SolventKernals::RismEquation::ReferenceFunctional;
```

`ReferenceFunctional` 的六邻居或自定义核、无量纲静电惩罚以及自由能与标准 OZ 不同。
`SurfaceChargeApproximation` 的局部曲率表面电荷也与耦合边界方程不同。
来源表和论文结果应记录求解器/方程，旧参考结果不能作为标准方法的数值验证。
