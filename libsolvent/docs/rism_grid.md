# OZ 网格中心与计算域准备

开题报告要求根据溶质尺寸和给定步长确定 3D-RISM 计算域。标准 `RismEquation::OrnsteinZernike` 现在使用可配置的固定立方网格，并提供显式准备接口；CPU 参考与 Kokkos FFT 的势、核梯度、反应势采样共享此坐标约定。

## 坐标与输出

`SolvationRequest::rism_grid_center` 是物理网格中心，单位 Å，默认 `(0,0,0)`。令有效维度 `N=max(4,grid_points)`，展平顺序保持 `[site][z][y][x]`，每个样本位置为：

```
r(x,y,z) = rism_grid_center + ((x,y,z) - (N-1)/2) * grid_spacing
```

`rism_grid_domain(request)` 返回 `RismGridDomain`，包括维度、步长、中心、第一个/最后一个样本的位置。样本为单元中心；外层单元面比首末样本再向外半个步长。FFT 周期长度为 `N*spacing`，首末样本距离为 `(N-1)*spacing`，两者不要混用。

`SolvationResult::grid_center` 与已有 `global_grid_points`、`grid_z_begin`、`grid_z_extent` 一起标识返回密度/相关函数的物理位置。旧 `ReferenceFunctional` 当前只接受零中心；非零中心会报错，不会被静默忽略。

## 从溶质准备立方域

```cpp
request.model = libsolvent::ModelKind::RISM3D;
request.rism_equation = libsolvent::RismEquation::OrnsteinZernike;
// 调用方先设置 molecule、静电源和 grid_spacing；padding_angstrom 由调用方给定。
auto domain = libsolvent::configure_rism_grid(request, padding_angstrom);
// request.grid_points 与 request.rism_grid_center 已更新，其他输入保持原值。
// 提供完整径向响应/位点数据后，再调用 solve(request)。
```

接口执行如下准备：

1. 包围所有原子位置和所有非零积分电荷源。原子位置始终纳入，因为辅助 ESP 覆盖静电源后原子仍是 LJ 中心。电子密度输入按现有优先级转换为核及电子积分电荷；零电荷辅助点不扩大域。若没有原子或非零电荷源，无法推断域，明确报错。
2. 对各轴包围盒取中点，以最长轴跨度加上两侧正的 `padding` 确定立方边长。padding 从几何/电荷中心起算，不包含自动推断的范德华表面或 LJ 截断半径。
3. 按给定 spacing 向上取所需样本数，并满足 `minimum_points`（默认 4）。进一步向上选择最小的 `2^a*3^b*5^c` 维度。枚举带乘法溢出上界，不逐个扫描巨大整数区间；保留请求步长。
4. 对取整后的首末样本检查实际覆盖范围；若移位中点的浮点舍入使留白不足，继续扩大至下一个支持维度。检查立方索引、位点对谱的可寻址范围、有限坐标、正且可表示的单元体积，以及边界处步长能否区分相邻坐标。成功后才修改请求。

2/3/5 因子政策用于避免大质数 FFT 维度；[FFTW 文档](https://www.fftw.org/fftw3_doc/Real_002ddata-DFTs.html) 说明小质数因数组合有专用高效实现。本库未测量所有 Kokkos FFT 后端的最优尺寸，不能据此宣称该尺寸在 CUDA/HIP/SYCL 上最快。

准备阶段只扫描几何/静电源并处理常量级元数据，不复制完整请求或分配三维网格。它不检查目标节点可用内存，也不保证 padding 已达到物理收敛；最终的 `N^3`、`S^2*N^3` 响应谱和 DIIS 历史仍可能占用大量内存。当前只支持立方域，细长溶质尚未采用矩形网格降低存储。

已提供的三维 `rism_bulk_susceptibility` 依赖 N 和 spacing，不能自动重采样：该输入非空时自动准备明确报错。可先准备域再生成三维核，或使用径向 `rism_radial_susceptibility`/Amber XVV。径向数据随后按实际 FFT 波数插值；完整波数覆盖及互易性仍由 `solve()` 检查。

## 导数及使用时机

准备是求解前的显式操作；`solve()` 不随迭代自动重新选择域。核梯度、Hessian 位移和溶剂反馈都保持网格尺寸、中心及步长固定。Hessian 不对“包围盒中点”或“向上取 FFT 维度”的分段选择规则求导。在外部几何优化中，需要改变域时由上层程序重新准备并评估网格/留白收敛。

平移整个体系时，若希望保留相同相对网格，应一起平移原子、显式 ESP/电子积分源、查询位置及网格中心。只移动原子时，固定辅助电荷/电子密度点仍保持其原物理位置。
