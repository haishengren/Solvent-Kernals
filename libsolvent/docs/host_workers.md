# 把溶剂化计算交给 CPU 或 GPU 工作进程

如果有多个分子、构型或独立的密度，把**完整请求**分给宿主已有的工作进程即可：单线程 CPU 调用 `evaluate_cpu(request)`，已初始化 Kokkos 的 CPU/GPU 进程调用 `evaluate(request)`。第二种方式适用于多核 OpenMP 以及 CUDA、HIP、SYCL 构建。不需要把宿主的 MPI rank 或 world size 填进请求。宿主可以使用 MPI、进程池或自己的通信层；SolventKernals 不会启动进程、传输数据或选择节点。

## 一个分子的 Hessian：每个工作单元只做两次梯度计算

对有 N 个原子的体系，`HessianPlan` 将 **梯度中心差分**分成 3N 列。每个进程先获取相同的分子、模型、溶剂参数（含需要的体相响应）、外部源以及位移步长。编号 `3*a + k` 表示移动第 `a` 个原子的第 `k` 个坐标（x、y、z 编号 0、1、2）。同一列的正负位移在**同一进程**计算，可避免将两种执行后端的微小差异放大为差分误差。

| C++ 调用 | 输入与输出 |
|---|---|
| `HessianPlan plan(request, step);` | 保存一份请求快照，默认步长为 0.0002 Å；`plan.size()` 是列数。单线程 CPU 工作进程在构造前选 `ParallelBackend::Serial`；Kokkos 工作进程用 `Kokkos` 或 `Auto`。 |
| `auto col = plan.evaluate_column(j);` | 返回 `col.index` 和 `col.values`（3N 个 double，eV/Å²），不分配整块 Hessian。 |
| `HessianAssembly result(plan);` | 仅收集结果的一方需要创建，分配 `(3N)²` 个 double。 |
| `result.add(j, values);` | 逐列添加，允许任意到达顺序。拒绝重复、越界、长度错误和非有限值。 |
| `auto h = result.finish();` | 收齐后对称化一次，返回行主序矩阵；`h[row * plan.size() + column]` 为对应分量。 |

宿主可在每个节点长期保留一份 plan。单次计算开始时同步物理输入，随后只传列号及列数据，不应逐列传输整个网格。若同时处理多个几何，请在宿主消息中携带任务标识：列号只在一个 plan 内有意义，两个同样大小的分子的列不可混合。由一个收集方顺序调用同一个 assembly 的 `add`；若一列失败，可将该列重新分配，不能用零列代替。

在 GPU 进程里，一次性初始化与本机编译后端匹配的 Kokkos，将 `request.parallel.accelerator` 明确设为对应的 `CUDA`、`HIP` 或 `SYCL`；要求的设备类型或编号不匹配时会报错。已有 Kokkos 环境的宿主应复用它。可在初始化后读取 `SolventKernals::parallel_capabilities()` 的 `execution_space`、`device_id` 与 `host_thread_count`，供宿主记录实际绑定。CPU 的 `Serial` 路径无需初始化；要使用多核 CPU，请使用 OpenMP 构建和宿主管理的 Kokkos。

## Python 收集来自其他进程的列

```python
import solventkernals as sk

# 在单线程 CPU worker 中，request 是宿主已准备好的本地请求。
request.parallel.backend = sk.ParallelBackend.Serial
plan = sk.HessianPlan(request)
col = plan.evaluate_column(0)
tag, payload = col.index, memoryview(col)  # 只读连续 float64；可直接交给通信层
```

协调进程使用 `out = sk.HessianAssembly(plan)`，每次收到一列便调用 `out.add(tag, received_values)`（连续原生 float64 缓冲区或 Python 列表），本地返回的列也可直接 `out.add(col)`。收齐 `len(plan)` 列后，`out.finish()` 返回按行排列的数值列表。Python 接口不要求 MPI 或 NumPy。

[可编译的 MPI 宿主示例](../../integration/host-mpi/)展示多进程分摊一份 Hessian 及其与整矩阵的数值对比。单个能量或梯度请求仍在一个工作进程内完成，此接口不把一次 PCM 线性方程求解或一次 3D-RISM FFT 跨节点拆分。固定外部电子密度点和电荷不随原子位移；需要解析 Hessian 时仍用原来的整请求接口，并检查结果中的 `hessian_source`。
