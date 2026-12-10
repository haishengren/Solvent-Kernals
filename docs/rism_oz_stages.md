# 标准 OZ 可执行阶段

`RismOzStageProgram` 将现有标准多 site OZ 生产内核暴露为可执行阶段。
Serial 的周期卷积/径向参考 DFT、Kokkos 批量 FFT 与
一次性 `solve()` 使用同一组 private operators，没有第二套闭合或自由能公式。
第三方依赖继续使用已有 CPM 固定版本；本接口没有新增依赖。

```cpp
#include <libsolvent/libsolvent.hpp>

// request.model = RISM3D; request.rism_equation = OrnsteinZernike;
// 先准备体相 susceptibility，并初始化Kokkos。
libsolvent::RismOzStageProgram program(request);
while (program.status().next_stage != libsolvent::RismOzStage::Complete)
  program.execute(program.status().next_stage);
const auto &result = program.result();
// 同一个不可变输入重新求解，保留 workspace 和 FFT plans。
program.restart();
const auto &repeated = program.run();
```

## 物理阶段与状态

| 阶段 | 实际工作 | 下一阶段 |
|---|---|---|
| Potential | 更新几何、构造溶质势/长程场、重置 mixer、初始化短程 c | Response |
| Response | 完整 χ*c：CPU 周期卷积/参考 DFT，或 pack→FFT→product→inverse FFT；含长程频谱处理 | Closure |
| Closure | 解包 h、恢复所需 tail/k0、计算未混合闭合缺陷 | Mixing 或 Finalize |
| Mixing | 实际执行 Linear/DIIS 更新；阶段返回前完成 kernel | Response |
| Finalize | 收敛判定、完整 c 恢复、热力学、反馈势、力、字段导出和可选数值 Hessian | Complete 或 Failed |

`execute()` 在每一步核对公共操作和阶段状态；`run()` 在入口核对一次初始对象/
generation/阶段，再由内部循环推进，使用后端已有的状态检查和全局缺陷归约。

`status()` 返回基准几何的迭代次数、Response 调用数、缺陷、收敛标志、generation
和下一阶段。达到迭代上限后仍执行最后一次 Mixing，随后额外执行 Response/Closure
测量最终**未混合**缺陷，iterations 不加一。收敛后允许 `run()` 返回已缓存结果；
无收敛或物理阶段失败进入终止状态 Failed，需创建新对象。错误顺序、未知阶段和
过早 result/restart 会抛异常，尚未进入物理阶段的输入错误不会把有效对象标成 Failed。

`response_path()` 返回实际 RealSpaceConvolution / RadialReferenceDFT /
BatchedFFT。FFT 的前向、乘积和逆向在一个 Response 内，避免
暴露 backend 私有布局。Hessian 继续用 `2e-4 Å`
梯度中心差分，同一 workspace/FFT plans 处理位移；公开状态不逐个显示这些内部
位移阶段。E/G/H/φ 单位分别为 eV、eV/Å、eV/Å²、eV/e，密度为 Å⁻³。

## 工作区生命周期

对象持有请求副本，包括位点、响应和几何。需要重复计算同一输入时，完成后使用 `restart()` 重置迭代状态并复用工作区。对象和 FFT 计划应在宿主关闭 Kokkos 之前销毁。
