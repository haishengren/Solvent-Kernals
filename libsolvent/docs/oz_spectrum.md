# OZ 响应谱存储和诊断

若输入是实值径向 Fourier susceptibility，Kokkos-FFT 在每个网格频率插值并保存一个实数；任意三维实空间响应变换后一般是复数，不能丢弃虚部。直接及总相关函数的 FFT 工作数组均为复数。

设 S 为位点数、N 为每轴网格点数。径向响应谱需要 `sizeof(double) * S² * N³` 字节；实空间响应转换后的谱需要 `sizeof(Kokkos::complex<double>) * S² * N³` 字节。小网格径向直接 DFT 参考同样存储实数响应谱；稀疏直接卷积不保存谱。

`SolvationResult::rism_response_spectrum_bytes` 给出实际响应谱的字节数。它不含输入表、FFT 计划、场、混合历史或导数工作区；不能用它作为峰值内存。Hessian 请求返回基准几何而非所有位移的累计值。
