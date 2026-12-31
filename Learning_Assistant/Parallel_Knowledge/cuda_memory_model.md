# CUDA 内存模型（CUDA Memory Model）

## 1. 概述
CUDA 内存模型描述了 GPU 中不同类型内存的组织方式、访问速度、作用范围以及一致性语义。理解 CUDA 内存结构对于编写高性能的 GPU 程序至关重要，因为不同内存类型的访问开销可能相差数百倍。CUDA 中主要的内存类型包括：寄存器（Registers）、本地内存（Local Memory）、共享内存（Shared Memory）、全局内存（Global Memory）、常量内存（Constant Memory）和纹理内存（Texture Memory）。

---

## 2. 寄存器（Registers）
寄存器是 CUDA 中速度最快的存储资源，每个线程独占一组寄存器。

### 特点
- 访问延迟极低，为片上存储。
- 作用域为单线程。
- 编译器优先使用寄存器存储局部变量。
- 寄存器数量有限，一旦超出将产生“寄存器溢出”，导致数据放入 Local Memory，从而严重降低性能。

### 使用建议
- 避免在 kernel 中创建过大的局部变量。
- 使用简单的数据结构，避免导致编译器无法使用寄存器。

---

## 3. 本地内存（Local Memory）
Local Memory 是线程私有空间，但物理上存储在全局内存中，因此访问成本高。

### 特点
- 延迟与全局内存相同（高延迟）。
- 存放寄存器溢出的数据或编译器无法静态分配的变量。
- 线程私有，其他线程无法访问。

### 常见触发场景
- 使用大数组作为局部变量。
- 使用递归或复杂结构体。
- 动态数组长度或需要地址取值的对象。

---

## 4. 共享内存（Shared Memory）
共享内存是线程块内共享的高速片上内存，是 CUDA 性能优化的关键资源之一。

### 特点
- 延迟远低于全局内存（接近寄存器级别）。
- 所有同一 Block 内线程可访问。
- 非常适用于数据重用、并行归约、矩阵乘法等高性能计算模式。

### Bank Conflict（内存银行冲突）
共享内存被分成多个 memory bank，每个 bank 在同一周期只服务一次访问。
- 若多个线程访问同一 bank，产生冲突，导致序列化执行，性能下降。
- 可通过 padding（如 `float a[32][33]`）避免。

---

## 5. 全局内存（Global Memory）
全局内存是 GPU 中容量最大但访问延迟最高的内存。

### 特点
- 所有线程、kernel 均可访问。
- 位于 GPU DRAM 中，延迟高达数百个周期。
- 最大瓶颈来自非合并访问（non-coalesced access）。

### 内存合并（Coalesced Access）
如果一个 warp（32 个线程）对连续内存地址执行访问，可以合并为 **单次内存事务**，极大提升性能。
反之，不连续访问会产生多次内存请求，导致延迟显著放大。

### 优化建议
- 使用结构体数组（SoA）代替数组结构体（AoS）。
- 避免跨 stride 的散乱访问。
- 保证 warp 内线程访问对齐、连续的地址。

---

## 6. 常量内存（Constant Memory）
常量内存是 GPU 提供的小型、带 cache 的只读内存区域。

### 特点
- 所有线程只读访问。
- 当同一 warp 的所有线程访问同一地址时，只需一次读取（广播）。
- 容量一般较小（如 64 KB）。

### 适用场景
- 配置参数表
- 小型 lookup table
- 不会频繁更新的常量数据

---

## 7. 纹理内存（Texture Memory）
纹理内存是另一类只读内存，主要用于优化空间访问模式。

### 特点
- 针对二维/三维空间局部性优化。
- 具有独立的 cache。
- 对非规则访问模式具有良好性能，例如采样图像纹理。

### 应用场景
- 图像处理
- 查找表
- 稀疏、非对齐数据访问

---

## 8. 内存一致性与同步机制
CUDA 的内存一致性是弱一致性的，需要程序员通过同步原语确保可见性和执行顺序。

### 线程块内同步
- `__syncthreads()`：block 内所有线程的 barrier，确保共享内存一致性。

### 内存栅栏（Memory Fence）
- `__threadfence_block()`：block 范围内可见。
- `__threadfence()`：device 范围内可见。
- `__threadfence_system()`：对 CPU 也可见。

### Kernel 级同步
- kernel 启动之间天然同步。
- `cudaDeviceSynchronize()` 可强制等待所有任务完成。

---

## 9. Host 与 Device 间的内存类型

### CPU（Host）端内存
- Pageable Memory：默认内存，传输效率低。
- Pinned Memory（固定内存）：可以提供更快的 PCIe 传输速度。

### GPU（Device）端内存
- Device Memory：常规显存。
- Unified Memory（统一内存）：Host 与 Device 共享虚拟地址空间。

### 数据传输接口
- `cudaMemcpy()`、`cudaMemcpyAsync()`。
- PCIe 传输通常是 GPU 程序中的主要瓶颈之一。

---

## 10. 统一内存（Unified Memory）
统一内存由 CUDA Runtime 管理，使 CPU 和 GPU 共用一个虚拟地址空间。

### 优点
- 极大简化内存管理。
- 自动迁移数据，提高开发效率。

### 缺点
- 性能不可控，可能产生频繁 page fault。
- 在 HPC 中不如显式内存管理高效。

---

## 11. CUDA 内存层级性能排序
从最快到最慢：

1. 寄存器（Registers）
2. 共享内存（Shared Memory）
3. L1/L2 Cache
4. 全局内存（Global Memory）
5. 主机内存（Host memory）

访问延迟可能相差数百倍。

---

## 12. 内存优化总结
- 最大化寄存器利用率，避免溢出。
- 利用共享内存进行缓存与重复利用。
- 保证全局内存访问合并。
- 避免 Shared Memory bank conflict。
- 常量数据放入 Constant Memory。
- 减少 Host <-> Device 数据传输。

---

## 13. 常见误区
- 误认为 Local Memory 很快（实际上和 Global Memory 一样慢）。
- 未意识到寄存器溢出导致严重性能问题。
- 忽视 warp 的合并访问规则。
- 未对共享内存进行对齐设计导致 bank conflict。

---

## 14. 小结
CUDA 内存模型是 GPU 编程性能优化的基础。掌握各类内存的作用域、生命周期和访问代价，并根据数据访问模式选择最优内存策略，是提升 CUDA 程序性能的关键。

