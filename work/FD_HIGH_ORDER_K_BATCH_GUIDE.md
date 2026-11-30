# 高阶 K 张量 Fast Diagonalization 批处理

左 GMRES 入口：

```bash
./work/run_fd_high_order_k_gmres_batch_2d.sh
```

右 FGMRES 入口：

```bash
./work/run_fd_high_order_k_right_fgmres_batch_2d.sh
```

该模式不构造 derivative-Greville 预条件矩阵，也不构造任何其他二维低阶矩阵。
它直接利用仿射矩形上的高阶 B-spline 张量恒等式

```text
K = (Ly/Lx) Kx (x) My + (Lx/Ly) Mx (x) Ky
```

在消去一维端点系数后求解 `Kx Ux = Mx Ux Lambda_x` 和对应的 y 方向问题，
然后通过现有分布式双-slab FD 实现 `K^{-1}`。外层为左预条件普通 GMRES，模式名为
`left_gmres_k_fd`，矩阵来源记录为 `high_order_stiffness_tensor`。
右侧入口使用模式 `right_fgmres_k_fd` 和右预条件 FGMRES；一维算子、FD setup、
MPI ranks、容差以及统计字段与左侧完全相同。

默认只生成计划；正式顺序运行 45 组：

```bash
./work/run_fd_high_order_k_gmres_batch_2d.sh --execute
```

正式运行右侧45组：

```bash
./work/run_fd_high_order_k_right_fgmres_batch_2d.sh --execute
```

局部运行和断点续跑与另外两组 FD 批次相同，例如：

```bash
./work/run_fd_high_order_k_gmres_batch_2d.sh \
  --execute --p "5 7" --n "256 512"
```

默认输出目录：

```text
work/results/fast_diagonalization_2d/fd-left-gmres-high-order-k-p3-p7-n4-n1024/
```

右侧默认输出目录为：

```text
work/results/fast_diagonalization_2d/fd-right-fgmres-high-order-k-p3-p7-n4-n1024/
```

`summary.tsv` 始终包含 45 组状态及 FD setup/apply、外层 setup/solve、迭代数、
真实相对残差、L2 误差和 PETSc 收敛原因。由于当前算例是轴对齐仿射矩形、常系数
Poisson 问题，K-FD 与独立装配的高阶 K 应在舍入误差内一致；该结论不能直接推广
到曲边几何或变系数问题。
