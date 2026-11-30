# Right FGMRES + Fast Diagonalization 二维批处理

入口脚本为 `work/run_fd_right_fgmres_batch_2d.sh`。它严格顺序运行
`p={3,4,5,6,7}` 与 `n={4,8,...,1024}` 的 45 个二维矩形算例，数值执行复用
`work/run_case.sh`，不修改 FD 或 PETSc 求解器。

固定配置为：`work/input/square_2d.txt`（物理域 `[0,2] x [0,1]`）、
`k_refine`、全 Dirichlet、`right_fgmres_fd`、`derivative_greville_mass`、
`outer_rtol=1e-8`、`outer_atol=1e-12`。脚本计算真实相对残差和 L2 误差，关闭
无预条件基线、SVD 和 EPS。rank 映射为 `n<=64:1`、`128:2`、`256:7`、
`512:27`、`1024:56`。

## 运行

默认只生成计划，不启动 MPI：

```bash
./work/run_fd_right_fgmres_batch_2d.sh
```

检查 `manifest.tsv` 和终端显示的 CPU affinity 后，正式顺序运行：

```bash
./work/run_fd_right_fgmres_batch_2d.sh --execute
```

沿用项目现有 MPI launcher 的方式为：

```bash
MPIEXEC=mpirun ./work/run_fd_right_fgmres_batch_2d.sh --execute
```

OMP、OpenBLAS、MKL 和 BLIS 默认各为 1 线程，`MKL_DYNAMIC=FALSE`。脚本记录
有效值、当前 CPU affinity 和 FD 实际探测到的每 rank BLAS 线程数。如果正式运行
所需最大 rank 数超过当前 CPU set，脚本会停止；只有明确设置
`ALLOW_OVERSUBSCRIBE=1` 才允许过度订阅。

## 局部运行与断点续跑

```bash
./work/run_fd_right_fgmres_batch_2d.sh --execute --p "5 7" --n "256 512"
```

也接受逗号列表，例如 `--p 3,4 --n 8,16,32`。汇总仍包含全部 45 组；未选择
组合标为 `not_selected`，dry-run 组合标为 `planned`。

断点续跑默认开启。用相同配置再次执行即可跳过经过完整校验的成功结果，状态为
`success_reused`。只有模式、矩阵来源、实际 rank、FD 生命周期、PETSc 正收敛原因、
真实残差和 L2 字段均有效的结果才会复用。强制重跑所选组合：

```bash
./work/run_fd_right_fgmres_batch_2d.sh --execute --no-resume --p 7 --n 1024
```

使用 `RUN_ID=name` 或 `--run-id name` 建立独立实验目录，也可通过 `--run-dir`
指定完整路径。

## 输出

默认输出目录：

```text
work/results/fast_diagonalization_2d/fd-right-fgmres-p3-p7-n4-n1024/
```

- `manifest.tsv`：45 组计划、rank、线程、配置哈希和命令；
- `summary.tsv`：45 组状态及 FD/外层计时、迭代、残差和误差；
- `failures.tsv`：本次失败或超时案例；
- `cases/`：成功结果和带时间戳的失败 partial 结果；
- `logs/`：每组独立控制台日志；
- `status/`：成功配置哈希或失败退出码。

失败不会中断后续组合。批次全部尝试后，只要存在新失败，脚本最终返回非零状态；
失败不会记为成功。`outer_total_s` 定义为
`outer_setup_s + outer_solve_s`；其中 outer setup 已包含 FD setup，因而不会重复相加。
`case_total_s` 是 driver 的完整总时间。
