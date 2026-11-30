# Left GMRES + Fast Diagonalization 二维批处理

左预条件批处理入口为：

```bash
./work/run_fd_left_gmres_batch_2d.sh
```

它与已经使用的右 FGMRES + FD 批次共享相同执行器，因此 45 组 `p,n`、MPI rank
映射、线程限制、日志字段、失败保留和断点续跑规则完全一致。唯一的算法差别是：

- 模式为 `left_gmres_fd`；
- 外层为普通 GMRES；
- PETSc 使用左预条件，监控预条件残差；
- `relative_true_residual` 仍由求解后重新计算的物理残差给出。

脚本默认只生成计划。正式顺序运行全部 45 组：

```bash
./work/run_fd_left_gmres_batch_2d.sh --execute
```

局部检查或补跑：

```bash
./work/run_fd_left_gmres_batch_2d.sh --execute --p "5 7" --n "256 512"
```

默认断点续跑；相同命令再次执行时，经过完整校验的成功结果标记为
`success_reused`。强制重跑所选组合使用 `--no-resume`。

默认输出目录为：

```text
work/results/fast_diagonalization_2d/fd-left-gmres-p3-p7-n4-n1024/
```

其中 `summary.tsv` 始终有全部 45 组状态，`manifest.tsv` 保存确定性命令，
`cases/` 和 `logs/` 分别保存结果与控制台日志。其余参数和字段详见
`FD_RIGHT_FGMRES_BATCH_GUIDE.md`。
