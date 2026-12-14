# Assembly implementations

当前主线实现是 `DerivativeGrevilleStiffness.cpp` 的导数空间刚度近似和
`GrevilleMassPreconditioner.cpp` 的原始标量质量近似。两者都使用 consistent
Greville mass，但作用空间不同。`TruncatedCholeskyTensor.cpp` 为待定历史分支。

## 当前功能说明

### 导数空间 Greville 刚度预条件器（当前核心）

1. **核心算法**：先以精确差分算子把次数 \(p\) 的高阶系数映射到降一次的导数
   空间，再在各导数空间用 Greville 配置矩阵和低阶一致质量阵近似精确 B-spline
   质量阵。实现按 \(B_x=T_xD_xR\)、\(B_y=T_yD_yR\) 形成
   \(P_K=(L_y/L_x)B_x^TM_{g,x}B_x+(L_x/L_y)B_y^TM_{g,y}B_y\)。
2. **源代码文件**：公开接口在
   `include/Assembly/DerivativeGrevilleStiffness.hpp`，实现位于
   `src/Assembly/DerivativeGrevilleStiffness.cpp`；B-spline 值和导数来自
   `src/Element/BSplineBasis1D.cpp`，高阶参考 \(K\) 的独立装配由
   `src/Assembly/GlobalAssembly.cpp` 提供。
3. **数学原理**：使用精确恒等式
   \(K=R^TD_x^TW_xD_xR+R^TD_y^TW_yD_yR\)，再分别作
   \(W_x\approx T_x^TM_{g,x}T_x\)、
   \(W_y\approx T_y^TM_{g,y}T_y\)。两个质量块属于
   \((p-1,p)\oplus(p,p-1)\)，不是普通 \((p,p)\) 标量质量阵；只限制原始解空间的
   Dirichlet 列，导数空间行和 Greville 顶点全部保留。

### 原始标量 Greville 质量预条件器（当前核心）

1. **核心算法**：在原始次数 \(p\) 空间构造 \(T_{ji}=N_i^p(g_j)\) 与 P1 consistent
   mass \(M_g\)，形成一维 \(P_d=T_d^TM_{g,d}T_d\)，二维使用
   \(P_M=P_y\otimes P_x\)。
2. **源代码文件**：接口位于
   `include/Assembly/GrevilleMassPreconditioner.hpp`，实现位于
   `src/Assembly/GrevilleMassPreconditioner.cpp`；精确一维 B-spline 质量积分复用
   `BandedMassCholesky1D.cpp` 的稀疏质量构件。
3. **数学原理**：研究
   \(M\approx T_{(p,p)}^TM_g^{(p,p)}T_{(p,p)}\)。这里没有 \(D_x,D_y\)，空间为
   原始 \((p,p)\)，不能与刚度分解内部的混合导数质量块合并解释；实现不使用
   row-sum lumping。

### 一维周期标量质量基础（支撑能力）

1. **核心算法**：在每个物理 knot span 上直接评价并积分折叠后的周期基函数，形成
   \(M_{jk}=\int_a^b\Phi_j\Phi_k\,dx\)，不在生产路径中物化 \((E+p)\times(E+p)\)
   扩展质量阵。周期基函数配置矩阵 \(T_{ji}=\Phi_i(g_j)\) 与包含首尾闭合单元的
   P1 consistent mass \(M_g\) 形成 \(P_M^{\mathrm{per}}=T^TM_gT\)。项目只保留该
   直接组装路径。
2. **源代码文件**：接口位于
   `include/Assembly/PeriodicGrevilleMassPreconditioner.hpp`，实现位于
   `src/Assembly/PeriodicGrevilleMassPreconditioner.cpp`；周期基函数与 Greville 点来自
   `Element/PeriodicBSplineBasis1D`。
3. **适用边界**：当前只覆盖一维最大连续、简单周期 knot 和 \(E>p\)。输出使用一般
   稀疏行存储以保留角点耦合，可供后续 Kronecker 张量积；尚无高维周期刚度、Patch
   拓扑、PETSc 求解或谱批处理集成。

### 其他装配路线的状态

- `GlobalAssembly.cpp` 的高阶 \(K/M/F\) 与传统 Q1 LOR 是独立参考装配路径；
- `TruncatedCholeskyTensor.cpp` 是保留的待定历史分支，不是当前默认研究算法；
- 原始空间 \(T_p^TK_gT_p\) 刚度替代与 row-sum lumping 属于废案，不能重新包装为
  当前预条件器。

| 文件 | 当前实现 | 调用关系 |
|---|---|---|
| `LexicographicOrdering.cpp` | 构造 strides 和总尺寸，检查 shape/overflow，完成正逆索引映射 | 被 DirichletBC、IEN/refinement 辅助逻辑及 Solver 实验编排使用 |
| `DirichletBC.cpp` | 验证每个边界 multi-index，按边界转换 global indices，用布尔 mask 去重并排序完整约束集合 | 输出交给 Mesh 的 `ID`；不读取整个 Patch |
| `LocalAssembly.cpp` | 实现三个单项内核和共享 Gauss 数据的 stiffness+load、mass+load、stiffness+mass+load 融合内核 | 每个入口只分配被请求的局部对象，并统计 det-Jac 极值 |
| `GrevilleMassPreconditioner.cpp` | 在一维开节点向量上组装 `M_s`、Greville P1 `M_g`、`T_ji=N_i(g_j)` 和 `T^T M_g T`；以稀疏 Kronecker product 推广到张量网格 | B-spline 值与精确质量积分复用现有 Basis/BandedMass 实现，不含 row-sum lumping |
| `PeriodicGrevilleMassPreconditioner.cpp` | 以 \(p+1\) 点 Gauss 规则逐物理 span 直接积分周期 `M`，组装首尾闭合的 `M_g`、周期 `T` 和 `T^T M_g T` | 复用预计算的扩展 Basis Gauss 表，积分时直接把局部索引写入连续循环带存储；均匀情形不删除端点自由度，也不物化扩展质量阵 |
| `DerivativeGrevilleStiffness.cpp` | 组装精确 \(D,R\)、导数空间 \(T\)、P1/Q1 consistent \(M_g\)、\(B=TD R\)、\(P_K\) 和独立高阶 \(K\) | 二维严格使用 \((p-1,p)\) 与 \((p,p-1)\) 两套混合空间，只限制原始解空间边界列 |
| `TruncatedCholeskyTensor.cpp` | 待定历史分支的 2D/3D tensor 组装、边界保护和内存预检 | 不属于当前 \(T\) 映射预条件器定义 |
| `GlobalAssembly.cpp` | 从张量支撑精确计算逐行 `d_nnz/o_nnz` 并创建 MPIAIJ；遍历最小 assembly halo，在界面单元只积分并 scatter owned test rows；融合入口复用 Element/ID row；记录 PETSc 存储统计；支持非零 Dirichlet 的局部 `-K_fc g_c` 消元；实现显式调用的 SLEPc 条件数 | 高阶路径复用一个 `BSplineElement` 工作区，LOR 路径使用共享 Q1 表；owned-row 积分与 scatter 消除 off-process row stash；并行谱分析的精确 LOR 逆使用 MUMPS |

GlobalAssembly 只组装自由 ID 对应的约化系统。普通 source-load 入口保持通用；制造解
路径额外接收完整 Dirichlet 系数，并在局部 scatter 前对自由行执行
`F_f -= K_fc g_c`。stiffness、mass 与 load 的入口完全独立，不会伴随构造未请求的
对象；需要多个项时，融合入口仍让各 PETSc 结果保持独立所有权。
