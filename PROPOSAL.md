# moonbit-gp 项目申报书

## 基本信息
- 项目名称：moonbit-gp：MoonBit 高斯过程回归与贝叶斯优化基础库（模块名 `moonport/gp`）
- 参赛者：moonport
- 联系方式：moonport@users.noreply.github.com
- GitHub 仓库链接：https://github.com/moonport/moonbit-gp（包含 11 个可追溯的有效 commits）
- 项目方向：MoonBit 科学计算基础库 / 概率代理模型与贝叶斯优化基础设施
- 是否为移植项目：是（参考 `scikit-learn` 的 `sklearn.gaussian_process` 洁净室独立实现）

## 项目简介
`moonbit-gp` 以纯 MoonBit 洁净室实现高斯过程回归（GPR）与贝叶斯优化（BO）核心算法，零第三方运行时依赖，在 `js`、`wasm-gc`、`native` 三后端位级一致运行。项目面向需要不确定性量化回归、代理建模与低预算黑盒优化的 MoonBit/Web/CLI 开发者，提供可组合核函数代数（含精确解析梯度）、Cholesky 边际似然优化、闭式 LOOCV、多种 BO 采集函数、严格多编码与单位归一化解析、独立数值审计证书及离线 SVG/HTML5 诊断报告。

## 通用性说明
- 本项目沉淀了概率代理建模与数值优化的通用底层原语（可组合核函数 AST、带自适应 jitter 的 Cholesky 求解与 Jacobi 特征值校验、投影 L-BFGS-B 优化器 `minimize_lbfgs_box`、无下溢 `log_h_ei`、闭式 `gpr_loocv` 与批量 `q-EI` 框架），可广泛复用于实验设计、传感器标定、季节时间序列分解、仿真代理模型及自动调参等跨领域下游库与 Web/CLI 工具。
- 生态查重说明：截至 2026-12-29 检索 `mooncakes.io` 全量 5,021 个包及 GitHub（`language:MoonBit`），未发现提供可组合核解析梯度、Cholesky LML 优化与 BO 采集函数的通用 GPR/BO 库。相邻包差异如下：`AgNHor/pykrige@0.2.0` 专注 2D/3D 地质统计变异函数 Kriging，不提供可组合 GP 核代数、解析 LML 梯度及 BO 采集引擎；`moonbitstack/moonopt@0.2.4` 与 `IvanAXu/BlackBoxOptimization@0.1.8` 为通用优化或元启发式求解器，不含 GP 概率代理模型与 `EI`/`LogEI`/`UCB`/`PI` 采集函数。

## 预期使用场景
1. **浏览器端 Wasm-GC 代理建模与实验设计**：研发人员在前端导入 CSV/JSON 实验数据（支持 UTF-16 BOM 与物理单位换算），通过 `wasm-gc` 直接运行 `parse_gp_bytes`、`gpr_fit`、`gpr_predict` 与 `bo_suggest_batch`，本地绘制 95% 置信带并生成并行实验建议，无需 Python 后端。
2. **CLI 批处理与 CI 自动化数值审计门禁**：工程团队在流水线调用 `tools/gp.cjs` 的 `fit`/`loocv`/`audit`/`diff`/`render-html` 命令，自动核验 Cholesky 重构误差、解析梯度、LOOCV 一致性及单位/编码等价性，并以确定性退出码（`0`/`2`/`3`）驱动 CI 门禁。
3. **作为上游基础库集成至下游 MoonBit 应用**：其他 MoonBit 科学计算或自动调参项目直接复用 `kernel_matrix_and_grad`、`gpr_fit`、`bo_suggest_next` 与 `bo_optimize`，在极少评估次数下完成黑盒函数全局寻优与不确定性估计。

## 核心功能范围
- 实现 9 类核函数（`RBF`、`Matern12`、`Matern32`、`Matern52` 均支持各向同性与 ARD，及 `RationalQuadratic`、`Periodic`、`DotProduct`、`ConstantKernel`、`WhiteKernel`）与 `SumKernel`/`ProductKernel` 组合子，统一输出 Gram 矩阵与精确解析对数超参数梯度（`kernel_matrix_and_grad`）；
- 实现带自适应 jitter 的 Cholesky 推断、精确 `gpr_log_marginal_likelihood`、多起点箱约束投影 L-BFGS-B 优化（`gpr_fit`）、含 95% 置信带与完整协方差的 `gpr_predict`、确定性后验采样 `gpr_sample_posterior` 及 $O(N^3)$ 闭式 `gpr_loocv`；
- 实现贝叶斯优化引擎 `bo_suggest_next`、`bo_suggest_batch`（Kriging Believer 批量 `q-EI`）与 `bo_optimize`，支持 `EI`、无下溢 Mills 连分式 `LogEI`、`UCB`、`PI` 与 `Thompson` 采样，内置 Forrester/Branin/Himmelblau/Hartmann-3D 基准；
- 实现严格失败关闭解析器 `parse_gp_bytes` 与 `parse_kernel`：纯 MoonBit 解码 UTF-8/UTF-8 BOM/UTF-16 LE & BE BOM（16 MiB 上限，拒绝非法序列与 NUL），显式换算 `# X_UNIT:`/`# Y_UNIT:`/`# X_SCALE:` 并拒绝未知语义指令；
- 实现独立审计证书 `audit_gp` 与 `audit_bo`（Cholesky 重构、求解后向误差、LML 重算、梯度差分、LOOCV 等价性与 Jacobi 最小特征值）及 6 项 P0-5 数值篡改阴性对照测试；
- 提供离线 SVG/HTML5 报告（`render_gp_svg`/`render_gp_html`）、4 个三后端可执行入口（`cmd/main`、`cmd/audit_suite`、`cmd/render_svg`、`cmd/render_html`）、CJS 库 `js/` 与 10 子命令 CLI `tools/gp.cjs`；
- 提供 79 个三后端全通过的 MoonBit 测试（含 `README.mbt.md` 中 6 个 `mbt check` 示例）、34 项 CLI 契约测试、独立消费端 `examples/public_consumer`、9 项打包变异拒绝门禁，以及独立离线 NumPy/SciPy 预言机（`verification/verify_oracle.py`，核梯度误差 `< 1e-15`、LML/LOOCV 误差 `< 3e-12`、三后端漂移 `0.0`）与 `scikit-learn` 交叉验证（`verification/verify_sklearn.py`）；
- 规范外非目标边界：v0.1.0 暂不含稀疏诱导点变分 GP（SVGP/FITC）、非高斯分类似然（Laplace/EP/MCMC）、深度核学习及多目标超体积采集（qEHVI）；完整精度表、性能基准与数据来源见仓内 `VALIDATION.md` 与 `SOURCES.md`。

## 移植或参考说明
- 原项目名称：scikit-learn（`sklearn.gaussian_process`：`GaussianProcessRegressor` 与核函数代数）
- 原项目链接：https://github.com/scikit-learn/scikit-learn
- 原项目许可证：BSD-3-Clause
- 本项目许可证：Apache-2.0（逐字节 OSI 原文，`NOTICE` 保留上游版权与许可声明）

与原项目相比，本项目做了以下简化与重新设计：
- 使用 MoonBit 代数数据类型 `Kernel` 与显式 `Result[T, GpError]` 组织代码，而非复刻 Python 动态类继承体系；
- 剥离 NumPy/SciPy/Cython 外部 FFI 依赖，以纯 MoonBit 实现全部线性代数、特殊函数与优化器，保障 `js`/`wasm-gc`/`native` 三后端一致运行；
- 原生扩展闭式 LOOCV、含 `LogEI`/批量 `q-EI` 的贝叶斯优化、失败关闭的多编码与单位归一化解析、独立审计证书及离线 SVG/HTML5 报告；
- 对稀疏变分 GP、非高斯似然等超出稠密 GP 范围的特性明确划定非目标边界，不静默忽略非法输入；
- 以 MoonBit API、版本化 JSON 与薄 I/O CLI 为主要交付接口，便于接入 Web/Wasm-GC、CI 与下游库。
