# moonbit-gp 项目申报书

## 基本信息
- 项目名称：moonbit-gp：MoonBit 高斯过程回归与贝叶斯优化基础库（`lanmeishuguo/gp`）
- 参赛者：lanmeishuguo
- 联系方式：2176177580@qq.com
- GitHub 仓库链接：https://github.com/lanmeishuguo/moonbit-gp（26 个有效 commits）
- Mooncakes 发布页：https://mooncakes.io/docs/lanmeishuguo/gp （已发布 `lanmeishuguo/gp@0.2.3`，要求 `moonc >= 1.0.0-rc3`，`moon add lanmeishuguo/gp@0.2.3` 外部三后端实测通过，GitHub Actions `ubuntu-latest` + `windows-latest` 全绿）
- 项目方向：MoonBit 科学计算基础库 / 概率代理模型与贝叶斯优化基础设施
- 是否为移植项目：是（参考 `scikit-learn` `sklearn.gaussian_process` 洁净室实现）

## 项目简介
`moonbit-gp` 以纯 MoonBit 实现高斯过程回归（GPR）与贝叶斯优化（BO），零第三方运行时依赖，`js`、`wasm-gc`、`native` 三后端位级一致。面向需要不确定性量化回归与低预算黑盒调参的开发者，提供可组合核代数（含解析梯度）、Cholesky 边际似然与异方差噪声拟合、闭式 LOOCV、BO 采集函数、多编码与物理单位解析、独立审计证书及离线 SVG/HTML5 报告。

## 通用性说明
- 沉淀可组合核 AST、自适应 jitter Cholesky、Jacobi 特征值校验、投影 L-BFGS-B（`minimize_lbfgs_box`）、无下溢 `log_h_ei`、闭式 `gpr_loocv`、`gpr_evaluate` 与批量 `q-EI` 原语，可复用于实验设计、传感器标定、时间序列分解、仿真代理及自动调参等下游库与 Web/CLI 工具。
- 生态查重：截至 2026-12-29 检索 `mooncakes.io` 全量 5,021 包及 GitHub（`language:MoonBit`），无同类 GPR/BO 库。相邻包：`AgNHor/pykrige@0.2.0` 仅面向 2D/3D 地质变异函数 Kriging，无 GP 核代数、解析 LML 梯度与 BO 采集；`moonbitstack/moonopt@0.2.4` 与 `IvanAXu/BlackBoxOptimization@0.1.8` 为通用优化/元启发式求解器，不含 GP 概率代理与 `EI`/`LogEI`/`UCB`/`PI` 采集。

## 预期使用场景
1. **浏览器 Wasm-GC 代理建模与实验设计**：导入 CSV/JSON 实验数据（含 UTF-16 BOM 与单位换算），通过 `wasm-gc` 运行 `parse_gp_bytes`、`gpr_fit`、`gpr_predict` 与 `bo_suggest_batch`（见 `cmd/main`），本地绘制 95% 置信带并推荐并行实验点。
2. **CLI 批处理与 CI 数值审计门禁**：通过 `tools/gp.cjs` 运行 `fit`/`eval`/`loocv`/`audit`/`diff`/`render-html`，校验 Cholesky 残差、梯度差分、LOOCV、留出校准与单位/编码等价性，以退出码（`0`/`2`/`3`）驱动 CI 门禁。
3. **下游 MoonBit 应用集成**：科学计算与调参库直接 `moon add lanmeishuguo/gp@0.2.3`，调用 `kernel_matrix_and_grad`、`gpr_fit`、`gpr_update`、`bo_suggest_next` 与 `bo_optimize` 低预算完成黑盒寻优。

## 核心功能范围
- 9 类核函数（各向同性/ARD `RBF`、`Matern12`/`32`/`52`，`RationalQuadratic`、`Periodic`、`DotProduct`、`ConstantKernel`、`WhiteKernel`）及 `SumKernel`/`ProductKernel`/`ExpKernel`（`^`/`**` 多项式核）与精确解析梯度（`kernel_matrix_and_grad`）；
- 自适应 jitter Cholesky、标量与异方差逐样本噪声 `alpha_per_sample`、`gpr_log_marginal_likelihood`、多起点 L-BFGS-B（支持 `lo == hi` 固定超参，`gpr_fit`）、含协方差 `gpr_predict`、先验/后验采样（`gpr_sample_prior`/`gpr_sample_posterior`）、留出评估 `gpr_evaluate`、在线增量更新 `gpr_update` 与闭式 `gpr_loocv`；
- 贝叶斯优化 `bo_suggest_next`、`bo_suggest_batch`（Kriging Believer `q-EI`）与 `bo_optimize`，支持 `EI`/无下溢 `LogEI`/`UCB`/`PI`/`Thompson` 与 Forrester/Branin/Himmelblau/Hartmann-3D 基准；
- 失败关闭解析器 `parse_gp_bytes`/`parse_kernel`：纯 MoonBit 解码 UTF-8/UTF-16 BOM（16 MiB 上限），换算 `# X_UNIT:`/`# Y_UNIT:`/`# X_SCALE:` 及异方差方差平方缩放（`y_scale^2`），拒绝非法编码、未知 CSV 指令与未知 JSON 字段；
- 独立审计 `audit_gp`/`audit_bo`（7 项 P0-5 篡改对照）、离线 `render_gp_svg`/`render_gp_html`、4 个 `cmd/`、CJS 库 `js/` 与 12 子命令 `tools/gp.cjs`；
- 真实公有领域算例 `examples/noaa_mauna_loa_co2.csv`（NOAA GML，17 U.S.C. § 105，2026 留出 6/6 落入 95% 置信带，RMSE `0.76 ppm`）、92 个三后端 debug 与 `--release` 测试（含 `README.mbt.md` 8 个 `mbt check`，强制 `moonc >= 1.0.0-rc3`）、40 项 CLI 测试、`examples/public_consumer`、9 项打包变异门禁，及离线预言机 `verification/verify_oracle.py` 与 `verification/verify_sklearn.py`（`r2_err = 7.327e-15`）；
- 规范外非目标：v0.2.3 不含稀疏变分 GP、非高斯分类似然、深度核及多目标 qEHVI；详见 `VALIDATION.md` 与 `SOURCES.md`。

## 移植或参考说明
- 原项目：scikit-learn（`sklearn.gaussian_process`），https://github.com/scikit-learn/scikit-learn ，原许可证 BSD-3-Clause
- 本项目许可证：Apache-2.0（逐字节 OSI 原文，`NOTICE` 保留上游版权与公有领域数据声明）

与原项目相比的简化与重新设计：
- 以代数类型 `Kernel` 与显式 `Result[T, GpError]` 替代 Python 动态类体系；
- 剥离 NumPy/SciPy/Cython 依赖，纯 MoonBit 实现线性代数、`erfc`/Mills `LogEI` 与 L-BFGS-B，保障三后端一致；
- 原生扩展闭式 LOOCV、含 `LogEI`/批量 `q-EI` 的 BO、多编码/单位解析、独立审计证书与离线 SVG/HTML5 报告；
- 对稀疏 GP、非高斯似然划定非目标边界，以 API、JSON 与薄 CLI 交付。
