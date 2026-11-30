# 方案二交付：九阶段全失败组信号类型

已完成九阶段全量统计：1350次实际更新、2700组、10800条参与更新轨迹。主分析为FS混合批次中的541个F组，另列FF/F与全部F。未新增训练、模型采样、环境回放或语义评分。

- [研究报告](方案二_九阶段全失败组信号类型分析报告.md)：方法、九阶段结果、正负两侧、数值例与结论限制。
- [完整计算表](完整计算表.md)：九阶段及A/B/C汇总，全部分母和类型符号统计。
- [results.json](results.json)：各阶段/各实验组/各时间窗口、五种范围的完整未舍入结果。
- [trajectory_sign_index.json](../../../docs/research_archive.md)：全部10800条规范优势与终止标签，可按instance_id回到原材料。
- [positive_loop_max_steps_groups.json](positive_loop_max_steps_groups.json)：全部87个含loop/max正优势的FS/F组，保留完整四条utility与优势，不代表语义错误案例。
- [protocol.md](protocol.md)、[source_manifest.json](source_manifest.json)、[validation.json](validation.json)：分析口径、53个来源文件SHA256及逐阶段检查结果。
- [delivery_validation.json](delivery_validation.json)：独立从实际更新日志重算主计数、核对报告九阶段表格和链接、检查FF/SS系数，并验证两次重建的数据及图形指纹一致。
- `figures/`：两张PNG及对应SVG；`artifact_manifest.json`记录生成数据、图形等文件的指纹及脚本SHA256。

从`D:\shopping_agent`运行：

```powershell
python -X utf8 tools/analyze_failure_signal_types.py
```

数据处理只用Python标准库；图形依赖matplotlib（本次为3.10.8）。脚本验证每阶段150/300/1200母集、实际优化事件与轨迹位置、成功与类型、R减组均值及来源哈希，随后生成JSON、完整表和PNG/SVG；不会自动改写人工撰写的主报告、README或协议。输入变化时拒绝静默覆盖冻结来源，需另建研究版本。

统计核心文件在九阶段都齐备。已有canonical_chain.json也纳入指纹；A_651_800没有该附加文件，其实际更新链通过日志中的150个optimizer_step直接检查。材料结构无需强行统一。

reward_type保留原训练标签，不是本次语义审计结果。计数是轨迹出现次数；未加权标量和不代表梯度。B/C类型分布差异不作为γ因果效应。方案一产物保持原样，可在[方案一入口](../fs_f_semantic_review_20261128/README.md)查看。
