# 当前验收范围

标准库离线复算、统一安装计划、SFT/GRPO训练计划、完整恢复校验、两阶段导出、环境/模型服务和Dev50/Final200入口已实现。

已经执行：独立无第三方包CPU环境安装、资产校验、人工结果复算、两项研究精确复算；CPU方法与流水线测试。

尚未执行：Linux CUDA依赖实际安装、GPU/FSDP真实更新、权重导出合并、模型服务及完整模型评测。CPU测试不替代这些集成验收。

[安装](installation.md) · [运行](running.md) · [首轮验收](../provenance/acceptance.json)

本阶段独立CPU环境与统一入口验收：[13项测试及操作计划](../provenance/pipeline_acceptance.json)。[首轮验收](../provenance/acceptance.json)保留初始构建时的执行记录。

发布收尾：按作者指示跳过真实环境及GPU验收，作为`v0.1.0-offline`发布。参见[发布说明](release.md)、[模型分发范围](models.md)。
