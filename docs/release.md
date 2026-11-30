# v0.1.0-offline：代码与离线复算交付

发布日期：2026-11-30。交付分支`codex/delivery-v1`，版本标签`v0.1.0-offline`。

## 本次提供

- 固定上游源码、F/S组重加权公共API、原始方法来源和关键兼容文件。
- 固定任务、商品源、人工/自动成绩分离、两项研究输入与复算脚本。
- 独立CPU安装与已通过的离线验收；统一Linux CUDA安装、训练、导出、服务和评测入口。
- [模型取得与放置说明](models.md)、来源清单和字节校验。

## 已执行和暂缓

独立标准库CPU环境实际安装通过；资产校验、十端点人工结果复算、两项研究结果精确对齐、16项CPU检查（13项方法／操作测试＋3项模型文件检查）及干净Git导出检查已通过。

按作者当前资源安排，Linux CUDA依赖安装、环境实机交互、模型导出合并、GPU更新、模型服务与完整评测均推迟。本版本不宣称这些环节已端到端验收；不会为发布重新训练。

## 模型分发

微调权重本次不公开分发；目录中的私人网盘索引不是外部下载链接，也没有通过Issue提供权重的承诺。使用者可不取模型直接复算已有结果，或按配方从公开基座重新训练。历史基座revision仍未恢复，不承诺逐字节或逐题复现历史权重／成绩。

## 取得这一版本

```bash
git clone --single-branch --branch v0.1.0-offline https://github.com/KongFFF/my_shopping_agent.git shopping_agent_delivery
cd shopping_agent_delivery
python scripts/delivery.py verify
python scripts/delivery.py results
python scripts/delivery.py studies --output outputs/studies_run1
```

访问权限沿用原仓库设置。通过标签检出可能处于detached HEAD，适合固定版本复核；持续开发使用正式`delivery`分支，仓库默认分支已切换为`delivery`。旧`main`保留历史说明；`codex/delivery-v1`保留最初交付工作分支，固定标签不移动。

## 以后补做的检查

有资源后在Linux目标机安装锁定依赖、验证环境交互，再选择一个已有端点完成导出、模型服务和少量任务冒烟；将结果作为新验收记录和后续版本发布，不回填成本版本已经执行的事实。

[安装说明](installation.md) · [运行说明](running.md) · [验收范围](build_status.md) · [首页](../README.md)
