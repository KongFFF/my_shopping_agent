# 模型获取、放置与校验

本次发布不公开分发项目训练的SFT／GRPO成品权重，也不承诺通过Issue提供。公开代码、固定数据、训练／导出配方、冻结结果与研究复算输入；不取得模型也能使用离线复算入口。

## 公开基座与训练取得

原始基座为[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)。从官方模型页取得完整Transformers快照，保留全部权重分片、分片索引、配置、tokenizer、processor及模板文件。不要只拷贝一个adapter或配置文件。

例如在已提供`hf`命令的环境中，先选择并记录一个具体提交，将命令中的`REVISION`替换为该提交：

```bash
hf download Qwen/Qwen3.5-2B --revision REVISION --local-dir assets/models/qwen-base
```

历史原始基座的精确revision尚未恢复，不把当前main分支当作历史原件。重新训练是按公开配方重现实验路线，不保证生成原历史权重。依次执行[统一运行说明](running.md)中的SFT、SFT导出和GRPO；新SFT300使用`--sft-identity new-run`，与已知历史SFT300指纹分开记录。

## 已有模型的推荐放置

若已持有作者本人保存的检查点，或以后通过独立渠道取得，可按下表放置。这里的云盘是作者私人备份索引，**不是公开下载地址**；原目录路径仅保留在[模型目录](../assets/models.json)供作者找回。

|端点|作者备份渠道|格式|建议相对位置|已知身份指纹|
|---|---|---|---|---|
|SFT300|夸克网盘|合并推理模型|`assets/models/sft300`|8份文件SHA256|
|A500|阿里网盘|完整global_step目录|`assets/models/a500/global_step_500`|暂无文件级SHA256|
|A650|阿里网盘|完整global_step目录|`assets/models/a650/global_step_650`|暂无文件级SHA256|
|A800|夸克网盘|完整global_step目录|`assets/models/a800/global_step_800`|暂无文件级SHA256|
|B500|夸克网盘|完整global_step目录|`assets/models/b500/global_step_500`|1份文件SHA256|
|B650|夸克网盘|完整global_step目录|`assets/models/b650/global_step_650`|1份文件SHA256|
|B800|夸克网盘|完整global_step目录|`assets/models/b800/global_step_800`|1份文件SHA256|
|C500|夸克网盘|完整global_step目录|`assets/models/c500/global_step_500`|1份文件SHA256|
|C650|夸克网盘|完整global_step目录|`assets/models/c650/global_step_650`|1份文件SHA256|
|C800|夸克网盘|完整global_step目录|`assets/models/c800/global_step_800`|1份文件SHA256|

直接评测历史代表端点需要SFT300与B800检查点；本版本没有为外部读者提供这两份权重的下载链接。没有权重时使用离线复算，或从公开基座重新训练。

SFT300目录包含`model.safetensors`、配置、tokenizer、processor、chat template及merge manifest，现有8份文件指纹用于检查身份。GRPO目录保留`actor/`及其huggingface子目录；导出至少需要模型PT、FSDP配置、LoRA元数据和HF配置。若要续训，还必须保留optimizer、extra状态和data.pt。不要把merged目录当作可完整续训的检查点。

## 不加载模型的文件检查

```bash
python scripts/check_models.py --list
python scripts/check_models.py --endpoint SFT300 --path assets/models/sft300 --purpose inference
python scripts/check_models.py --endpoint B800 --path assets/models/b800/global_step_800 --purpose export
python scripts/check_models.py --endpoint B800 --path assets/models/b800/global_step_800 --purpose resume --crc
```

该工具只检查路径、元数据、已知SHA256及PT压缩结构；`--crc`额外完整读取PT成员做CRC。不下载、不加载张量、不推理。通过已知指纹不等于对未记录文件完成全量验收；A500／A650／A800缺少文件级指纹时只报告结构检查，不推断身份。B/C六端点actor指纹和历史合并文件指纹来自已有导出收据，见[来源](../provenance/model_hash_sources.json)。历史合并文件指纹仅用于识别原件，不保证新导出的文件序列化字节完全相同。

## 推理与导出

SFT300可直接作为模型服务输入。GRPO的global_step目录需先按[运行说明](running.md)做FSDP导出，再把GRPO LoRA合并到导出器还原的SFT底座，不直接挂到原始Qwen；生成的`outputs/.../merged`才是模型服务的输入。

## 与上游发布方式的关系

截至2026-11-30，在[上游README](https://github.com/YYHDBL/shopping-grpo-longhorizon)、其训练文档与[Releases](https://github.com/YYHDBL/shopping-grpo-longhorizon/releases)中未找到成品SFT／GRPO直接下载入口。上游公开基座名称、训练和导出步骤，生成检查点放在Git忽略的outputs。本项目同样区分公开的复现材料与不随代码分发的模型权重。

[安装](installation.md) · [发布范围](release.md) · [首页](../README.md)
