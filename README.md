# VIES 视频处理工作台

重新设计的 PyQt5 桌面应用。支持直接导入视频或图像序列，按顺序组合处理方法，比较原始画面与结果，并导出保留声音的 MP4 或图像序列。

## 启动

当前 `vies` conda 环境已经配置完成：

```bash
cd ~/codespace/VIES_build
./start.sh
```

脚本默认使用 `~/.conda/envs/vies`。环境放在其他位置时，设置 `VIES_ENV_PREFIX=/你的环境路径`。从 SSH 启动时会查找当前账号的图形桌面会话。

新机器安装：先初始化 conda，再运行 `bash scripts/setup_environment.sh`。模型权重在 `weights/`，运行时不自动下载。`python scripts/check_install.py` 可检查环境、FFmpeg 和权重是否完整。

## 使用

1. 在左上角导入视频，或选择包含连续图片的文件夹。图像序列可修改帧率。
2. 添加处理步骤；参数默认值、范围和方法分类来自 `config/app.yaml`。步骤可以调整顺序、关闭或删除。
3. 需要移除目标时，在「掩码编辑」中使用点击、涂鸦或画笔标记，传播到其他帧；也可导入已有掩码。掩码修复应放在插帧、超分辨率和防抖之前。
4. 设置导出格式、路径和声音选项，开始处理。任务在队列中串行运行，可取消、重试和查看日志。
5. 完成的结果会进入素材库，可与原始画面并排或划线比较，也可作为新素材继续处理。工作区和处理流程均可保存、恢复。

支持 DSTT、FuseFormer、E2FGVI-HQ 内容修复，FastDVDnet 去噪，RIFE/LDMVFI 插帧，RealViformer 四倍超分辨率，Remaster 老片修复，VCGAN 上色，GlobalFlowNet 防抖，FGST 去模糊，AIOD 去闪烁和 HDRTVDM 动态范围映射。

默认 MP4 使用 H.264 / CRF 18，并保留音轨。兼容音轨直接复制，其余转为 AAC。插帧提高帧率并保持时长。HDRTVDM 应放在最后一步：PNG/TIFF 保留 16 位数据，MP4 为 SDR 预览。

AIOD 会针对当前视频进行优化，默认 10,001 次迭代，耗时明显高于普通前向推理。默认最大 200 帧，超出时会提示调整参数，不会静默截断。大型视频建议先用短片段确定参数；显存不足可减小分块或窗口。

## 项目结构

```text
config/app.yaml          方法、权重路径、参数和默认设置
src/vies/frontend/       新的 PyQt 工作台
src/vies/backend/        媒体读写、任务队列、掩码服务
src/vies/methods/        按功能分类的必要推理源码
weights/                 模型权重；unused 为保留的未启用权重
scripts/                 安装、自检和回归测试
tests/                  自动测试
data/                   原始示例素材
outputs/                导出结果
.runtime/                工作缓存、日志和测试证据
```

权重路径相对于项目根目录解析，切换当前工作目录不会影响加载。`model-sources.json` 记录补齐模型的官方来源；`weights/inventory.json` 记录全部权重的 SHA256。原始素材与压缩包保留，旧界面的历史结果在 `data/legacy_cache` 和 `data/legacy_tmp`。

## 独立后端与扩展

```bash
./start.sh methods
./start.sh inspect /路径/视频.mp4
./start.sh run /路径/任务.json
```

任务 JSON 示例：

```json
{
  "source": "/路径/输入.mp4",
  "device": "cuda:1",
  "steps": [
    {"method_id": "fastdvdnet", "params": {"noise_sigma": 25.0}},
    {"method_id": "rife", "params": {"rate": 2}}
  ],
  "output": {"format": "mp4", "keep_audio": true, "crf": 18}
}
```

新增方法只需实现适配器并登记配置，界面会生成对应参数，不需要改窗口代码。接口和目录说明见 [架构文档](docs/architecture.md)。运行记录包含独立配置和掩码快照，后续修改界面参数不影响已提交任务。

## 验证

```bash
# vies 环境内
python -m pip install -e '.[test]'
python -m pytest -q
# 真实权重推理；使用 GPU，AIOD 耗时较长
python scripts/check_adapters.py --all-variants
```

媒体测试覆盖有声音频、29.97 fps、可变帧率、旋转、中文路径、损坏文件、720p 和 16 位图像。队列测试覆盖参数快照、取消子进程、失败重试和配置迁移。详细结果见 [验收记录](docs/validation.md)。
