# 重构验收记录

测试环境：Ubuntu 24.04、Python 3.10、`vies` conda 环境、PyTorch 2.0.1 + CUDA 11.8、RTX 4090、PyQt5 5.15.9。测试日期：2026-11-25。

## 自动测试

清理旧工程并整合最后的修复后运行 `QT_QPA_PLATFORM=offscreen python -m pytest -q`，41 项通过，耗时 32.75 秒。覆盖媒体、配置、队列、前端、掩码状态、DDIM 采样范围、默认设备配置及 VFR 末段预览。运行日志保存在 `.runtime/refactor/pytest-final.log`；17 条警告均为当前 PyQt/SIP 的弃用提示。

配置测试包括相对路径在不同工作目录/项目位置加载、后端不导入 Qt、配置新增方法即可生成界面参数、参数快照隔离。队列测试包括取消工作进程及其顽固子进程、失败重试、异常会话恢复、重复掩码步骤隔离和源素材绑定。

## 真实模型推理

13 类方法的 22 个方法/参数组合全部完成真实权重推理，包括：

| 类别 | 已验证方法与变体 |
|---|---|
| 内容修复 | DSTT、FuseFormer、E2FGVI-HQ |
| 去噪 | FastDVDnet |
| 插帧 | RIFE 2×/4×/8×、UHD；LDMVFI 2×/4×/8×、DDIM |
| 超分辨率 | RealViformer 4× |
| 老片修复/上色 | Remaster、VCGAN |
| 防抖/去模糊 | GlobalFlowNet；FGST DVD / GoPro |
| 去闪烁 | AIOD 默认 10,001 次优化，5 帧样本耗时 445.34 秒 |
| 动态范围 | HDRTVDM 快速/细节/艺术三个版本 |

详见 `.runtime/refactor/tests/models-full.json`。附加验证：DDIM 1,000 步真实推理成功；10–1,000 步全部索引范围与采样参数检查通过，默认 200 步的原始采样计划保持一致。RIFE CPU 推理成功。

对三种内容修复方法，额外逐像素验证了全部未掩码区域（包括边缘）的像素保持不变；掩码膨胀按原始分辨率计算，再生成网络输入。两次 AIOD 步骤可在同一任务中依次完成，工作目录互不冲突。上述针对性测试使用短序列，重复 AIOD 用 3 次优化验证流程隔离；其完整默认优化另行通过。最新日志为 `.runtime/refactor/inference-edges-final.log`。

## 视频读取、声音与导出

- 原项目 `data/稳相/video/sample.avi`：容器声明 449 帧，实际解码 447 帧。新流程按时间戳解码、归一化为 CFR，并按原时长导出。
- 29.97 fps 有声 MP4、可变帧率、90°旋转、中文/空格路径、损坏输入均有自动测试；16 位 PNG/TIFF 往返保持位深。
- VFR 样本含 30 个实际源帧、时长 1.5 秒，按 30 fps 时间线解码为 45 帧；1.0 秒和 1.4 秒预览与独立时间戳解码一致，末段可定位及逐帧前进，不会被源帧数截断。
- 720p 实际模型串联：8 帧/25 fps 输入 → FastDVDnet → RIFE 2× → 15 帧中间序列 → 16 帧/50 fps MP4。原始与输出时长均为 0.32 秒，尺寸保持 1280×720。
- 上述串联的 AAC 音轨保留，解码后的 15,360 个 48 kHz 音频样本逐样本相同（最大绝对差 0）。将处理结果再导出 PNG 序列并转回 MP4，音轨引用恢复成功，样本仍相同。
- 实际桌面音频预览已验证：使用 FFmpeg 后台解码和 Qt PCM 输出，播放时钟偏差最大 40 ms。旋转预览与 FFmpeg 解码参考图像的像素平均绝对误差为 0。

720p 可播放结果和详细报告位于 `.runtime/refactor/tests/integration-720p-20261125-063924/`，预览记录位于 `.runtime/refactor/preview-tests/`。

## 掩码与界面

f-BRS 正向点击、负向点击重放、S2M 前景/背景涂鸦、MiVOS 多锚点双向传播及 Fusion 融合、整段撤销均通过真实权重验证。完整界面链条包含点击 → 涂鸦 → 传播 → 掩码路径绑定；取消模型进程后可切换素材继续编辑。

界面在 1100×720、1280×800、1600×1000、1920×1080 与 125%/150% 缩放下检查过。截图位于 `.runtime/refactor/ui-review/`；其中亮度对比素材只用于展示布局，不代表模型增强效果。

最终通过 `start.sh` 在 langkelin 的实际桌面启动，并加载原项目 `sample.avi`；视频画面、缩略图、时间线和元数据均正常显示。实际运行窗口截图为 `.runtime/refactor/ui-review/final-desktop.png`，启动日志为 `.runtime/vies.log`。

## 数据保留与边界

36 份权重全部保留，SHA256 见 `weights/inventory.json`。原素材保留；旧界面的历史结果移到 `data/legacy_cache` 和 `data/legacy_tmp`。旧前端、训练/评估脚本、Windows 环境导出、PyInstaller 构建产物已删除。

测试证明了这些样本和流程的可运行性；增强效果仍取决于输入内容。HDR 的 MP4 导出为 SDR 预览，16 位结果用 PNG/TIFF。AIOD 默认最多处理 200 帧，超出会明确报错，需调整参数。高分辨率、长序列的显存与处理时间应先用短片段评估。
