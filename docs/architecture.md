# VIES 架构与扩展

桌面入口是 `python -m vies`。Qt 只存在于 `src/vies/frontend`；`src/vies/backend` 可以由命令行、测试或其他界面独立调用。前端通过 `JobRequest` 提交任务，通过 `JobEvent` 接收状态，不导入 PyTorch，也不修改模型全局参数。

## 目录职责

- `config/app.yaml`：方法目录、权重相对路径、参数默认值/约束/控件信息，以及运行和导出默认设置。
- `src/vies/frontend`：窗口、参数表单、异步预览、掩码交互界面。
- `src/vies/backend`：媒体探测、解码、导出、任务调度、掩码状态和独立推理进程。
- `src/vies/methods`：按功能分类的网络及推理适配器。训练数据集、训练入口、指标评估和旧界面已移除。AIOD 对输入视频的优化和 LDMVFI 扩散采样属于必要推理流程。
- `weights`：权重文件。`unused` 保存原压缩包附带、当前未启用方法的权重。
- `data`：原始示例素材；程序不会清理这里的数据。
- `outputs`：用户导出结果。
- `.runtime/jobs/<任务编号>`：不可变参数快照、工作缓存、运行日志和状态。

## 方法接口

每个适配器接收 `FrameSequence`、输出文件夹、已解析的权重路径字典、通过校验的参数、`RunContext`，返回一个新的 `FrameSequence`。返回的图像统一为从 `00000000.png` 开始的连续编号。任何改变尺寸、帧率、位深的方法必须更新对应元数据。`duration` 表示原始媒体时间线，插帧不会将时长缩短。

```python
from dataclasses import replace
from vies.methods.common import image_paths

def run(sequence, output, paths, params, context, **kwargs):
    # paths['model_path'] 为绝对路径，来源是 app.yaml 的相对路径。
    model = load_network(paths['model_path'])
    for index, frame in enumerate(image_paths(sequence.path)):
        infer_and_write(model, frame, output / f'{index:08d}.png', params)
        context.progress(index + 1, sequence.count, '处理画面')
    return replace(sequence, path=output)
```

在 `config/app.yaml` 的 `methods` 中新增一项即可出现在界面：

```yaml
my_method:
  name: 新的视频方法
  category: 画质修复
  description: 方法用途。
  adapter: vies.methods.restoration.my_method.inference:run
  model_path: weights/restoration/my_method.pth
  params:
    strength:
      label: 强度
      type: float
      default: 0.5
      min: 0.0
      max: 1.0
      step: 0.05
```

参数类型支持 `int`、`float`、`bool`、`choice`；`choice` 提供 `choices`。`advanced: true` 放入高级参数区。增加 `requires_mask`、`changes_geometry`、`changes_timing`、`produces_hdr` 能让后端检查步骤顺序。

## 任务与视频时间线

`BackendService.submit_job` 冻结配置、参数、掩码和导出设置。一个队列串行启动工作进程，进程组取消只作用于该任务。每个任务结束后释放该进程的 CUDA 内存。任务日志与失败状态保留，可从界面重试。

视频由成对的 FFmpeg/ffprobe 读取；输入规范化为恒定帧率的缓存序列，音轨保留到导出阶段。插帧生成 `(N - 1) × 倍率 + 1` 帧，导出时延长末帧以保持原片时长。MP4 使用 H.264、YUV420p；兼容音轨直接复制，否则编码 AAC。16 位 HDR 结果应导出 PNG/TIFF，MP4 只作为 SDR 预览。

模型结构常量保留在方法内部（例如 LDMVFI 的 `architecture.yaml`）；权重路径和可调整的推理参数统一在 `app.yaml`。运行时不会自动下载权重。
