"""Single configuration authority. All relative paths are project-relative."""

from pathlib import Path
from copy import deepcopy
import importlib
import math
import re
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "config/app.yaml"


class Config:
    def __init__(self, path=None):
        self.path = Path(path or DEFAULT_CONFIG).expanduser().resolve()
        self.data = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        if not isinstance(self.data, dict) or not isinstance(
            self.data.get("methods"), dict
        ):
            raise ValueError("配置必须包含 methods 映射")
        self.root = (self.path.parent / self.data.get("project_root", "..")).resolve()
        self.methods = self.data["methods"]
        for method_id, spec in self.methods.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", method_id):
                raise ValueError(f"方法 ID 必须为小写字母、数字或下划线：{method_id}")
            if not isinstance(spec, dict) or not all(
                key in spec for key in ("name", "category", "adapter")
            ):
                raise ValueError(f"{method_id} 缺少方法名称、分类或适配器")
            if ":" not in spec["adapter"]:
                raise ValueError(f"{method_id} 的 adapter 应为 module:function")
            spec["id"] = method_id
            self.params(method_id, {})

    def resolve(self, value):
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (self.root / path).resolve()

    def list_methods(self):
        return deepcopy(self.methods)

    def params(self, method_id, overrides):
        if method_id not in self.methods:
            raise ValueError(f"未知方法：{method_id}")
        if not isinstance(overrides, dict):
            raise ValueError("方法参数必须是字典")
        schema = self.methods[method_id].get("params", {})
        unknown = set(overrides) - set(schema)
        if unknown:
            raise ValueError(f"未知参数：{sorted(unknown)}")
        values = {key: deepcopy(spec["default"]) for key, spec in schema.items()}
        values.update(deepcopy(overrides))
        for key, value in values.items():
            spec = schema[key]
            kind = spec["type"]
            label = spec.get("label", key)
            if kind == "bool":
                valid = isinstance(value, bool)
            elif kind == "int":
                valid = isinstance(value, int) and not isinstance(value, bool)
            elif kind == "float":
                valid = (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                )
            elif kind == "choice":
                valid = any(
                    type(value) is type(choice) and value == choice
                    for choice in spec["choices"]
                )
            elif kind in ("str", "path"):
                valid = isinstance(value, str)
            else:
                raise ValueError(f"{method_id}.{key} 使用了未知参数类型：{kind}")
            if not valid:
                raise ValueError(f"{label} 的值或类型无效")
            if kind in ("int", "float") and (
                ("min" in spec and value < spec["min"])
                or ("max" in spec and value > spec["max"])
            ):
                raise ValueError(f"{label} 超出允许范围")
            if kind == "int" and "step" in spec and spec.get("enforce_step", False):
                if (value - spec.get("min", 0)) % spec["step"]:
                    raise ValueError(f'{label} 必须按 {spec["step"]} 递增')
        return values

    def paths(self, method_id, validate=True):
        spec = self.methods[method_id]
        values = dict(spec.get("auxiliary_paths", {}))
        if spec.get("model_path"):
            values["model_path"] = spec["model_path"]
        paths = {key: self.resolve(value) for key, value in values.items()}
        if validate:
            for key, path in paths.items():
                if not path.is_file():
                    raise FileNotFoundError(f"{spec['name']} 缺少 {key}：{path}")
        return paths

    def adapter(self, method_id):
        module, name = self.methods[method_id]["adapter"].rsplit(":", 1)
        adapter = getattr(importlib.import_module(module), name)
        if not callable(adapter):
            raise TypeError(f"{method_id} 的 adapter 不是可调用对象")
        return adapter

    @property
    def runtime_dir(self):
        return self.resolve(self.data["runtime"]["cache_dir"])

    def validate_device(self, device, steps):
        if device == "cpu":
            names = [
                self.methods[step.method_id]["name"]
                for step in steps
                if step.enabled and self.methods[step.method_id].get("requires_cuda")
            ]
            if names:
                raise ValueError(
                    "以下方法需要 CUDA 显卡："
                    + "、".join(names)
                    + "。请在设置中选择 CUDA 设备，或移除这些步骤。"
                )

    def validate_steps(self, steps):
        changed = False
        hdr_seen = False
        for step in steps:
            if not step.enabled:
                continue
            spec = self.methods.get(step.method_id)
            if spec is None:
                raise ValueError(f"未知方法：{step.method_id}")
            if hdr_seen:
                raise ValueError("HDR 动态范围映射必须放在最后一步，以保留 16 位输出")
            self.params(step.method_id, step.params)
            self.paths(step.method_id)
            if spec.get("requires_mask"):
                if changed:
                    raise ValueError(
                        "掩码修复步骤必须放在改变画面尺寸、几何位置或帧率的步骤之前"
                    )
                if not step.mask_path or not Path(step.mask_path).expanduser().is_dir():
                    raise ValueError("请先导入或生成与素材匹配的掩码序列")
            changed |= bool(spec.get("changes_geometry") or spec.get("changes_timing"))
            hdr_seen = bool(spec.get("produces_hdr"))
