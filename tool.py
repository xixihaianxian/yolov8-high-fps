from ultralytics import YOLO
import os
from pathlib import Path
from loguru import logger
import torch

def export_to_tensorrt(model:YOLO,
                       int8: bool = False,
                       half: bool = False,
                       optimize: bool = False,
                       **kwargs):
    """
    将模型导出为 TensorRT 引擎 (.engine) 文件。

    :param:
        model: 已加载的模型对象
        int8 (bool): 是否启用 INT8 量化
        half (bool): 是否使用 FP16 半精度，如果设置为False的话，就是FP32精度
        optimize (bool): 是否启用 TensorRT 额外优化，设置为True的话会延长模型的构建时间
        **kwargs: 其他传递给 model.export() 的参数（如 imgsz, batch 等）

    :return:
        dict: 包含导出文件路径的信息
            - 'engine_path': .engine 文件路径
            - 'onnx_path': .onnx 文件路径
    """
    root=Path()
    # 构造推理引擎
    model.export(
        format="engine",
        int8=int8,
        half=half,
        optimize=optimize,
        **kwargs,
    )
    engine_path=next(root.glob("*.engine"))
    onnx_path=next(root.glob("*.onnx"))
    if engine_path.exists():
        logger.info(f"{engine_path.stem}.engine构造完成!")
        return {
            "engine_path":engine_path.resolve(),
            "onnx_path":onnx_path.resolve(),
        }
    else:
        logger.error(f"{engine_path.stem}.engine构造失败!")
        raise FileNotFoundError(f"{engine_path.stem}.engine构造失败!")

# 选择设备
def select_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
if __name__=="__main__":
    pass