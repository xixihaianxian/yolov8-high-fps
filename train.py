from ultralytics import YOLO
from ultralytics.utils import SETTINGS
from pathlib import Path
import os
from loguru import logger
import argparse

SETTINGS["datasets_dir"]="./dataset"

# 登录模型
def load_model()->YOLO:
    model=YOLO("yolov8m.yaml").load("yolov8m.pt")
    return model

# 模型训练
def model_train(model:YOLO,name:str=None,project:str=None):
    if name is None:
        name="detection"
    if project is None:
        project = "train/result"
    result=model.train(
        data="./coco128.yaml",
        epochs=5, # 训练轮次
        batch=8, # batch_size
        imgsz=640, # 图片大小
        save=True, # 保存最终模型检测
        device=0, # 调用设备
        workers=8, # 线程数量
        name=name, # 训练运行的名称
        exist_ok=True,
        optimizer="AdamW", # 优化器
        lr0=0.001, # 初始学习率
        hsv_h=0.02, # 图像增强
        fliplr=0.5,
        mosaic=0.8,
        project=project
    )
    return result

# 模型验证
def verify(best_param_path:str=None,name:str=None,project:str=None):
    # 确认best param path
    if best_param_path is None:
        cwd=Path().cwd()
        param_path=Path(os.path.join(cwd,"train","result","detection","weights","best.pt"))
        if param_path.exists():
            model=YOLO(param_path)
        else:
            raise FileExistsError(f"Please train the model first!")
    else:
        model=YOLO(best_param_path)
    # 确认name
    if name is None:
        name="detection"
    # 确认project
    if project is None:
        project="val/result"
    metrics=model.val(
        data="./coco128.yaml",
        name=name,
        project=project,
        exist_ok=True,
        device=None, # cpu上测试
        plots=True,
        batch=16,
    )
    return metrics

def main():
    parser=argparse.ArgumentParser(description="model train or test!")
    parser.add_argument("-m","--mode",choices=["train","verify"],type=str,dest="model",required=True,default="train",help="Select train model or verify model!")
    # 非必填
    parser.add_argument("-n","--name",type=str,dest="name",help="Name of the training run!",default=None,required=False)
    # 非必填
    parser.add_argument("-p","--project",type=str,dest="project",help="Project directory name",required=False)
    # 非必填
    parser.add_argument("-bpp","--best-param-path",type=str,dest="best_param_path",help="Best param path!",default=None,required=False)
    # 非必填
    parser.add_argument("-l","--log",action="store_true",required=False,help="Whether to output logs",dest="log")
    args=parser.parse_args()
    # 执行逻辑
    if args.mode=="train":
        yolo=load_model()
        model_train(yolo,name=args.name,project=args.project)
    else:
        verify_metrics = verify(best_param_path=args.best_param_path,name=args.name,project=args.project)
        if args.log:
            logger.info(f"mAP50(B) is {verify_metrics.results_dict['metrics/mAP50(B)']}")
            logger.info(f"mAP50-95(B) is {verify_metrics.results_dict['metrics/mAP50-95(B)']}")

if __name__=="__main__":
    main()