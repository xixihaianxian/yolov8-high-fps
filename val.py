from ultralytics import YOLO
import os
from pathlib import Path
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import torch
import numpy as np
import cv2
import config
import yaml
from typing import Generator

# 登录yaml文件
def load_yaml(yaml_path:str=None):
    if yaml_path is None:
        yaml_path="./coco128.yaml"
        with open(yaml_path,"r",encoding="utf-8") as file:
            data=yaml.safe_load(file)
    return data

# 登录模型
def load_model(param_path:str=None):
    weight_root=Path("./train")
    # 如果没填写param_path
    if param_path is None:
        if weight_root.exists():
            weight_path=os.path.join(weight_root,"result","detection","weights","best.pt")
            param_path=weight_path
        else:
            raise NotADirectoryError(f"{weight_root} not exists!")
    else:
        pass # 不进行任何操作
    model=YOLO("yolov8m.yaml").load(param_path)
    return model

# 转换锚框形式
def transform_coordinates(xywh:torch.Tensor)->torch.Tensor:
    # 将xywh转移到cpu上
    if xywh.is_cuda:
        xywh=xywh.cpu()
    # xywh[:,0]=xywh[:,0]-xywh[:,2]/2
    # xywh[:,1]=xywh[:,1]-xywh[:,3]/2
    xywh=torch.stack(tensors=(xywh[:,0]-xywh[:,2]/2,xywh[:,1]-xywh[:,3]/2,xywh[:,2],xywh[:,3]),dim=1)
    return xywh

# 添加锚框
def add_anchors(anchor,cl):
    xy=(anchor[0],anchor[1])
    # 获取宽
    width=anchor[2]
    # 获取高
    height=anchor[3]
    # 颜色
    color=config.id_to_color.get(cl)
    return Rectangle(
        xy=xy,
        width=width,
        height=height,
        linewidth=2,
        fill=False,
        edgecolor=color
    )

# 绘制锚框
def draw_anchors(xywh:torch.Tensor,cls:torch.Tensor,image:np.ndarray,confs:Generator[float,float,float],save_path):
    """
    在图像上绘制锚框和类别置信度，并返回绘制后的图像（NumPy array, RGB 格式）。

    :param:
        xywh: 形状为 (N, 4) 的张量，表示 [x, y, w, h]
        cls: 形状为 (N,) 的张量，表示类别索引
        image: 原始图像，NumPy array，BGR 格式（OpenCV 默认）
        confs: 可迭代的置信度值（如 list 或 generator）
        save_path: 可选，保存路径

    :return:
        rendered_image: NumPy array，形状 (H, W, 3)，RGB 格式
    """
    # 图片格式转化
    image=cv2.cvtColor(image,code=cv2.COLOR_BGR2RGB)
    # 锚框
    xywh=transform_coordinates(xywh)
    if cls.is_cuda:
        cls=cls.cpu()
    # 类别
    cls=np.array(cls,dtype=np.int64)
    # 图片展示
    plt.figure()
    fig=plt.imshow(image)
    # 获取yaml数据
    data=load_yaml()
    for anchor,cl,conf in zip(xywh,cls,confs):
        fig.axes.add_patch(p=add_anchors(anchor,cl))
        fig.axes.text(
            x=anchor[0],
            y=anchor[1],
            s=f"{data.get('names')[cl]} {conf:.2f}",
            va="center",
            ha="center",
            fontsize=10,
            fontweight=500,
            color="White",
            bbox=dict(facecolor=config.id_to_color.get(cl), lw=0)
        )
    plt.axis("off")
    if save_path is not None:
        plt.savefig(save_path)
    plt.show()

# 检测单张图片
def detection_image(model:YOLO,image_path:str=None,save_dir:str=None,save:bool=False)->None:
    if image_path is None:
        image_path=Path("./cup.jpg") # 默认图片
    else:
        pass
    results=model.predict(image_path)
    # 如果save为真才保存
    if save_dir is None:
        save_dir="."
    else:
        # 目录不存在的话创建目录
        if not Path(save_dir).exists():
            Path(save_dir).mkdir()
    save_path=os.path.join(save_dir,f"{image_path.stem}_result.{image_path.suffix}")
    for result in results:
        # 获取锚框信息
        boxes=result.boxes
        xywh=boxes.xywh # 锚框坐标
        cls=boxes.cls
        orig_img=result.orig_img # 原始图片
        confs=boxes.conf # 排名第一的置信度
        # 绘制锚框
        if save:
            draw_anchors(xywh,cls,orig_img,confs,save_path)
        else:
            draw_anchors(xywh,cls,orig_img,confs,save_path=None)

if __name__=="__main__":
    yolo=load_model()
    detection_image(model=yolo,save=False)