import cv2
import numpy as np
from PIL import Image
import io
import matplotlib.pyplot as plt
import val
import config

id2name=val.load_yaml()["names"]
id2color=config.cv_id_to_color

def draw_box(image, result):
    boxes=result[0].boxes
    xyxy=boxes.xyxy
    confs=boxes.conf
    cls=boxes.cls
    for anchor, conf, cl in zip(xyxy,confs,cls):
        if conf > 0.6:
            bbox = anchor.cpu().numpy().astype(int)
            name=id2name[cl.item()]
            x1, y1, x2, y2 = bbox
            # 绘制边界框
            cv2.rectangle(img=image, pt1=(x1, y1), pt2=(x2, y2), color=id2color[cl.item()], thickness=2)
            text=f"{name} {conf:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale=0.8
            text_color=(255, 255, 255)
            thickness=1
            background=id2color[cl.item()]
            text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
            text_width,text_height=text_size
            bg_rect_pt1 = (x1-text_width//2, y1 - text_height//2 - 5)  # 矩形左上角
            bg_rect_pt2 = (x1 + text_width//2 + 5, y1+text_height//2)  # 矩形右下角
            # overlay = image.copy()
            cv2.rectangle(image, bg_rect_pt1, bg_rect_pt2, background, cv2.FILLED)
            # alpha = 0.6  # 透明度
            # cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
            cv2.putText(image, text, (x1-text_width//2, y1+5), font, font_scale, text_color, thickness, lineType=cv2.LINE_AA)
    return image

# 绘制关键点
def draw_keypoints(image, result, colors):
    for j, obj in enumerate(result.keypoints.cpu()):
        keypoints = obj.xy[j].tolist()
        conf = obj.conf[j].tolist()
        for i, (key, c) in enumerate(zip(keypoints, conf)):
            if i > len(colors):
                l = len(colors) - 1
            else:
                l = i
            if c > 0.5:
                cv2.circle(image, (int(key[0]), int(key[1])), 4, colors[l], thickness=-1, lineType=cv2.FILLED)
                cv2.putText(image, f"{i}", (int(key[0]), int(key[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[l], 1,
                            lineType=cv2.LINE_AA)
    return image

def plot_real_time(speed_model, speed_all, speed_win):
    plt.bar(['speed model'], speed_model)
    plt.text(0, 2, f'{speed_model[0]}', fontsize = 20)
    plt.bar(['speed'], speed_all)
    plt.text(1, 2, f'{speed_all[0]}', fontsize = 20)
    plt.yticks(range(0, 70))
    plt.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf)
    sp_im = cv2.resize(np.array(Image.open(buf).convert('RGB')), dsize=speed_win)
    plt.close()
    return sp_im