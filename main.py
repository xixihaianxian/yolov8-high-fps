import cv2
import val
import tool
from pathlib import Path
from ultralytics import YOLO
import time
import draw

cap = cv2.VideoCapture(0)

class Detection:
    def __init__(self):
        self.model=val.load_model().to(device=tool.select_device())

    # 导出TensorRT引擎
    def export(self):
        root=Path()
        if len(list(root.glob("*.engine")))==0:
            path=tool.export_to_tensorrt(model=self.model)
            return path.get("engine_path")
        else:
            return next(root.glob("*.engine")).resolve()
    # 实时检测
    def real_time_detection(self):
        model=YOLO(self.export(),task="detect")
        # 检测摄像头是否打开成功！
        if not cap.isOpened():
            raise Exception(f"The camera cannot be opened.")
        else:
            prev_time = time.time()  # ← 记录上一帧时间
            while True:
                ret,frame=cap.read()
                if not ret:
                    raise Exception(f"Unable to get frame.")
                model_start=time.time()
                result=model.predict(frame)
                model_end=time.time()
                annotated_frame=frame
                # 计算 完整FPS
                curr_time = time.time()
                fps = 1 / (curr_time - prev_time)
                prev_time = curr_time
                # 计算 模型FPS
                model_fps = 1 / (model_end - model_start)
                cv2.putText(
                    annotated_frame,
                    f"Capture FPS: {fps:.1f}",
                    (10, 20),  # 左上角位置
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),  # 绿色
                    1,
                    cv2.LINE_AA
                )
                cv2.putText(
                    annotated_frame,
                    f"Model FPS: {model_fps:.1f}",
                    (200, 20),  # 左上角位置
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),  # 绿色
                    1,
                    cv2.LINE_AA
                )
                annotated_frame=draw.draw_box(annotated_frame,result)
                cv2.imshow(winname="detection",mat=annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        cap.release()
        cv2.destroyAllWindows()

if __name__=="__main__":
    detection=Detection()
    detection.real_time_detection()