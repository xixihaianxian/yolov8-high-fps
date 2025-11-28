import cv2
import val
import tool
from pathlib import Path
from ultralytics import YOLO
import time
import draw
import queue
import threading
import collections

cap = cv2.VideoCapture(0)

class Detection:
    def __init__(self):
        # 检测摄像头是否打开成功！
        if not cap.isOpened():
            raise Exception(f"The camera cannot be opened.")
        self.model=val.load_model().to(device=tool.select_device())
        self.frame_queue=queue.Queue(maxsize=1) # 只保留最新帧
        self.fps_history = collections.deque(maxlen=10)  # 用于平滑完整 FPS
        self.model_fps_history = collections.deque(maxlen=10)  # 用于平滑模型 FPS
        self.running=True
        self.result_frame=None
    # 导出TensorRT引擎
    def export(self):
        root=Path()
        if len(list(root.glob("*.engine")))==0:
            path=tool.export_to_tensorrt(model=self.model)
            return path.get("engine_path")
        else:
            return next(root.glob("*.engine")).resolve()
    # 摄像头读取进程
    def capture_frames(self):
        while self.running:
            ret,frame=cap.read()
            if not ret:
                raise Exception(f"Unable to get frame.")
            if self.frame_queue.full():
                try:
                    frame=self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put(frame)
    # 推理线程
    def inference_loop(self):
        model = YOLO(self.export(), task="detect")
        prev_time = time.time()  # ← 记录上一帧时间
        while self.running:
            try:
                frame=self.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            # 模型计算开始时间
            model_start = time.time()
            result = model.predict(frame)
            # 模型计算结束时间
            model_end = time.time()
            # 绘制结果
            annotated_frame = draw.draw_box(frame, result)
            # 计算完整的FPS
            curr_time = time.time()
            frame_interval=curr_time-prev_time
            prev_time = curr_time
            # 模型推理的FPS
            model_interval  = model_end-model_start
            # 累积时间间隔
            if frame_interval > 0.001:
                self.fps_history.append(frame_interval)
                self.model_fps_history.append(model_interval)
            # 计算平均帧
            avg_fps = 1 / (sum(self.fps_history) / len(self.fps_history)) if self.fps_history else 0
            avg_model_fps = 1 / (sum(self.model_fps_history) / len(self.model_fps_history)) if self.model_fps_history else 0
            # FPS展示
            cv2.putText(
                annotated_frame,
                f"Capture FPS: {avg_fps:.1f}",
                (10, 20),  # 左上角位置
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),  # 绿色
                1,
                cv2.LINE_AA
            )
            cv2.putText(
                annotated_frame,
                f"Model FPS: {avg_model_fps:.1f}",
                (200, 20),  # 左上角位置
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),  # 绿色
                1,
                cv2.LINE_AA
            )
            self.result_frame=annotated_frame
    # 实时检测
    def real_time_detection(self):
        capture_thread=threading.Thread(target=self.capture_frames,daemon=True)
        inference_thread=threading.Thread(target=self.inference_loop,daemon=True)

        # 线程启动
        capture_thread.start()
        inference_thread.start()

        while self.running:
            if self.result_frame is not None:
                cv2.imshow("detection", self.result_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.running = False
        capture_thread.join(timeout=1)
        inference_thread.join(timeout=1)
        cv2.destroyAllWindows()
        cap.release()

if __name__=="__main__":
    detection=Detection()
    detection.real_time_detection()