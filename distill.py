import warnings
warnings.filterwarnings('ignore')
import argparse, yaml, copy
from ultralytics.models.yolo.detect.distill import DetectionDistiller
# from ultralytics.models.yolo.segment.distill import SegmentationDistiller
# from ultralytics.models.yolo.pose.distill import PoseDistiller
# from ultralytics.models.yolo.obb.distill import OBBDistiller

if __name__ == '__main__':
    param_dict = {
        # origin
        'model': '/root/ultralytics-yolo11-main/ultralytics/cfg/models/11/yolo11s-aaa10.yaml',
        'data':'/root/ultralytics-yolo11-main/dataset/data.yaml',
        'imgsz': 640,
        'epochs': 200,
        'batch': 32,
        'workers': 8,
        'cache': True,
        'optimizer': 'SGD',
        'device': '0',
        'close_mosaic': 20,
        # 'amp': False, # 如果蒸馏损失为nan，请把amp设置为False
        'project':'runs/distill',
        'name':'yolov8n-chsim-exp1',
        
        # distill
        'prune_model': False,
        'teacher_weights': '/root/ultralytics-yolo11-main/runs/train/exp13/weights/best.pt',
        'teacher_cfg': '/root/ultralytics-yolo11-main/ultralytics/cfg/models/11/yolo11s-C3k2-PConv.yaml',
        'kd_loss_type': 'logical',
        'kd_loss_decay': 'constant',
        
        'logical_loss_type': 'l2',
        'logical_loss_ratio': 1.0,
        
        'teacher_kd_layers': '16, 19, 22',
        'student_kd_layers': '26, 33, 40',
        'feature_loss_type': 'mgd',
        'feature_loss_ratio': 1.0
    }
    
    model = DetectionDistiller(overrides=param_dict)
    # model = SegmentationDistiller(overrides=param_dict)
    # model = PoseDistiller(overrides=param_dict)
    # model = OBBDistiller(overrides=param_dict)
    model.distill()