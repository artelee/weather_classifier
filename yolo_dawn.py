from ultralytics import YOLO
from weather_classifier import WeatherClassifier
from pipeline_fog import FogRemovalPipeline
from pipeline_rain import RainRemovalPipeline
from pipeline_snow import SnowRemovalPipeline
import cv2
import os
import numpy as np
import glob

def run():
    model = YOLO('yolo11n.pt')
    clf = WeatherClassifier()
    pipelines = {'fog': FogRemovalPipeline(), 'rain': RainRemovalPipeline(), 'snow': SnowRemovalPipeline()}
    save_dir = 'D:/weather_classification/output/dawn_comparison'
    os.makedirs(save_dir, exist_ok=True)
    patterns = {'rain_storm': 'D:/weather_classification/data/DAWN/images/rain_storm-*.jpg', 'foggy': 'D:/weather_classification/data/DAWN/images/foggy-*.jpg', 'haze': 'D:/weather_classification/data/DAWN/images/haze-*.jpg', 'mist': 'D:/weather_classification/data/DAWN/images/mist-*.jpg'}
    for category, pattern in patterns.items():
        images = sorted(glob.glob(pattern, recursive=True))[:5]
        print(f'\n{'=' * 50}')
        print(f'[{category.upper()}] {len(images)}장 테스트')
        print(f'{'=' * 50}')
        for img_path in images:
            filename = os.path.basename(img_path)
            img = cv2.imread(img_path)
            if img is None:
                continue
            weather, features = clf.classify(img)
            pipeline = pipelines.get(weather)
            if pipeline:
                processed = pipeline.process(img)
            else:
                processed = img.copy()
            res_before = model(img, verbose=False)[0]
            res_after = model(processed, verbose=False)[0]
            confs_b = [float(b.conf) for b in res_before.boxes]
            confs_a = [float(b.conf) for b in res_after.boxes]
            avg_b = np.mean(confs_b) if confs_b else 0
            avg_a = np.mean(confs_a) if confs_a else 0
            print(f'\n[{filename}] 분류: {weather}')
            print(f'  전처리 전: {len(confs_b)}개, conf {avg_b:.3f}')
            print(f'  전처리 후: {len(confs_a)}개, conf {avg_a:.3f}')
            plot_b = res_before.plot()
            plot_a = res_after.plot()
            h = min(plot_b.shape[0], plot_a.shape[0])
            w = min(plot_b.shape[1], plot_a.shape[1])
            comparison = np.hstack([cv2.resize(plot_b, (w, h)), cv2.resize(plot_a, (w, h))])
            cv2.imwrite(os.path.join(save_dir, f'dawn_{filename}'), comparison)
if __name__ == '__main__':
    run()