from ultralytics import YOLO
import cv2
import os
import numpy as np
import glob

def evaluate_all():
    model = YOLO('yolo11n.pt')
    before_dir = 'D:/weather_classification/output/images/before'
    after_dir = 'D:/weather_classification/output/images/after'
    save_dir = 'D:/weather_classification/output/yolo_comparison'
    os.makedirs(save_dir, exist_ok=True)
    before_images = sorted(glob.glob(os.path.join(before_dir, '*.png')))
    if not before_images:
        print('output/images/before 에 이미지가 없습니다!')
        print('먼저 python main.py 를 실행하세요.')
        return
    total_conf_before = []
    total_conf_after = []
    total_count_before = []
    total_count_after = []
    for before_path in before_images:
        filename = os.path.basename(before_path)
        after_path = os.path.join(after_dir, filename)
        if not os.path.exists(after_path):
            continue
        img_before = cv2.imread(before_path)
        img_after = cv2.imread(after_path)
        results_before = model(img_before, verbose=False)[0]
        results_after = model(img_after, verbose=False)[0]
        confs_b = [float(box.conf) for box in results_before.boxes]
        confs_a = [float(box.conf) for box in results_after.boxes]
        avg_b = np.mean(confs_b) if confs_b else 0
        avg_a = np.mean(confs_a) if confs_a else 0
        total_conf_before.append(avg_b)
        total_conf_after.append(avg_a)
        total_count_before.append(len(confs_b))
        total_count_after.append(len(confs_a))
        img_b_plot = results_before.plot()
        img_a_plot = results_after.plot()
        h = min(img_b_plot.shape[0], img_a_plot.shape[0])
        w = min(img_b_plot.shape[1], img_a_plot.shape[1])
        comparison = np.hstack([cv2.resize(img_b_plot, (w, h)), cv2.resize(img_a_plot, (w, h))])
        cv2.imwrite(os.path.join(save_dir, f'yolo_{filename}'), comparison)
        print(f'[{filename}]')
        print(f'  전처리 전: {len(confs_b)}개 검출, 평균 conf {avg_b:.3f}')
        print(f'  전처리 후: {len(confs_a)}개 검출, 평균 conf {avg_a:.3f}')
    print(f'\n{'=' * 50}')
    print(f'YOLO 검출 비교 최종 요약')
    print(f'{'=' * 50}')
    print(f'평균 검출 개수: {np.mean(total_count_before):.1f} → {np.mean(total_count_after):.1f}')
    print(f'평균 confidence: {np.mean(total_conf_before):.3f} → {np.mean(total_conf_after):.3f}')
if __name__ == '__main__':
    evaluate_all()