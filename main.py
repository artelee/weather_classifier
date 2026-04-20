import cv2
import numpy as np
import os
import glob
from weather_classifier import WeatherClassifier
from pipeline_fog import FogRemovalPipeline
from pipeline_rain import RainRemovalPipeline
from pipeline_snow import SnowRemovalPipeline
from pipeline_night import NightEnhancementPipeline
from evaluator import QualityEvaluator
from visualizer import ResultVisualizer

class Config:
    ACDC_ROOT = './data/ACDC/rgb_anon_trainvaltest'
    DAWN_ROOT = './data/DAWN/images'
    OUTPUT_DIR = 'D:/weather_classification/output'
    WEATHER_DIRS = {'fog': 'rgb_anon/fog/train', 'rain': 'rgb_anon/rain/train', 'snow': 'rgb_anon/snow/train'}
    NORMAL_DIR = 'rgb_anon/fog'
    MAX_SAMPLES = None
    RESIZE = (1024, 512)

class WeatherAdaptivePipeline:

    def __init__(self, config=None):
        self.config = config or Config()
        self.classifier = WeatherClassifier
        self.pipelines = {'fog': FogRemovalPipeline(), 'rain': RainRemovalPipeline(), 'snow': SnowRemovalPipeline(), 'clear': None}
        self.evaluator = QualityEvaluator()
        self.visualizer = ResultVisualizer(self.config.OUTPUT_DIR)
        self.results = []

    def process_single(self, image, ground_truth=None):
        weather, features = self.classifier.classify(image)
        print(f'  [분류] 날씨: {weather}')
        print(f"         특징: contrast={features['contrast']:.2f}, saturation={features['saturation']:.2f}, hf_energy={features['hf_energy']:.4f}, bright_blob_ratio={features['bright_blob_ratio']:.4f}")
        metrics_before = self.evaluator.compute_metrics(image, ground_truth)
        pipeline = self.pipelines.get(weather)
        if pipeline:
            processed = pipeline.process(image)
            print(f'  [처리] {weather} 전처리 파이프라인 적용 완료')
        else:
            processed = image.copy()
            print(f'  [처리] 맑은 날씨 → 전처리 스킵')
        metrics_after = self.evaluator.compute_metrics(processed, ground_truth)
        improvement = self.evaluator.compute_improvement(metrics_before, metrics_after)
        result = {'weather': weather, 'features': features, 'original': image, 'processed': processed, 'ground_truth': ground_truth, 'metrics_before': metrics_before, 'metrics_after': metrics_after, 'improvement': improvement}
        save_dir = os.path.join(self.config.OUTPUT_DIR, 'images')
        os.makedirs(os.path.join(save_dir, 'before'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'after'), exist_ok=True)
        idx = len(self.results)
        cv2.imwrite(os.path.join(save_dir, 'before', f'{idx:03d}_{weather}.png'), image)
        cv2.imwrite(os.path.join(save_dir, 'after', f'{idx:03d}_{weather}.png'), processed)
        self.results.append(result)
        return result

    def process_dataset(self):
        print('=' * 60)
        print('날씨 적응형 영상 전처리 파이프라인')
        print('=' * 60)
        print('K-means 클러스터 학습 중...')
        labeled_data = []
        for weather_name, rel_path in self.config.WEATHER_DIRS.items():
            img_dir = os.path.join(self.config.ACDC_ROOT, rel_path)
            if not os.path.exists(img_dir):
                continue
            images = sorted(glob.glob(os.path.join(img_dir, '**', '*.png'), recursive=True))[:50]
            for img_path in images:
                img = cv2.imread(img_path)
                if img is not None:
                    if self.config.RESIZE:
                        img = cv2.resize(img, self.config.RESIZE)
                    labeled_data.append((img, weather_name))
        self.classifier.calibrate(labeled_data)
        for weather_name, rel_path in self.config.WEATHER_DIRS.items():
            if weather_name == 'night':
                continue
            img_dir = os.path.join(self.config.ACDC_ROOT, rel_path)
            if not os.path.exists(img_dir):
                print(f'\n[경고] {img_dir} 경로가 없습니다. 건너뜁니다.')
                continue
            images = sorted(glob.glob(os.path.join(img_dir, '**', '*.png'), recursive=True))
            if self.config.MAX_SAMPLES:
                images = images[:self.config.MAX_SAMPLES]
            print(f'\n{'─' * 60}')
            print(f'[{weather_name.upper()}] {len(images)}장 처리 시작')
            print(f'{'─' * 60}')
            for i, img_path in enumerate(images):
                print(f'\n  [{i + 1}/{len(images)}] {os.path.basename(img_path)}')
                img = cv2.imread(img_path)
                if img is None:
                    print(f'  [에러] 이미지 로드 실패')
                    continue
                if self.config.RESIZE:
                    img = cv2.resize(img, self.config.RESIZE)
                gt = self._load_corresponding_normal(img_path)
                result = self.process_single(img, gt)
                result['source_path'] = img_path
                result['true_weather'] = weather_name
        dawn_dir = self.config.ACDC_ROOT
        if os.path.exists(dawn_dir):
            dawn_mapping = {'foggy': 'fog', 'haze': 'fog', 'mist': 'fog', 'rain_storm': 'rain'}
            print(f'\n{'─' * 60}')
            print(f'[DAWN] 추가 데이터셋 처리')
            print(f'{'─' * 60}')
            for prefix, true_weather in dawn_mapping.items():
                images = sorted(glob.glob(os.path.join(dawn_dir, f'{prefix}-*.jpg')))
                if not images:
                    continue
                print(f'\n[{prefix.upper()}] {len(images)}장 처리')
                for i, img_path in enumerate(images):
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                    if self.config.RESIZE:
                        img = cv2.resize(img, self.config.RESIZE)
                    result = self.process_single(img)
                    result['source_path'] = img_path
                    result['true_weather'] = true_weather
        self._print_summary()
        self.visualizer.save_all_results(self.results)

    def _load_corresponding_normal(self, adverse_path):
        normal_path = os.path.normpath(adverse_path)
        normal_path = normal_path.replace(os.sep + 'train' + os.sep, os.sep + 'train_ref' + os.sep)
        normal_path = normal_path.replace(os.sep + 'val' + os.sep, os.sep + 'val_ref' + os.sep)
        normal_path = normal_path.replace(os.sep + 'test' + os.sep, os.sep + 'test_ref' + os.sep)
        normal_path = normal_path.replace('_rgb_anon.png', '_rgb_ref_anon.png')
        if os.path.exists(normal_path):
            gt = cv2.imread(normal_path)
            if gt is not None and self.config.RESIZE:
                gt = cv2.resize(gt, self.config.RESIZE)
            return gt
        return None

    def _print_summary(self):
        print('\n' + '=' * 60)
        print('최종 결과 요약')
        print('=' * 60)
        if self.results:
            correct = sum((1 for r in self.results if r.get('true_weather') == r['weather']))
            total = len(self.results)
            print(f'\n날씨 분류 정확도: {correct}/{total} ({correct / total * 100:.1f}%)')
        for weather in ['fog', 'rain', 'snow']:
            weather_results = [r for r in self.results if r.get('true_weather') == weather]
            if weather_results:
                avg_edge = np.mean([r['improvement']['edge_strength'] for r in weather_results])
                avg_contrast = np.mean([r['improvement']['contrast'] for r in weather_results])
                avg_snr = np.mean([r['improvement']['snr'] for r in weather_results])
                print(f'\n[{weather.upper()}] 평균 개선도:')
                print(f'  에지 강도: {avg_edge:+.1f}%')
                print(f'  대비:     {avg_contrast:+.1f}%')
                print(f'  SNR:      {avg_snr:+.2f} dB')
                psnr_results = [r for r in weather_results if r['metrics_after'].get('psnr') is not None]
                if psnr_results:
                    avg_psnr_before = np.mean([r['metrics_before']['psnr'] for r in psnr_results])
                    avg_psnr_after = np.mean([r['metrics_after']['psnr'] for r in psnr_results])
                    avg_ssim_before = np.mean([r['metrics_before']['ssim'] for r in psnr_results])
                    avg_ssim_after = np.mean([r['metrics_after']['ssim'] for r in psnr_results])
                    print(f'  PSNR:     {avg_psnr_before:.2f} → {avg_psnr_after:.2f}')
                    print(f'  SSIM:     {avg_ssim_before:.3f} → {avg_ssim_after:.3f}')

def demo_with_synthetic():
    print('=' * 60)
    print('데모 모드: 합성 날씨 이미지로 파이프라인 테스트')
    print('=' * 60)
    test_img_path = 'test_image.jpg'
    if os.path.exists(test_img_path):
        clear_img = cv2.imread(test_img_path)
    else:
        clear_img = np.random.randint(50, 200, (512, 1024, 3), dtype=np.uint8)
        clear_img[300:, :, :] = np.random.randint(40, 80, (212, 1024, 3), dtype=np.uint8)
    pipeline = WeatherAdaptivePipeline()
    print('\n[테스트 1] 합성 안개 이미지')
    fog_img = synthesize_fog(clear_img, intensity=0.7)
    result_fog = pipeline.process_single(fog_img, clear_img)
    print('\n[테스트 2] 합성 비 이미지')
    rain_img = synthesize_rain(clear_img, intensity=0.5)
    result_rain = pipeline.process_single(rain_img, clear_img)
    print('\n[테스트 3] 합성 눈 이미지')
    snow_img = synthesize_snow(clear_img, intensity=0.5)
    result_snow = pipeline.process_single(snow_img, clear_img)
    pipeline.visualizer.save_all_results(pipeline.results)
    pipeline._print_summary()

def synthesize_fog(image, intensity=0.6):
    A = 220
    t = 1.0 - intensity
    foggy = (image.astype(np.float64) * t + A * (1 - t)).clip(0, 255).astype(np.uint8)
    return foggy

def synthesize_rain(image, intensity=0.5):
    result = image.copy().astype(np.float64)
    h, w = result.shape[:2]
    result = result * (1 - intensity * 0.3) + 30 * intensity
    n_streaks = int(w * intensity * 0.3)
    for _ in range(n_streaks):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        length = np.random.randint(20, 60)
        thickness = np.random.randint(1, 3)
        x2 = x + np.random.randint(-5, 5)
        y2 = min(y + length, h - 1)
        cv2.line(result, (x, y), (x2, y2), (200, 200, 220), thickness)
    return result.clip(0, 255).astype(np.uint8)

def synthesize_snow(image, intensity=0.5):
    result = image.copy().astype(np.float64)
    h, w = result.shape[:2]
    result = result * (1 - intensity * 0.2) + 40 * intensity
    n_flakes = int(w * h * intensity * 0.001)
    for _ in range(n_flakes):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        r = np.random.randint(2, 6)
        cv2.circle(result, (x, y), r, (230, 230, 240), -1)
    return result.clip(0, 255).astype(np.uint8)
if __name__ == '__main__':
    if os.path.exists(Config.ACDC_ROOT):
        pipeline = WeatherAdaptivePipeline()
        pipeline.process_dataset()
    else:
        print('[알림] ACDC 데이터셋이 없습니다.')
        print(f'       {Config.ACDC_ROOT} 경로에 데이터셋을 배치하세요.')
        print(f'       다운로드: https://acdc.vision.ee.ethz.ch/')
        print(f'\n데모 모드로 실행합니다...\n')
        demo_with_synthetic()