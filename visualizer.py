import cv2
import numpy as np
import os

class ResultVisualizer:

    def __init__(self, output_dir='./output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'comparisons'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'summary'), exist_ok=True)

    def save_single_comparison(self, result, index=0):
        original = result['original']
        processed = result['processed']
        gt = result.get('ground_truth')
        weather = result['weather']
        metrics_b = result['metrics_before']
        metrics_a = result['metrics_after']
        h, w = original.shape[:2]
        panels = [original, processed]
        labels = [f'Original ({weather})', f'Processed']
        metric_texts = [f"Edge:{metrics_b['edge_strength']:.1f} Contrast:{metrics_b['contrast']:.0f} SNR:{metrics_b['snr']:.1f}dB", f"Edge:{metrics_a['edge_strength']:.1f} Contrast:{metrics_a['contrast']:.0f} SNR:{metrics_a['snr']:.1f}dB"]
        if gt is not None:
            panels.append(gt)
            labels.append('Ground Truth (clear)')
            metric_texts.append(f"PSNR:{metrics_a.get('psnr', 0):.1f}dB SSIM:{metrics_a.get('ssim', 0):.3f}")
        n_panels = len(panels)
        edge_panels = []
        for panel in panels:
            gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
            magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
            edge_panels.append(cv2.cvtColor(magnitude, cv2.COLOR_GRAY2BGR))
        canvas_w = w * n_panels + 10 * (n_panels - 1)
        canvas_h = h * 2 + 80
        canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 40
        for i in range(n_panels):
            x_offset = i * (w + 10)
            canvas[30:30 + h, x_offset:x_offset + w] = panels[i]
            cv2.putText(canvas, labels[i], (x_offset + 5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(canvas, metric_texts[i], (x_offset + 5, 30 + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
            y_offset = 30 + h + 25
            canvas[y_offset:y_offset + h, x_offset:x_offset + w] = edge_panels[i]
        cv2.putText(canvas, 'Sobel Edge Detection (Lecture 4)', (5, 30 + h + 25 + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        true_weather = result.get('true_weather', weather)
        filename = f'{index:03d}_{true_weather}_classified_{weather}.png'
        filepath = os.path.join(self.output_dir, 'comparisons', filename)
        cv2.imwrite(filepath, canvas)
        print(f'  [저장] {filepath}')

    def save_all_results(self, results):
        if not results:
            print('[시각화] 결과가 없습니다.')
            return
        print(f"\n{'─' * 60}")
        print(f'시각화 결과 저장 ({len(results)}개)')
        print(f"{'─' * 60}")
        for i, result in enumerate(results):
            self.save_single_comparison(result, index=i)
        self._save_summary_chart(results)

    def _save_summary_chart(self, results):
        summary_lines = []
        summary_lines.append('=' * 60)
        summary_lines.append('Weather-Adaptive Pipeline - Results Summary')
        summary_lines.append('=' * 60)
        for weather in ['fog', 'rain', 'snow']:
            weather_results = [r for r in results if r.get('true_weather') == weather]
            if not weather_results:
                weather_results = [r for r in results if r['weather'] == weather]
            if weather_results:
                avg_imp = {}
                for key in ['edge_strength', 'contrast', 'snr']:
                    vals = [r['improvement'][key] for r in weather_results]
                    avg_imp[key] = np.mean(vals)
                summary_lines.append(f'\n[{weather.upper()}] ({len(weather_results)} images)')
                summary_lines.append(f"  Edge Strength: {avg_imp['edge_strength']:+.1f}%")
                summary_lines.append(f"  Contrast:      {avg_imp['contrast']:+.1f}%")
                summary_lines.append(f"  SNR:           {avg_imp['snr']:+.1f}%")
                psnr_results = [r for r in weather_results if r['metrics_after'].get('psnr') is not None]
                if psnr_results:
                    psnr_b = np.mean([r['metrics_before']['psnr'] for r in psnr_results])
                    psnr_a = np.mean([r['metrics_after']['psnr'] for r in psnr_results])
                    ssim_b = np.mean([r['metrics_before']['ssim'] for r in psnr_results])
                    ssim_a = np.mean([r['metrics_after']['ssim'] for r in psnr_results])
                    summary_lines.append(f'  PSNR:          {psnr_b:.2f} → {psnr_a:.2f} dB')
                    summary_lines.append(f'  SSIM:          {ssim_b:.3f} → {ssim_a:.3f}')
        correct = sum((1 for r in results if r.get('true_weather') and r.get('true_weather') == r['weather']))
        labeled = sum((1 for r in results if r.get('true_weather')))
        if labeled > 0:
            summary_lines.append(f"\n{'─' * 60}")
            summary_lines.append(f'Classification Accuracy: {correct}/{labeled} ({correct / labeled * 100:.1f}%)')
        summary_text = '\n'.join(summary_lines)
        print(summary_text)
        filepath = os.path.join(self.output_dir, 'summary', 'results_summary.txt')
        with open(filepath, 'w') as f:
            f.write(summary_text)
        print(f'\n[저장] {filepath}')