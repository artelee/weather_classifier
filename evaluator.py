import cv2
import numpy as np

class QualityEvaluator:

    def compute_metrics(self, image, ground_truth=None):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        metrics = {}
        metrics['edge_strength'] = self._compute_edge_strength(gray)
        metrics['contrast'] = self._compute_contrast(gray)
        metrics['snr'] = self._compute_snr(gray)
        metrics['brightness_mean'] = float(np.mean(gray))
        metrics['brightness_std'] = float(np.std(gray))
        if ground_truth is not None:
            gt_gray = cv2.cvtColor(ground_truth, cv2.COLOR_BGR2GRAY)
            metrics['psnr'] = self._compute_psnr(image, ground_truth)
            metrics['ssim'] = self._compute_ssim(gray, gt_gray)
        else:
            metrics['psnr'] = None
            metrics['ssim'] = None
        return metrics

    def compute_improvement(self, before, after):
        improvement = {}
        for key in ['edge_strength', 'contrast', 'snr']:
            if before[key] > 0:
                improvement[key] = (after[key] - before[key]) / before[key] * 100
            else:
                improvement[key] = 0.0
        return improvement

    def _compute_edge_strength(self, gray):
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        return float(np.mean(magnitude))

    def _compute_contrast(self, gray):
        p5, p95 = np.percentile(gray, [5, 95])
        return float(p95 - p5)

    def _compute_snr(self, gray):
        signal = float(np.mean(gray))
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        noise = float(np.std(laplacian))
        if noise > 0:
            snr = 20 * np.log10(signal / noise)
        else:
            snr = float('inf')
        return snr

    def _compute_psnr(self, image, ground_truth):
        mse = np.mean((image.astype(np.float64) - ground_truth.astype(np.float64)) ** 2)
        if mse == 0:
            return float('inf')
        return float(10 * np.log10(255.0 ** 2 / mse))

    def _compute_ssim(self, gray1, gray2):
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        img1 = gray1.astype(np.float64)
        img2 = gray2.astype(np.float64)
        mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
        ssim_map = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return float(np.mean(ssim_map))