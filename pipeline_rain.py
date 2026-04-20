import cv2
import numpy as np

class RainRemovalPipeline:

    def __init__(self, median_ksize=5, clahe_clip=2.5):
        self.median_ksize = median_ksize
        self.clahe_clip = clahe_clip

    def process(self, image):
        return self.process_with_steps(image)['final']

    def process_with_steps(self, image):
        steps = {}
        steps['0_input'] = image.copy()
        rain_mask = self._detect_rain_streaks(image)
        mask_bgr = cv2.cvtColor(rain_mask, cv2.COLOR_GRAY2BGR)
        steps['1_rain_mask'] = mask_bgr
        overlay = image.copy()
        overlay[rain_mask > 0] = [0, 0, 255]
        blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        steps['2_mask_overlay'] = blended
        derained_fft = self._directional_fft_filter(image, rain_mask)
        steps['3_fft_filtered'] = derained_fft.copy()
        derained = self._apply_median_filter(derained_fft)
        steps['4_median'] = derained.copy()
        enhanced = self._enhance_contrast(derained)
        steps['5_clahe'] = enhanced.copy()
        result = self._sharpen(enhanced)
        steps['6_sharpen'] = result.copy()
        steps['final'] = result
        return steps

    def _detect_rain_streaks(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        vertical_dominant = np.abs(sobel_y) > np.abs(sobel_x) * 1.5
        local_mean = cv2.blur(gray, (21, 21))
        bright = gray.astype(np.float64) > local_mean.astype(np.float64) + 15
        rain_mask = (vertical_dominant & bright).astype(np.uint8) * 255
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))
        rain_mask = cv2.morphologyEx(rain_mask, cv2.MORPH_CLOSE, kernel_v)
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        rain_mask = cv2.morphologyEx(rain_mask, cv2.MORPH_OPEN, kernel_small)
        return rain_mask

    def _directional_fft_filter(self, image, rain_mask):
        result = image.copy()
        for c in range(3):
            channel = image[:, :, c].astype(np.float64)
            f = np.fft.fft2(channel)
            fshift = np.fft.fftshift(f)
            h, w = channel.shape
            cy, cx = (h // 2, w // 2)
            mask = np.ones((h, w), dtype=np.float64)
            band_width = 3
            for dy in range(-band_width, band_width + 1):
                if cy + dy < 0 or cy + dy >= h:
                    continue
                row = cy + dy
                for x_idx in range(w):
                    dist_from_center = abs(x_idx - cx)
                    if dist_from_center > w // 8:
                        attenuation = 1.0 - 0.7 * np.exp(-dy ** 2 / (2 * band_width ** 2))
                        mask[row, x_idx] *= attenuation
            fshift_filtered = fshift * mask
            f_ishift = np.fft.ifftshift(fshift_filtered)
            result_channel = np.abs(np.fft.ifft2(f_ishift))
            result[:, :, c] = np.clip(result_channel, 0, 255).astype(np.uint8)
        return result

    def _apply_median_filter(self, image):
        return cv2.medianBlur(image, self.median_ksize)

    def _enhance_contrast(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _sharpen(self, image):
        gaussian = cv2.GaussianBlur(image, (0, 0), sigmaX=1.5)
        sharpened = cv2.addWeighted(image, 1.1, gaussian, -0.1, 0)
        return sharpened