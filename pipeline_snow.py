import cv2
import numpy as np

class SnowRemovalPipeline:

    def __init__(self, blob_threshold=200, min_blob_size=3, max_blob_size=15):
        self.blob_threshold = blob_threshold
        self.min_blob_size = min_blob_size
        self.max_blob_size = max_blob_size

    def process(self, image):
        return self.process_with_steps(image)['final']

    def process_with_steps(self, image):
        steps = {}
        steps['0_input'] = image.copy()
        snow_mask = self._detect_snow_particles(image)
        steps['1_snow_mask'] = cv2.cvtColor(snow_mask, cv2.COLOR_GRAY2BGR)
        overlay = image.copy()
        overlay[snow_mask > 0] = [255, 0, 0]
        blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        steps['2_mask_overlay'] = blended
        desnowed = self._remove_snow_particles(image, snow_mask)
        steps['3_inpainted'] = desnowed.copy()
        enhanced = self._hsi_contrast_enhancement(desnowed)
        steps['4_hsi_enhanced'] = enhanced.copy()
        enhanced = self._apply_clahe(enhanced)
        steps['5_clahe'] = enhanced.copy()
        result = self._sharpen(enhanced)
        steps['6_sharpen'] = result.copy()
        steps['final'] = result
        return steps

    def _detect_snow_particles(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        local_mean = cv2.blur(gray, (31, 31))
        bright_mask = gray.astype(np.float64) > local_mean.astype(np.float64) + 30
        low_sat = hsv[:, :, 1] < 40
        high_val = hsv[:, :, 2] > 180
        snow_candidates = (bright_mask & low_sat & high_val).astype(np.uint8) * 255
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.min_blob_size, self.min_blob_size))
        snow_candidates = cv2.morphologyEx(snow_candidates, cv2.MORPH_OPEN, kernel_open)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(snow_candidates)
        snow_mask = np.zeros_like(snow_candidates)
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < self.max_blob_size ** 2:
                snow_mask[labels == i] = 255
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        snow_mask = cv2.dilate(snow_mask, kernel_dilate, iterations=1)
        return snow_mask

    def _remove_snow_particles(self, image, snow_mask):
        result = cv2.inpaint(image, snow_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        result = cv2.medianBlur(result, 3)
        return result

    def _hsi_contrast_enhancement(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float64)
        s = hsv[:, :, 1]
        s_enhanced = np.where(s > 20, np.minimum(s * 1.5, 255), s)
        hsv[:, :, 1] = s_enhanced
        v = hsv[:, :, 2] / 255.0
        gamma = 1.2
        v_corrected = np.power(v, gamma) * 255
        hsv[:, :, 2] = v_corrected
        result = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        return result

    def _apply_clahe(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _sharpen(self, image):
        gaussian = cv2.GaussianBlur(image, (0, 0), sigmaX=1.5)
        sharpened = cv2.addWeighted(image, 1.1, gaussian, -0.1, 0)
        return sharpened