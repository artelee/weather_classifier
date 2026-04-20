import cv2
import numpy as np

class FogRemovalPipeline:

    def __init__(self, patch_size=15, top_percent=0.001, omega=0.5, t_min=0.3):
        self.patch_size = patch_size
        self.top_percent = top_percent
        self.omega = omega
        self.t_min = t_min

    def process(self, image):
        return self.process_with_steps(image)['final']

    def process_with_steps(self, image):
        steps = {}
        steps['0_input'] = image.copy()
        min_channel = np.min(image, axis=2)
        kernel_dc = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        dark = cv2.erode(min_channel, kernel_dc)
        dark_vis = cv2.applyColorMap(dark, cv2.COLORMAP_JET)
        steps['1_dark_channel'] = dark_vis
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        steps['2_clahe'] = result.copy()
        gamma = 1.3
        table = np.array([(i / 255.0) ** gamma * 255 for i in range(256)]).astype(np.uint8)
        result = cv2.LUT(result, table)
        steps['3_gamma'] = result.copy()
        hsv2 = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float64)
        hsv2[:, :, 1] = np.minimum(hsv2[:, :, 1] * 1.3, 255)
        result = cv2.cvtColor(hsv2.astype(np.uint8), cv2.COLOR_HSV2BGR)
        steps['4_saturation_boost'] = result.copy()
        gaussian = cv2.GaussianBlur(result, (0, 0), sigmaX=2)
        result = cv2.addWeighted(result, 1.1, gaussian, -0.1, 0)
        steps['5_unsharp'] = result.copy()
        steps['final'] = result
        return steps

    def _get_dark_channel(self, image):
        min_channel = np.min(image, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.patch_size, self.patch_size))
        dark = cv2.erode(min_channel, kernel)
        return dark

    def _estimate_atmosphere(self, image, dark_channel):
        h, w = dark_channel.shape
        n_pixels = h * w
        n_top = max(int(n_pixels * self.top_percent), 1)
        flat_dark = dark_channel.ravel()
        top_indices = np.argsort(flat_dark)[-n_top:]
        flat_image = image.reshape(-1, 3)
        top_pixels = flat_image[top_indices]
        atmosphere = top_pixels[np.argmax(np.sum(top_pixels, axis=1))]
        return atmosphere

    def _estimate_transmission(self, image, atmosphere):
        normalized = image / (atmosphere + 1e-08)
        dark_normalized = self._get_dark_channel(normalized)
        transmission = 1.0 - self.omega * dark_normalized
        transmission = np.maximum(transmission, self.t_min)
        return transmission

    def _refine_transmission(self, gray_guide, transmission):
        src = (transmission * 255).astype(np.uint8)
        refined = cv2.bilateralFilter(src, d=9, sigmaColor=75, sigmaSpace=75)
        return refined.astype(np.float64) / 255.0

    def _recover_scene(self, image, transmission, atmosphere):
        t = transmission[:, :, np.newaxis]
        A = atmosphere[np.newaxis, np.newaxis, :]
        recovered = (image - A) / np.maximum(t, self.t_min) + A
        recovered = np.clip(recovered, 0, 1)
        return recovered

    def _post_process(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        gaussian = cv2.GaussianBlur(result, (0, 0), sigmaX=2)
        result = cv2.addWeighted(result, 1.1, gaussian, -0.1, 0)
        return result