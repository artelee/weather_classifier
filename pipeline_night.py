import cv2
import numpy as np

class NightEnhancementPipeline:

    def process(self, image):
        gamma = 0.4
        table = np.array([(i / 255.0) ** gamma * 255 for i in range(256)]).astype(np.uint8)
        result = cv2.LUT(image, table)
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        hsv2 = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float64)
        hsv2[:, :, 1] = np.minimum(hsv2[:, :, 1] * 1.2, 255)
        result = cv2.cvtColor(hsv2.astype(np.uint8), cv2.COLOR_HSV2BGR)
        gaussian = cv2.GaussianBlur(result, (0, 0), sigmaX=1.5)
        result = cv2.addWeighted(result, 1.1, gaussian, -0.1, 0)
        return result