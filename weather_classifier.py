import cv2
import numpy as np
from scipy import stats

class WeatherClassifier:

    def __init__(self, method='rule_based'):
        self.method = method
        self.kmeans_centers = None
        self.kmeans_labels = None

    def extract_features(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        features = {}
        features['brightness_mean'] = np.mean(gray)
        features['brightness_std'] = np.std(gray)
        features['brightness_skew'] = float(stats.skew(gray.ravel()))
        p5, p95 = np.percentile(gray, [5, 95])
        features['contrast'] = float(p95 - p5)
        s_channel = hsv[:, :, 1].astype(np.float64)
        features['saturation'] = np.mean(s_channel)
        features['saturation_std'] = np.std(s_channel)
        features['low_saturation_ratio'] = float(np.mean(s_channel < 30))
        fft_features = self._compute_fft_features(gray)
        features.update(fft_features)
        morph_features = self._compute_morphology_features(gray)
        features.update(morph_features)
        v_channel = hsv[:, :, 2]
        s_channel_raw = hsv[:, :, 1]
        snow_ground_ratio = float(np.mean((v_channel > 200) & (s_channel_raw < 30)))
        features['snow_ground_ratio'] = snow_ground_ratio
        fog_features = self._compute_fog_features(image, gray)
        features.update(fog_features)
        return features

    def _compute_fft_features(self, gray):
        f = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(f)
        magnitude = np.log1p(np.abs(fshift))
        h, w = magnitude.shape
        cy, cx = (h // 2, w // 2)
        r_threshold = min(h, w) // 4
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        total_energy = np.sum(magnitude)
        hf_energy = np.sum(magnitude[dist > r_threshold])
        hf_ratio = hf_energy / (total_energy + 1e-08)
        vertical_band = magnitude[cy - 5:cy + 5, :]
        diagonal_band = np.diag(magnitude)
        vertical_energy = np.mean(vertical_band) if vertical_band.size > 0 else 0
        total_mean = np.mean(magnitude)
        directional_ratio = vertical_energy / (total_mean + 1e-08)
        return {'hf_energy': float(hf_ratio), 'directional_ratio': float(directional_ratio)}

    def _compute_morphology_features(self, gray):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        diff = cv2.absdiff(gray, opened)
        bright_blob_ratio = float(np.mean(diff > 20))
        bright_blob_intensity = float(np.mean(diff))
        return {'bright_blob_ratio': bright_blob_ratio, 'bright_blob_intensity': bright_blob_intensity}

    def _compute_fog_features(self, image, gray):
        min_channel = np.min(image, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        dark = cv2.erode(min_channel, kernel)
        dark_channel_mean = float(np.mean(dark))
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        edge_density = float(np.mean(sobel_mag > 30))
        h, w = gray.shape
        ph, pw = (16, 16)
        h_crop = h // ph * ph
        w_crop = w // pw * pw
        g = gray[:h_crop, :w_crop].astype(np.float64)
        patches = g.reshape(h_crop // ph, ph, w_crop // pw, pw).swapaxes(1, 2)
        patch_std = patches.reshape(-1, ph * pw).std(axis=1)
        local_contrast_var = float(np.std(patch_std))
        return {'dark_channel_mean': dark_channel_mean, 'edge_density': edge_density, 'local_contrast_var': local_contrast_var}

    def classify(self, image):
        features = self.extract_features(image)
        if self.method == 'rule_based':
            weather = self._classify_rule_based(features)
        elif self.method == 'kmeans':
            weather = self._classify_kmeans(features)
        else:
            weather = self._classify_rule_based(features)
        return (weather, features)

    def _classify_rule_based(self, features):
        score_fog = 0
        score_rain = 0
        score_snow = 0
        if features['contrast'] > 195:
            score_rain += 4
        elif features['contrast'] > 180:
            score_rain += 3
        elif features['contrast'] < 155:
            score_fog += 3
        if features['brightness_mean'] < 105:
            score_rain += 4
        elif features['brightness_mean'] < 115:
            score_rain += 3
        elif features['brightness_mean'] > 122:
            score_fog += 1
            score_snow += 1
        if features['saturation'] > 30:
            score_rain += 3
        elif features['saturation'] > 24:
            score_rain += 2
        elif features['saturation'] < 20:
            score_snow += 2
            score_fog += 1
        if features['bright_blob_ratio'] > 0.07:
            score_snow += 4
        elif features['bright_blob_ratio'] > 0.05:
            score_snow += 2
        elif features['bright_blob_ratio'] < 0.025:
            score_fog += 3
        if features['low_saturation_ratio'] > 0.85:
            score_snow += 3
        elif features['low_saturation_ratio'] > 0.75:
            score_snow += 1
            score_fog += 1
        elif features['low_saturation_ratio'] < 0.55:
            score_rain += 3
        elif features['low_saturation_ratio'] < 0.65:
            score_rain += 1
        if features['snow_ground_ratio'] > 0.15:
            score_snow += 3
        elif features['snow_ground_ratio'] > 0.08:
            score_snow += 1
        if features.get('dark_channel_mean', 0) > 105:
            score_fog += 4
        elif features.get('dark_channel_mean', 0) > 95:
            score_fog += 2
        if features.get('edge_density', 0) < 0.18:
            score_fog += 4
        elif features.get('edge_density', 0) > 0.3:
            score_snow += 2
        if features.get('local_contrast_var', 0) < 9:
            score_fog += 3
        elif features.get('local_contrast_var', 0) > 11:
            score_rain += 1
            score_snow += 1
        if features.get('directional_ratio', 0) > 1.3:
            score_rain += 3
        elif features.get('directional_ratio', 0) > 1.1:
            score_rain += 1
        scores = {'fog': score_fog, 'rain': score_rain, 'snow': score_snow}
        return max(scores, key=scores.get)

    def _classify_kmeans(self, features):
        if self.kmeans_centers is None:
            print('  [경고] K-means 미학습 → rule_based로 폴백')
            return self._classify_rule_based(features)
        feature_vec = np.array([features['contrast'] / 255.0, features['brightness_mean'] / 255.0, features['saturation'] / 255.0, features['bright_blob_ratio'] * 10, features['low_saturation_ratio']])
        distances = np.linalg.norm(self.kmeans_centers - feature_vec, axis=1)
        cluster_idx = np.argmin(distances)
        return self.kmeans_labels[cluster_idx]

    def calibrate(self, labeled_data):
        from collections import defaultdict
        weather_features = defaultdict(list)
        for image, label in labeled_data:
            features = self.extract_features(image)
            vec = [features['contrast'] / 255.0, features['brightness_mean'] / 255.0, features['saturation'] / 255.0, features['bright_blob_ratio'] * 10, features['low_saturation_ratio']]
            weather_features[label].append(vec)
        labels = []
        centers = []
        for label, vecs in weather_features.items():
            labels.append(label)
            centers.append(np.mean(vecs, axis=0))
        self.kmeans_labels = labels
        self.kmeans_centers = np.array(centers)
        print(f'[K-means] {len(labels)}개 날씨 클러스터 학습 완료: {labels}')