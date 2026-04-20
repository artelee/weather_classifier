import cv2
import glob
import numpy as np
from weather_classifier import WeatherClassifier
clf = WeatherClassifier()
sources = {'fog': ['./data/ACDC/rgb_anon_trainvaltest/rgb_anon/fog/train/**/*.png', './data/DAWN/images/foggy-*.jpg', './data/DAWN/images/haze-*.jpg', './data/DAWN/images/mist-*.jpg'], 'rain': ['./data/ACDC/rgb_anon_trainvaltest/rgb_anon/rain/train/**/*.png', './data/DAWN/images/rain_storm-*.jpg'], 'snow': ['./data/ACDC/rgb_anon_trainvaltest/rgb_anon/snow/train/**/*.png']}
total_correct = 0
total_images = 0
for weather, patterns in sources.items():
    images = []
    for p in patterns:
        images += glob.glob(p, recursive=True)
    correct = 0
    classified = {'fog': 0, 'rain': 0, 'snow': 0, 'clear': 0}
    contrasts = []
    low_sats = []
    blobs = []
    dark_channels = []
    edge_densities = []
    local_vars = []
    dirratios = []
    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (1024, 512))
        result, features = clf.classify(img)
        classified[result] += 1
        if result == weather:
            correct += 1
        contrasts.append(features['contrast'])
        low_sats.append(features['low_saturation_ratio'])
        blobs.append(features['bright_blob_ratio'])
        dark_channels.append(features.get('dark_channel_mean', 0))
        edge_densities.append(features.get('edge_density', 0))
        local_vars.append(features.get('local_contrast_var', 0))
        dirratios.append(features.get('directional_ratio', 0))
    total = len(images)
    total_correct += correct
    total_images += total
    print(f'\n=== {weather.upper()} ({total}장) ===')
    print(f'  contrast:  {np.mean(contrasts):.1f} ± {np.std(contrasts):.1f}')
    print(f'  low_sat:   {np.mean(low_sats):.3f} ± {np.std(low_sats):.3f}')
    print(f'  blob:      {np.mean(blobs):.4f} ± {np.std(blobs):.4f}')
    print(f'  dark_ch:   {np.mean(dark_channels):.1f} ± {np.std(dark_channels):.1f}')
    print(f'  edge_den:  {np.mean(edge_densities):.4f} ± {np.std(edge_densities):.4f}')
    print(f'  local_var: {np.mean(local_vars):.1f} ± {np.std(local_vars):.1f}')
    print(f'  dir_ratio: {np.mean(dirratios):.4f} ± {np.std(dirratios):.4f}')
    print(f"  분류: fog={classified['fog']}, rain={classified['rain']}, snow={classified['snow']}, clear={classified['clear']}")
    print(f'  정확도: {correct}/{total} ({correct / total * 100:.1f}%)')
print(f"\n{'=' * 50}")
print(f'전체 정확도: {total_correct}/{total_images} ({total_correct / total_images * 100:.1f}%)')