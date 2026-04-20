import os
import glob
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from weather_classifier import WeatherClassifier
from pipeline_fog import FogRemovalPipeline
from pipeline_rain import RainRemovalPipeline
from pipeline_snow import SnowRemovalPipeline
DISPLAY_SIZE = (640, 360)
PROCESS_SIZE = (1024, 512)
YOLO_MODEL_PATH = 'yolo26m.pt'
YOLO_CONF_THRESHOLD = 0.25
WEATHER_COLOR = {'fog': '#7a9bbf', 'rain': '#4a6fa5', 'snow': '#c0c8d4', 'clear': '#f2b94c'}

class WeatherApp:

    def __init__(self, root):
        self.root = root
        self.root.title('Weather Adaptive Preprocessing')
        self.root.geometry('1400x780')
        self.root.configure(bg='#1e1e1e')
        self.classifier = WeatherClassifier()
        self.pipelines = {'fog': FogRemovalPipeline(), 'rain': RainRemovalPipeline(), 'snow': SnowRemovalPipeline(), 'clear': None}
        self.image_paths = []
        self.current_idx = -1
        self.current_original = None
        self.current_processed = None
        self.current_weather = None
        self.save_dir = None
        self.yolo_model = None
        self.yolo_enabled = tk.BooleanVar(value=False)
        self._build_ui()

    def _build_ui(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TButton', padding=6)
        style.configure('TLabel', background='#1e1e1e', foreground='#eaeaea')
        style.configure('Header.TLabel', font=('Segoe UI', 11, 'bold'))
        top = tk.Frame(self.root, bg='#1e1e1e')
        top.pack(fill='x', padx=12, pady=10)
        ttk.Button(top, text='폴더 선택', command=self.on_select_folder).pack(side='left', padx=4)
        ttk.Button(top, text='파일 선택', command=self.on_select_files).pack(side='left', padx=4)
        ttk.Button(top, text='이전', command=self.on_prev).pack(side='left', padx=4)
        ttk.Button(top, text='다음', command=self.on_next).pack(side='left', padx=4)
        ttk.Button(top, text='현재 결과 저장', command=self.on_save_current).pack(side='left', padx=4)
        ttk.Button(top, text='발표용 저장', command=self.on_save_presentation).pack(side='left', padx=4)
        ttk.Button(top, text='전체 일괄 처리/저장', command=self.on_batch_process).pack(side='left', padx=4)
        ttk.Button(top, text='단계별 시각화', command=self.on_show_steps).pack(side='left', padx=4)
        self.yolo_check = ttk.Checkbutton(top, text='YOLO 검출 비교', variable=self.yolo_enabled, command=self.on_toggle_yolo)
        self.yolo_check.pack(side='left', padx=10)
        self.folder_label = ttk.Label(top, text='폴더: (미선택)', style='TLabel')
        self.folder_label.pack(side='left', padx=16)
        self.weather_badge = tk.Label(top, text='weather: -', bg='#333', fg='#fff', font=('Segoe UI', 11, 'bold'), padx=12, pady=4)
        self.weather_badge.pack(side='right', padx=4)
        mid = tk.Frame(self.root, bg='#1e1e1e')
        mid.pack(fill='both', expand=True, padx=12, pady=6)
        left = tk.Frame(mid, bg='#1e1e1e')
        left.pack(side='left', fill='both', expand=True)
        self.before_title = ttk.Label(left, text='Before (Original)', style='Header.TLabel')
        self.before_title.pack(anchor='w')
        self.before_canvas = tk.Label(left, bg='#000', bd=0)
        self.before_canvas.pack(fill='both', expand=True, pady=4)
        right = tk.Frame(mid, bg='#1e1e1e')
        right.pack(side='left', fill='both', expand=True, padx=(12, 0))
        self.after_title = ttk.Label(right, text='After (Processed)', style='Header.TLabel')
        self.after_title.pack(anchor='w')
        self.after_canvas = tk.Label(right, bg='#000', bd=0)
        self.after_canvas.pack(fill='both', expand=True, pady=4)
        bottom = tk.Frame(self.root, bg='#1e1e1e')
        bottom.pack(fill='x', padx=12, pady=8)
        self.feature_label = ttk.Label(bottom, text='features: -', style='TLabel', font=('Consolas', 9))
        self.feature_label.pack(anchor='w')
        self.progress = ttk.Progressbar(bottom, mode='determinate')
        self.progress.pack(fill='x', pady=4)
        self.status = ttk.Label(bottom, text='폴더를 선택하세요.', style='TLabel')
        self.status.pack(anchor='w')
        self.root.bind('<Left>', lambda e: self.on_prev())
        self.root.bind('<Right>', lambda e: self.on_next())

    def on_select_folder(self):
        folder = filedialog.askdirectory(title='이미지 폴더 선택')
        if not folder:
            return
        paths = []
        for ext in ('*.png', '*.jpg', '*.jpeg', '*.bmp'):
            paths.extend(glob.glob(os.path.join(folder, '**', ext), recursive=True))
        paths = sorted(paths)
        if not paths:
            messagebox.showwarning('알림', '이미지 파일을 찾지 못했습니다.')
            return
        self.image_paths = paths
        self.current_idx = 0
        self.folder_label.config(text=f'폴더: {folder}  ({len(paths)}장)')
        self.save_dir = os.path.join(folder, '_processed')
        self._process_current()

    def on_select_files(self):
        paths = filedialog.askopenfilenames(title='이미지 파일 선택 (여러 장 가능)', filetypes=[('이미지', '*.png *.jpg *.jpeg *.bmp'), ('모든 파일', '*.*')])
        if not paths:
            return
        self.image_paths = list(paths)
        self.current_idx = 0
        parent = os.path.dirname(self.image_paths[0])
        self.folder_label.config(text=f'파일: {len(self.image_paths)}장 선택됨  (기준 폴더: {parent})')
        self.save_dir = os.path.join(parent, '_processed')
        self._process_current()

    def on_prev(self):
        if not self.image_paths:
            return
        self.current_idx = (self.current_idx - 1) % len(self.image_paths)
        self._process_current()

    def on_next(self):
        if not self.image_paths:
            return
        self.current_idx = (self.current_idx + 1) % len(self.image_paths)
        self._process_current()

    def on_save_current(self):
        if self.current_processed is None:
            messagebox.showinfo('알림', '저장할 결과가 없습니다.')
            return
        os.makedirs(self.save_dir, exist_ok=True)
        base = os.path.basename(self.image_paths[self.current_idx])
        name, ext = os.path.splitext(base)
        out_path = os.path.join(self.save_dir, f'{name}_{self.current_weather}{ext}')
        cv2.imwrite(out_path, self.current_processed)
        self.status.config(text=f'저장됨: {out_path}')

    def on_save_presentation(self):
        if self.current_original is None or self.current_processed is None:
            messagebox.showinfo('알림', '먼저 이미지를 선택하세요.')
            return
        weather = self.current_weather
        src_path = self.image_paths[self.current_idx]
        base = os.path.splitext(os.path.basename(src_path))[0]
        kor = {'fog': '안개', 'rain': '비', 'snow': '눈', 'clear': '맑음'}.get(weather, weather)
        left_label = f'{kor} 분류 입력 ({weather})'
        right_label = f'{kor} 전처리 결과'
        combined = self._make_presentation_image(self.current_original, self.current_processed, left_label, right_label)
        out_dir = os.path.join(os.path.dirname(src_path), '_presentation')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'{weather}_{base}.png')
        cv2.imwrite(out_path, combined)
        self.status.config(text=f'발표용 저장: {out_path}')
        messagebox.showinfo('저장 완료', f'저장 경로:\n{out_path}')

    def _make_presentation_image(self, left_bgr, right_bgr, left_text, right_text):
        h = min(left_bgr.shape[0], right_bgr.shape[0])
        w = min(left_bgr.shape[1], right_bgr.shape[1])
        left = cv2.resize(left_bgr, (w, h))
        right = cv2.resize(right_bgr, (w, h))
        divider = np.full((h, 6, 3), 255, dtype=np.uint8)
        body = np.hstack([left, divider, right])
        label_bar_h = 60
        bar = np.full((label_bar_h, body.shape[1], 3), 30, dtype=np.uint8)
        from PIL import ImageDraw, ImageFont
        bar_pil = Image.fromarray(cv2.cvtColor(bar, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(bar_pil)
        font = None
        for fp in ('C:/Windows/Fonts/malgun.ttf', 'C:/Windows/Fonts/malgunbd.ttf', 'C:/Windows/Fonts/NanumGothic.ttf'):
            if os.path.exists(fp):
                try:
                    font = ImageFont.truetype(fp, 24)
                    break
                except Exception:
                    pass
        if font is None:
            font = ImageFont.load_default()
        draw.text((20, 15), left_text, fill=(240, 240, 240), font=font)
        draw.text((w + 6 + 20, 15), right_text, fill=(240, 240, 240), font=font)
        bar = cv2.cvtColor(np.array(bar_pil), cv2.COLOR_RGB2BGR)
        return np.vstack([bar, body])

    def on_batch_process(self):
        if not self.image_paths:
            messagebox.showinfo('알림', '먼저 폴더를 선택하세요.')
            return
        threading.Thread(target=self._batch_worker, daemon=True).start()

    def on_show_steps(self):
        if self.current_original is None:
            messagebox.showinfo('알림', '먼저 이미지를 선택하세요.')
            return
        pipeline = self.pipelines.get(self.current_weather)
        if pipeline is None:
            messagebox.showinfo('알림', f"'{self.current_weather}'에는 파이프라인이 없습니다.")
            return
        if not hasattr(pipeline, 'process_with_steps'):
            messagebox.showerror('에러', '이 파이프라인은 단계별 결과를 지원하지 않습니다.')
            return
        steps = pipeline.process_with_steps(self.current_original)
        self._open_steps_window(steps)

    def _open_steps_window(self, steps):
        win = tk.Toplevel(self.root)
        win.title(f'단계별 시각화 — {self.current_weather}')
        win.configure(bg='#1e1e1e')
        win.geometry('1280x820')
        topbar = tk.Frame(win, bg='#1e1e1e')
        topbar.pack(fill='x', padx=8, pady=6)
        src_path = self.image_paths[self.current_idx]
        ttk.Label(topbar, text=f'{self.current_weather.upper()}  |  {os.path.basename(src_path)}', style='Header.TLabel').pack(side='left')
        ttk.Button(topbar, text='모두 저장 (_steps 폴더)', command=lambda: self._save_steps_to_disk(steps, src_path)).pack(side='right')
        canvas = tk.Canvas(win, bg='#1e1e1e', highlightthickness=0)
        scroll = ttk.Scrollbar(win, orient='vertical', command=canvas.yview)
        grid = tk.Frame(canvas, bg='#1e1e1e')
        grid.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=grid, anchor='nw')
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        thumb_size = (400, 225)
        cols = 3
        win._thumbs = []
        for i, (name, img) in enumerate(steps.items()):
            r, c = divmod(i, cols)
            cell = tk.Frame(grid, bg='#1e1e1e')
            cell.grid(row=r, column=c, padx=8, pady=8)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb).resize(thumb_size, Image.LANCZOS)
            tk_img = ImageTk.PhotoImage(pil)
            win._thumbs.append(tk_img)
            tk.Label(cell, image=tk_img, bg='#000').pack()
            ttk.Label(cell, text=name, style='TLabel').pack(pady=2)

    def _save_steps_to_disk(self, steps, src_path):
        base_dir = os.path.dirname(src_path)
        name = os.path.splitext(os.path.basename(src_path))[0]
        out_dir = os.path.join(base_dir, '_steps', f'{name}_{self.current_weather}')
        os.makedirs(out_dir, exist_ok=True)
        for step_name, img in steps.items():
            cv2.imwrite(os.path.join(out_dir, f'{step_name}.png'), img)
        messagebox.showinfo('저장 완료', f'저장 경로:\n{out_dir}')

    def on_toggle_yolo(self):
        if self.yolo_enabled.get() and self.yolo_model is None:
            self.status.config(text='YOLO 모델 로드 중...')
            self.root.update_idletasks()
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(YOLO_MODEL_PATH)
                self.status.config(text=f'YOLO 로드 완료: {YOLO_MODEL_PATH}')
            except Exception as e:
                self.yolo_enabled.set(False)
                messagebox.showerror('YOLO 로드 실패', str(e))
                return
        if self.current_original is not None:
            self._refresh_display()

    def _run_yolo(self, bgr_image):
        results = self.yolo_model(bgr_image, conf=YOLO_CONF_THRESHOLD, verbose=False)[0]
        plotted = results.plot()
        confs = [float(b.conf) for b in results.boxes]
        n = len(confs)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        return (plotted, n, avg_conf)

    def _process_current(self):
        path = self.image_paths[self.current_idx]
        img = cv2.imread(path)
        if img is None:
            self.status.config(text=f'로드 실패: {path}')
            return
        img = cv2.resize(img, PROCESS_SIZE)
        weather, features = self.classifier.classify(img)
        pipeline = self.pipelines.get(weather)
        processed = pipeline.process(img) if pipeline is not None else img.copy()
        self.current_original = img
        self.current_processed = processed
        self.current_weather = weather
        color = WEATHER_COLOR.get(weather, '#666')
        self.weather_badge.config(text=f'weather: {weather.upper()}', bg=color, fg='#111')
        feat_text = f"[{self.current_idx + 1}/{len(self.image_paths)}]  {os.path.basename(path)}  |  contrast={features['contrast']:.1f}  saturation={features['saturation']:.1f}  low_sat_ratio={features['low_saturation_ratio']:.3f}  hf_energy={features['hf_energy']:.4f}  blob_ratio={features['bright_blob_ratio']:.4f}"
        self.feature_label.config(text=feat_text)
        self._refresh_display()

    def _refresh_display(self):
        if self.current_original is None:
            return
        show_before = self.current_original
        show_after = self.current_processed
        title_before = 'Before (Original)'
        title_after = 'After (Processed)'
        status_tail = f'처리 완료: {self.current_weather}'
        if self.yolo_enabled.get() and self.yolo_model is not None:
            try:
                b_plot, n_b, c_b = self._run_yolo(self.current_original)
                a_plot, n_a, c_a = self._run_yolo(self.current_processed)
                show_before = b_plot
                show_after = a_plot
                title_before = f'Before  |  검출 {n_b}개, 평균 conf {c_b:.3f}'
                title_after = f'After   |  검출 {n_a}개, 평균 conf {c_a:.3f}'
                delta_n = n_a - n_b
                delta_c = c_a - c_b
                status_tail = f'[YOLO] 검출수 {n_b} → {n_a} ({delta_n:+d}), 평균 conf {c_b:.3f} → {c_a:.3f} ({delta_c:+.3f})'
            except Exception as e:
                status_tail = f'[YOLO 에러] {e}'
        self.before_title.config(text=title_before)
        self.after_title.config(text=title_after)
        self._show_image(self.before_canvas, show_before)
        self._show_image(self.after_canvas, show_after)
        self.status.config(text=status_tail)

    def _show_image(self, widget, bgr_image):
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize(DISPLAY_SIZE, Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil)
        widget.configure(image=tk_img)
        widget.image = tk_img

    def _batch_worker(self):
        os.makedirs(self.save_dir, exist_ok=True)
        total = len(self.image_paths)
        self.progress['maximum'] = total
        counts = {'fog': 0, 'rain': 0, 'snow': 0, 'clear': 0}
        for i, path in enumerate(self.image_paths):
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.resize(img, PROCESS_SIZE)
            weather, _ = self.classifier.classify(img)
            counts[weather] = counts.get(weather, 0) + 1
            pipeline = self.pipelines.get(weather)
            processed = pipeline.process(img) if pipeline is not None else img.copy()
            base = os.path.basename(path)
            name, ext = os.path.splitext(base)
            out_path = os.path.join(self.save_dir, f'{name}_{weather}{ext}')
            cv2.imwrite(out_path, processed)
            self.progress['value'] = i + 1
            self.status.config(text=f'일괄 처리 중... [{i + 1}/{total}]  {base} → {weather}')
        summary = '  '.join((f'{k}={v}' for k, v in counts.items()))
        self.status.config(text=f'완료! 저장 경로: {self.save_dir}  |  {summary}')
        messagebox.showinfo('완료', f'{total}장 처리 완료\n\n{summary}\n\n저장: {self.save_dir}')

def main():
    root = tk.Tk()
    WeatherApp(root)
    root.mainloop()
if __name__ == '__main__':
    main()