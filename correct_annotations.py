import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import os
import json
from PIL import Image, ImageTk
import numpy as np


class AnnotationCorrector:
    def __init__(self, root):
        self.root = root
        self.root.title("Коррекция аннотаций YOLO (Polygon Mode)")
        self.root.geometry("1300x750")
        
        # Загружаем классы
        from ultralytics import YOLO
        self.model = YOLO('yolov8n.pt')
        self.yolo_classes = self.model.names
        
        # Пользовательские классы
        self.custom_classes = []
        self.custom_classes_file = 'custom_classes.json'
        self.load_custom_classes()
        
        self.mode_var = tk.StringVar(value='yolo')
        
        # Состояние
        self.current_img = None
        self.current_file = None
        self.annotations = []  # 🆕 Теперь хранит полигоны
        self.photo_files = []
        self.current_idx = 0
        self.selected_box = None
        
        # 🆕 Режим рисования: 'rect' или 'polygon'
        self.drawing_mode = None  # None, 'rect', 'polygon'
        
        # Для прямоугольника
        self.drawing_start = None
        self.drawing_current = None
        self.temp_rect_id = None
        
        # 🆕 Для полигона
        self.polygon_points = []  # список (x_norm, y_norm)
        self.polygon_line_ids = []  # ID линий на canvas
        self.polygon_point_ids = []  # ID точек на canvas
        self.temp_last_line_id = None  # пунктирная линия к курсору
        
        # Размеры отображения
        self.display_w = 800
        self.display_h = 600
        
        # UI
        self.canvas = tk.Canvas(root, bg='gray', cursor='arrow')
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.control_panel = tk.Frame(root)
        self.control_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        
        # ========== БЛОК КЛАССОВ ==========
        tk.Label(self.control_panel, text="🏷️ Управление классами", 
                 font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        
        tk.Label(self.control_panel, text="Режим:").pack(anchor=tk.W)
        mode_frame = tk.Frame(self.control_panel)
        mode_frame.pack(fill=tk.X, pady=2)
        tk.Radiobutton(mode_frame, text="YOLO + свои", 
                      variable=self.mode_var, value='yolo',
                      command=self.on_mode_change).pack(anchor=tk.W)
        tk.Radiobutton(mode_frame, text="Только свои", 
                      variable=self.mode_var, value='custom_only',
                      command=self.on_mode_change).pack(anchor=tk.W)
        
        tk.Label(self.control_panel, text="Новый класс:").pack(anchor=tk.W, pady=(5, 0))
        new_class_frame = tk.Frame(self.control_panel)
        new_class_frame.pack(fill=tk.X)
        
        self.new_class_entry = tk.Entry(new_class_frame, width=20)
        self.new_class_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.new_class_entry.bind('<Return>', lambda e: self.add_custom_class())
        
        tk.Button(new_class_frame, text="➕", width=3, 
                 command=self.add_custom_class, bg='lightgreen').pack(side=tk.RIGHT)
        
        tk.Label(self.control_panel, text="Мои классы:").pack(anchor=tk.W, pady=(5, 0))
        
        list_frame = tk.Frame(self.control_panel)
        list_frame.pack(fill=tk.BOTH, expand=False)
        
        self.custom_listbox = tk.Listbox(list_frame, width=25, height=6)
        self.custom_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = tk.Scrollbar(list_frame, command=self.custom_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.custom_listbox.config(yscrollcommand=scrollbar.set)
        
        tk.Button(self.control_panel, text="🗑️ Удалить класс", 
                 command=self.delete_custom_class, bg='lightcoral').pack(fill=tk.X, pady=2)
        
        self.update_custom_classes_list()
        
        ttk.Separator(self.control_panel, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # ========== ВЫБОР КЛАССА ==========
        tk.Label(self.control_panel, text="🎨 Класс для разметки:").pack(anchor=tk.W)
        self.class_var = tk.StringVar()
        self.class_combo = ttk.Combobox(self.control_panel, textvariable=self.class_var,
                                        state='readonly')
        self.class_combo.pack(fill=tk.X)
        self.update_class_combo()
        
        ttk.Separator(self.control_panel, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # ========== 🆕 РЕЖИМ СОХРАНЕНИЯ ==========
        tk.Label(self.control_panel, text="💾 Формат сохранения:").pack(anchor=tk.W)
        self.save_format_var = tk.StringVar(value='polygon')
        tk.Radiobutton(self.control_panel, text="Полигон (YOLO-seg)", 
                      variable=self.save_format_var, value='polygon').pack(anchor=tk.W)
        tk.Radiobutton(self.control_panel, text="BBox (YOLO-detect)", 
                      variable=self.save_format_var, value='bbox').pack(anchor=tk.W)
        
        ttk.Separator(self.control_panel, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # ========== ФАЙЛЫ ==========
        tk.Label(self.control_panel, text="📁 Файлы:").pack(anchor=tk.W)
        self.file_listbox = tk.Listbox(self.control_panel, width=30, height=6)
        self.file_listbox.pack(fill=tk.BOTH, expand=True)
        self.file_listbox.bind('<<ListboxSelect>>', self.load_image)
        
        # Навигация
        nav_frame = tk.Frame(self.control_panel)
        nav_frame.pack(fill=tk.X, pady=5)
        tk.Button(nav_frame, text="⬅️", command=self.prev_image, width=5).pack(side=tk.LEFT, padx=2)
        tk.Button(nav_frame, text="💾", command=self.save_annotations, width=5, 
                 bg='lightgreen').pack(side=tk.LEFT, padx=2)
        tk.Button(nav_frame, text="➡️", command=self.next_image, width=5).pack(side=tk.LEFT, padx=2)
        
        # 🆕 Кнопки добавления: прямоугольник И полигон
        tk.Label(self.control_panel, text="🎯 Добавить объект:", 
                 font=('Arial', 9, 'bold')).pack(anchor=tk.W, pady=(10, 0))
        
        self.add_rect_btn = tk.Button(self.control_panel, text="▭ Прямоугольник", 
                                      command=self.start_drawing_rect, bg='lightblue')
        self.add_rect_btn.pack(fill=tk.X, pady=2)
        
        self.add_poly_btn = tk.Button(self.control_panel, text="⭐ Полигон (точно!)", 
                                      command=self.start_drawing_polygon, bg='lightgreen')
        self.add_poly_btn.pack(fill=tk.X, pady=2)
        
        tk.Button(self.control_panel, text="🗑️ Удалить выделенный", 
                 command=self.delete_selected).pack(fill=tk.X, pady=2)
        tk.Button(self.control_panel, text="↩️ Отменить точку (Backspace)", 
                 command=self.undo_last_point).pack(fill=tk.X, pady=2)
        tk.Button(self.control_panel, text="❌ Отмена (ESC)", 
                 command=self.cancel_drawing).pack(fill=tk.X, pady=2)
        
        # Статус
        self.status_label = tk.Label(self.control_panel, text="", wraplength=280, 
                                     justify=tk.LEFT, bg='lightyellow', relief=tk.SUNKEN)
        self.status_label.pack(fill=tk.X, pady=10, ipady=5)
        
        # Привязки
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_press)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_release)
        self.canvas.bind("<Motion>", self.on_mouse_motion)  # 🆕 для полигона
        self.canvas.bind("<Double-Button-1>", self.on_double_click)  # 🆕 завершение полигона
        self.root.bind("<Escape>", lambda e: self.cancel_drawing())
        self.root.bind("<Return>", lambda e: self.finish_polygon())  # 🆕 Enter завершает
        self.root.bind("<BackSpace>", lambda e: self.undo_last_point())  # 🆕 отмена точки
        
        self.load_files()
    
    # ========== МЕТОДЫ КЛАССОВ (без изменений) ==========
    
    def load_custom_classes(self):
        if os.path.exists(self.custom_classes_file):
            try:
                with open(self.custom_classes_file, 'r', encoding='utf-8') as f:
                    self.custom_classes = json.load(f)
            except Exception as e:
                print(f"⚠️ Ошибка загрузки: {e}")
                self.custom_classes = []
    
    def save_custom_classes(self):
        with open(self.custom_classes_file, 'w', encoding='utf-8') as f:
            json.dump(self.custom_classes, f, ensure_ascii=False, indent=2)
    
    def add_custom_class(self):
        class_name = self.new_class_entry.get().strip()
        if not class_name:
            messagebox.showwarning("Внимание", "Введите имя класса")
            return
        
        all_names = list(self.yolo_classes.values()) + self.custom_classes
        if class_name.lower() in [n.lower() for n in all_names]:
            messagebox.showwarning("Внимание", f"Класс '{class_name}' уже существует")
            return
        
        self.custom_classes.append(class_name)
        self.save_custom_classes()
        self.update_custom_classes_list()
        self.update_class_combo()
        self.new_class_entry.delete(0, tk.END)
    
    def delete_custom_class(self):
        selection = self.custom_listbox.curselection()
        if not selection:
            messagebox.showwarning("Внимание", "Выберите класс")
            return
        
        idx = selection[0]
        class_name = self.custom_classes[idx]
        
        if messagebox.askyesno("Подтверждение", f"Удалить класс '{class_name}'?"):
            del self.custom_classes[idx]
            self.save_custom_classes()
            self.update_custom_classes_list()
            self.update_class_combo()
    
    def update_custom_classes_list(self):
        self.custom_listbox.delete(0, tk.END)
        for cls in self.custom_classes:
            self.custom_listbox.insert(tk.END, cls)
    
    def update_class_combo(self):
        classes = self.get_all_classes()
        self.class_combo['values'] = classes
        if classes and not self.class_var.get():
            self.class_combo.current(0)
        elif self.class_var.get() not in classes and classes:
            self.class_combo.current(0)
    
    def get_all_classes(self):
        if self.mode_var.get() == 'custom_only':
            return self.custom_classes.copy()
        else:
            yolo_list = [self.yolo_classes[i] for i in range(len(self.yolo_classes))]
            return yolo_list + self.custom_classes
    
    def get_class_id(self, class_name):
        if self.mode_var.get() == 'custom_only':
            if class_name in self.custom_classes:
                return self.custom_classes.index(class_name)
            return -1
        else:
            if class_name in self.yolo_classes.values():
                for k, v in self.yolo_classes.items():
                    if v == class_name:
                        return k
            elif class_name in self.custom_classes:
                return len(self.yolo_classes) + self.custom_classes.index(class_name)
            return -1
    
    def get_class_name_by_id(self, class_id):
        if self.mode_var.get() == 'custom_only':
            if 0 <= class_id < len(self.custom_classes):
                return self.custom_classes[class_id]
            return str(class_id)
        else:
            if class_id in self.yolo_classes:
                return self.yolo_classes[class_id]
            else:
                custom_idx = class_id - len(self.yolo_classes)
                if 0 <= custom_idx < len(self.custom_classes):
                    return self.custom_classes[custom_idx]
            return str(class_id)
    
    def on_mode_change(self):
        self.update_class_combo()
        mode = "YOLO + свои" if self.mode_var.get() == 'yolo' else "Только свои"
        self.update_status(f"🔄 Режим: {mode}")
    
    # ========== ЗАГРУЗКА И СОХРАНЕНИЕ ==========
    
    def load_files(self):
        if not os.path.exists('new_photos'):
            os.makedirs('new_photos')
            messagebox.showwarning("Внимание", "Папка 'new_photos' не найдена")
            return
            
        self.photo_files = [f for f in os.listdir('new_photos') 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.file_listbox.delete(0, tk.END)
        for f in sorted(self.photo_files):
            self.file_listbox.insert(tk.END, f)
        
        if self.photo_files:
            self.file_listbox.selection_set(0)
            self.load_image()
    
    def load_image(self, event=None):
        selection = self.file_listbox.curselection()
        if not selection:
            return
        
        self.current_idx = selection[0]
        filename = self.photo_files[self.current_idx]
        self.current_file = filename
        
        img_path = os.path.join('new_photos', filename)
        self.current_img = cv2.imread(img_path)
        if self.current_img is None:
            messagebox.showerror("Ошибка", f"Не удалось загрузить: {filename}")
            return
            
        self.current_img = cv2.cvtColor(self.current_img, cv2.COLOR_BGR2RGB)
        
        # 🆕 Загружаем аннотации в НОВОМ формате
        label_file = filename.rsplit('.', 1)[0] + '.txt'
        
        # Сначала ищем в corrected_labels (новый формат)
        label_path = os.path.join('corrected_labels', label_file)
        if not os.path.exists(label_path):
            label_path = os.path.join('labels', label_file)
        
        self.annotations = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    
                    cls = int(parts[0])
                    
                    # Определяем формат: bbox (5 чисел) или polygon (нечётное > 5)
                    if len(parts) == 5:
                        # Старый формат bbox: class xc yc w h
                        xc, yc, w, h = map(float, parts[1:5])
                        # Конвертируем в полигон (4 угла bbox)
                        polygon = [
                            (xc - w/2, yc - h/2),
                            (xc + w/2, yc - h/2),
                            (xc + w/2, yc + h/2),
                            (xc - w/2, yc + h/2),
                        ]
                        self.annotations.append({
                            'class_id': cls,
                            'polygon': polygon,
                            'is_polygon': False
                        })
                    else:
                        # Новый формат полигона: class x1 y1 x2 y2 ... xn yn
                        coords = list(map(float, parts[1:]))
                        polygon = [(coords[i], coords[i+1]) 
                                  for i in range(0, len(coords), 2)]
                        self.annotations.append({
                            'class_id': cls,
                            'polygon': polygon,
                            'is_polygon': True
                        })
        
        self.selected_box = None
        self.cancel_drawing()
        self.draw_image()
        self.update_status()
    
    def draw_image(self):
        if self.current_img is None:
            return
        
        h, w = self.current_img.shape[:2]
        self.display_h = 600
        self.display_w = int(w * self.display_h / h)
        
        img_resized = cv2.resize(self.current_img, (self.display_w, self.display_h))
        
        # Рисуем все аннотации
        for i, ann in enumerate(self.annotations):
            polygon = ann['polygon']
            cls = ann['class_id']
            is_poly = ann.get('is_polygon', False)
            
            # Конвертируем нормализованные координаты в пиксели
            pts_px = [(int(x * self.display_w), int(y * self.display_h)) 
                     for x, y in polygon]
            
            color = (255, 0, 0) if i == self.selected_box else (0, 255, 0)
            
            if is_poly and len(pts_px) > 2:
                # Рисуем полигон
                pts_array = np.array(pts_px, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(img_resized, [pts_array], True, color, 2)
                
                # Полупрозрачная заливка
                overlay = img_resized.copy()
                cv2.fillPoly(overlay, [pts_array], color)
                cv2.addWeighted(overlay, 0.2, img_resized, 0.8, 0, img_resized)
            else:
                # Рисуем bbox
                cv2.polylines(img_resized, [np.array(pts_px, dtype=np.int32)], 
                             True, color, 2)
            
            # Подпись класса
            label = self.get_class_name_by_id(cls)
            cv2.putText(img_resized, label, (pts_px[0][0], pts_px[0][1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        img_pil = Image.fromarray(img_resized)
        self.photo = ImageTk.PhotoImage(img_pil)
        
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.config(width=self.display_w, height=self.display_h)
        
        # Курсор в зависимости от режима
        if self.drawing_mode == 'polygon':
            self.canvas.config(cursor='crosshair')
        elif self.drawing_mode == 'rect':
            self.canvas.config(cursor='crosshair')
        else:
            self.canvas.config(cursor='arrow')
    
    # ========== 🆕 РЕЖИМ ПРЯМОУГОЛЬНИКА ==========
    
    def start_drawing_rect(self):
        if self.current_img is None:
            messagebox.showwarning("Внимание", "Сначала выберите изображение")
            return
        if not self.class_var.get():
            messagebox.showwarning("Внимание", "Выберите класс")
            return
        
        self.drawing_mode = 'rect'
        self.drawing_start = None
        self.drawing_current = None
        self.selected_box = None
        self.draw_image()
        self.update_status("▭ РЕЖИМ ПРЯМОУГОЛЬНИКА: зажмите ЛКМ и тяните")
    
    # ========== 🆕 РЕЖИМ ПОЛИГОНА ==========
    
    def start_drawing_polygon(self):
        if self.current_img is None:
            messagebox.showwarning("Внимание", "Сначала выберите изображение")
            return
        if not self.class_var.get():
            messagebox.showwarning("Внимание", "Выберите класс")
            return
        
        self.drawing_mode = 'polygon'
        self.polygon_points = []
        self.polygon_line_ids = []
        self.polygon_point_ids = []
        self.temp_last_line_id = None
        self.selected_box = None
        self.draw_image()
        self.update_status("⭐ РЕЖИМ ПОЛИГОНА:\n• Клик — добавить точку\n• Двойной клик / Enter — завершить\n• Backspace — отменить точку\n• ESC — отмена")
    
    def on_mouse_press(self, event):
        """Обработка нажатия мыши"""
        if self.drawing_mode == 'rect':
            self.drawing_start = (
                event.x / self.display_w,
                event.y / self.display_h
            )
            self.drawing_current = self.drawing_start
        elif self.drawing_mode == 'polygon':
            # Добавляем точку полигона
            x_norm = event.x / self.display_w
            y_norm = event.y / self.display_h
            
            # Ограничиваем пределами
            x_norm = max(0, min(1, x_norm))
            y_norm = max(0, min(1, y_norm))
            
            self.polygon_points.append((x_norm, y_norm))
            
            # Рисуем точку
            pt_id = self.canvas.create_oval(
                event.x - 4, event.y - 4, event.x + 4, event.y + 4,
                fill='yellow', outline='red'
            )
            self.polygon_point_ids.append(pt_id)
            
            # Если есть предыдущая точка — рисуем линию
            if len(self.polygon_points) > 1:
                prev_x, prev_y = self.polygon_points[-2]
                line_id = self.canvas.create_line(
                    int(prev_x * self.display_w), int(prev_y * self.display_h),
                    event.x, event.y,
                    fill='yellow', width=2
                )
                self.polygon_line_ids.append(line_id)
            
            self.update_status(f"⭐ Точек: {len(self.polygon_points)} | "
                             f"Двойной клик / Enter — завершить")
        else:
            # Режим выбора — обрабатываем клик
            self.handle_select_click(event)
    
    def on_mouse_release(self, event):
        """Обработка отпускания мыши"""
        if self.drawing_mode == 'rect' and self.drawing_start is not None:
            end_x = max(0, min(1, event.x / self.display_w))
            end_y = max(0, min(1, event.y / self.display_h))
            
            x1 = min(self.drawing_start[0], end_x)
            y1 = min(self.drawing_start[1], end_y)
            x2 = max(self.drawing_start[0], end_x)
            y2 = max(self.drawing_start[1], end_y)
            
            bw = x2 - x1
            bh = y2 - y1
            
            if bw < 0.01 or bh < 0.01:
                self.update_status("⚠️ Слишком маленький прямоугольник")
                self.drawing_start = None
                return
            
            # Конвертируем bbox в полигон (4 угла)
            polygon = [
                (x1, y1),
                (x2, y1),
                (x2, y2),
                (x1, y2),
            ]
            
            cls_name = self.class_var.get()
            cls_id = self.get_class_id(cls_name)
            
            if cls_id == -1:
                messagebox.showerror("Ошибка", f"Не удалось определить ID класса")
                return
            
            self.annotations.append({
                'class_id': cls_id,
                'polygon': polygon,
                'is_polygon': False
            })
            
            print(f"✅ Добавлен bbox: '{cls_name}'")
            
            self.drawing_mode = None
            self.drawing_start = None
            self.draw_image()
            self.update_status(f"✅ Объект '{cls_name}' добавлен!")
    
    def on_mouse_motion(self, event):
        """Обработка движения мыши — для полигона рисуем пунктирную линию к курсору"""
        if self.drawing_mode != 'polygon' or len(self.polygon_points) == 0:
            return
        
        # Удаляем старую пунктирную линию
        if self.temp_last_line_id:
            self.canvas.delete(self.temp_last_line_id)
        
        # Рисуем новую от последней точки к курсору
        last_x, last_y = self.polygon_points[-1]
        self.temp_last_line_id = self.canvas.create_line(
            int(last_x * self.display_w), int(last_y * self.display_h),
            event.x, event.y,
            fill='cyan', width=2, dash=(4, 4)
        )
    
    def on_double_click(self, event):
        """Двойной клик — завершение полигона"""
        if self.drawing_mode == 'polygon':
            self.finish_polygon()
    
    def finish_polygon(self):
        """Завершает рисование полигона"""
        if self.drawing_mode != 'polygon':
            return
        
        if len(self.polygon_points) < 3:
            self.update_status("⚠️ Нужно минимум 3 точки для полигона")
            return
        
        cls_name = self.class_var.get()
        cls_id = self.get_class_id(cls_name)
        
        if cls_id == -1:
            messagebox.showerror("Ошибка", f"Не удалось определить ID класса")
            return
        
        self.annotations.append({
            'class_id': cls_id,
            'polygon': list(self.polygon_points),
            'is_polygon': True
        })
        
        print(f"✅ Добавлен полигон: '{cls_name}', точек: {len(self.polygon_points)}")
        
        # Сбрасываем режим
        self.drawing_mode = None
        self.polygon_points = []
        self.polygon_line_ids = []
        self.polygon_point_ids = []
        if self.temp_last_line_id:
            self.canvas.delete(self.temp_last_line_id)
            self.temp_last_line_id = None
        
        self.draw_image()
        self.update_status(f"✅ Полигон '{cls_name}' добавлен!")
    
    def undo_last_point(self):
        """Отменяет последнюю точку полигона"""
        if self.drawing_mode != 'polygon' or len(self.polygon_points) == 0:
            return
        
        # Удаляем последнюю точку и линию
        if self.polygon_point_ids:
            self.canvas.delete(self.polygon_point_ids.pop())
        if self.polygon_line_ids:
            self.canvas.delete(self.polygon_line_ids.pop())
        
        self.polygon_points.pop()
        
        # Обновляем пунктирную линию
        if self.temp_last_line_id:
            self.canvas.delete(self.temp_last_line_id)
            self.temp_last_line_id = None
        
        self.update_status(f"⭐ Точек: {len(self.polygon_points)}")
    
    def cancel_drawing(self):
        """Отменяет текущий режим рисования"""
        self.drawing_mode = None
        self.drawing_start = None
        self.drawing_current = None
        
        if self.temp_rect_id:
            self.canvas.delete(self.temp_rect_id)
            self.temp_rect_id = None
        
        # Очищаем полигон
        self.polygon_points = []
        for lid in self.polygon_line_ids:
            self.canvas.delete(lid)
        for pid in self.polygon_point_ids:
            self.canvas.delete(pid)
        self.polygon_line_ids = []
        self.polygon_point_ids = []
        
        if self.temp_last_line_id:
            self.canvas.delete(self.temp_last_line_id)
            self.temp_last_line_id = None
        
        self.draw_image()
        self.update_status()
    
    def handle_select_click(self, event):
        """Обработка клика для выделения объекта"""
        if self.current_img is None:
            return
        
        click_x = event.x / self.display_w
        click_y = event.y / self.display_h
        
        min_dist = float('inf')
        self.selected_box = None
        
        for i, ann in enumerate(self.annotations):
            polygon = ann['polygon']
            # Проверяем, попал ли клик в полигон
            if self.point_in_polygon(click_x, click_y, polygon):
                # Находим центр для приоритета
                cx = sum(p[0] for p in polygon) / len(polygon)
                cy = sum(p[1] for p in polygon) / len(polygon)
                dist = (click_x - cx)**2 + (click_y - cy)**2
                if dist < min_dist:
                    min_dist = dist
                    self.selected_box = i
        
        self.draw_image()
        self.update_status()
    
    def point_in_polygon(self, x, y, polygon):
        """Проверяет, находится ли точка внутри полигона (ray casting)"""
        n = len(polygon)
        inside = False
        p1x, p1y = polygon[0]
        for i in range(n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside
    
    def delete_selected(self):
        if self.selected_box is not None:
            del self.annotations[self.selected_box]
            self.selected_box = None
            self.draw_image()
            self.update_status()
    
    def save_annotations(self):
        """Сохраняет аннотации в выбранном формате"""
        if self.current_file is None:
            return
        
        label_file = self.current_file.rsplit('.', 1)[0] + '.txt'
        os.makedirs('corrected_labels', exist_ok=True)
        label_path = os.path.join('corrected_labels', label_file)
        
        save_format = self.save_format_var.get()
        
        with open(label_path, 'w') as f:
            for ann in self.annotations:
                cls = ann['class_id']
                polygon = ann['polygon']
                
                if save_format == 'polygon':
                    # Формат YOLO-seg: class x1 y1 x2 y2 ... xn yn
                    coords = ' '.join(f"{x:.6f} {y:.6f}" for x, y in polygon)
                    f.write(f"{cls} {coords}\n")
                else:
                    # Формат YOLO-detect: class xc yc w h
                    xs = [p[0] for p in polygon]
                    ys = [p[1] for p in polygon]
                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)
                    xc = (x_min + x_max) / 2
                    yc = (y_min + y_max) / 2
                    w = x_max - x_min
                    h = y_max - y_min
                    f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
        
        self.update_status(f"✅ Сохранено: {label_file} ({save_format})")
    
    def next_image(self):
        if self.current_idx < len(self.photo_files) - 1:
            self.file_listbox.selection_clear(self.current_idx)
            self.file_listbox.selection_set(self.current_idx + 1)
            self.load_image()
    
    def prev_image(self):
        if self.current_idx > 0:
            self.file_listbox.selection_clear(self.current_idx)
            self.file_listbox.selection_set(self.current_idx - 1)
            self.load_image()
    
    def update_status(self, msg=None):
        if msg:
            self.status_label.config(text=msg)
        else:
            count = len(self.annotations)
            poly_count = sum(1 for a in self.annotations if a.get('is_polygon', False))
            mode = "👆 ВЫБОР"
            if self.drawing_mode == 'rect':
                mode = "▭ ПРЯМОУГОЛЬНИК"
            elif self.drawing_mode == 'polygon':
                mode = "⭐ ПОЛИГОН"
            
            mode_type = "YOLO+свои" if self.mode_var.get() == 'yolo' else "Только свои"
            self.status_label.config(
                text=f"Режим: {mode} | {mode_type}\n"
                     f"Файл: {self.current_file}\n"
                     f"Объектов: {count} (полигонов: {poly_count})\n"
                     f"Выбран: {self.selected_box if self.selected_box is not None else 'нет'}"
            )

if __name__ == "__main__":
    root = tk.Tk()
    app = AnnotationCorrector(root)
    root.mainloop()