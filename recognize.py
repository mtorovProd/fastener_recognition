import cv2
import numpy as np
from ultralytics import YOLO
import os

print("🔄 Загрузка модели сегментации YOLO...")
model = YOLO('runs/segment/segment_model/weights/best.pt')

# Создаём папки
os.makedirs('new_photos', exist_ok=True)
os.makedirs('labels', exist_ok=True)

# Получаем список классов
class_names = model.names

# Цвета для разных классов (BGR)
COLORS = [
    (0, 255, 0),    # зелёный
    (255, 0, 0),    # синий
    (0, 0, 255),    # красный
    (255, 255, 0),  # циан
    (0, 255, 255),  # жёлтый
    (255, 0, 255),  # пурпурный
    (128, 255, 0),  # салатовый
    (0, 128, 255),  # оранжевый
]

print(f"📁 Обработка фото из папки 'new_photos'...")
print(f"📋 Классы: {class_names}")

# Обработка всех изображений
for filename in os.listdir('new_photos'):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue
    
    img_path = os.path.join('new_photos', filename)
    print(f"\n🔍 Обработка: {filename}")
    
    # Запускаем сегментацию
    results = model(img_path, verbose=False, conf=0.25)
    result = results[0]
    
    # Сохраняем аннотации в формате YOLO-seg (полигоны)
    label_path = os.path.join('labels', filename.rsplit('.', 1)[0] + '.txt')
    
    with open(label_path, 'w') as f:
        # Проверяем, есть ли маски
        if result.masks is not None and len(result.masks) > 0:
            for i, mask in enumerate(result.masks):
                cls = int(result.boxes.cls[i])
                conf = float(result.boxes.conf[i])
                
                # 🔑 Получаем полигон в нормализованных координатах (0-1)
                # mask.xy — массив точек в пикселях
                # mask.xyn — массив точек в нормализованных координатах
                polygon_norm = mask.xyn[0]  # [[x1,y1], [x2,y2], ...] в диапазоне 0-1
                
                # Формируем строку: class x1 y1 x2 y2 ... xn yn
                coords_str = ' '.join(f"{x:.6f} {y:.6f}" for x, y in polygon_norm)
                f.write(f"{cls} {coords_str}\n")
                
                # 🎨 Визуализация
                h, w = result.orig_shape
                polygon_px = (polygon_norm * np.array([w, h])).astype(np.int32)
                
                color = COLORS[cls % len(COLORS)]
                
                # 1. Полупрозрачная заливка полигона
                overlay = result.orig_img.copy()
                cv2.fillPoly(overlay, [polygon_px], color)
                cv2.addWeighted(overlay, 0.35, result.orig_img, 0.65, 0, result.orig_img)
                
                # 2. Контур полигона
                cv2.polylines(result.orig_img, [polygon_px], True, color, 2)
                
                # 3. Подпись над верхней точкой полигона
                top_y_idx = polygon_px[:, 1].argmin()
                top_x = int(polygon_px[top_y_idx, 0])
                top_y = int(polygon_px[top_y_idx, 1])
                
                label = f"{class_names[cls]} {conf:.2f}"
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                
                text_x = max(5, top_x - text_size[0] // 2)
                text_y = max(20, top_y - 8)
                
                # Фон для текста
                cv2.rectangle(result.orig_img,
                             (text_x - 3, text_y - text_size[1] - 3),
                             (text_x + text_size[0] + 3, text_y + 3),
                             (0, 0, 0), -1)
                
                cv2.putText(result.orig_img, label, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            # Если масок нет — используем bbox (fallback)
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()
                
                h, w = result.orig_shape
                x_center = ((xyxy[0] + xyxy[2]) / 2) / w
                y_center = ((xyxy[1] + xyxy[3]) / 2) / h
                width = (xyxy[2] - xyxy[0]) / w
                height = (xyxy[3] - xyxy[1]) / h
                
                f.write(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                
                # Визуализация bbox
                x1, y1, x2, y2 = map(int, xyxy)
                color = COLORS[cls % len(COLORS)]
                cv2.rectangle(result.orig_img, (x1, y1), (x2, y2), color, 2)
                
                label = f"{class_names[cls]} {conf:.2f}"
                cv2.putText(result.orig_img, label, (x1, max(20, y1 - 10)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Показываем результат
    cv2.imshow(f"Segmented: {filename}", result.orig_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Считаем количество объектов
    obj_count = len(result.masks) if result.masks is not None else len(result.boxes)
    print(f"✅ Сохранено аннотаций: {obj_count} (в формате YOLO-seg)")

print("\n🎉 Готово! Аннотации в папке 'labels/' в формате YOLO-seg (полигоны)")
print("👉 Теперь запустите correct_annotations.py для проверки и исправлений")