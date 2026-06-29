import os
import json
import shutil
import random
import yaml
from ultralytics import YOLO

print("📚 Подготовка и обучение модели YOLO...")

# ========== НАСТРОЙКИ ==========
PHOTOS_DIR = 'new_photos'
LABELS_DIRS = ['corrected_labels']
DATASET_DIR = 'dataset'
CUSTOM_CLASSES_FILE = 'custom_classes.json'
VAL_SPLIT = 0.2
EPOCHS = 100
IMG_SIZE = 960
BATCH_SIZE = 4
DEVICE = 'cpu'

# ========== 1. ЗАГРУЗКА КЛАССОВ ==========
print("\n📋 Загрузка классов...")
if os.path.exists(CUSTOM_CLASSES_FILE):
    with open(CUSTOM_CLASSES_FILE, 'r', encoding='utf-8') as f:
        custom_classes = json.load(f)
    print(f"✅ Найдено {len(custom_classes)} классов:")
    for i, name in enumerate(custom_classes):
        print(f"   {i}: {name}")
else:
    print("❌ Файл custom_classes.json не найден!")
    exit(1)

# ========== 2. ПОИСК ФОТО И АННОТАЦИЙ ==========
print("\n🔍 Поиск фото и аннотаций...")

photo_files = [f for f in os.listdir(PHOTOS_DIR) 
               if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
print(f"📸 Найдено фото в '{PHOTOS_DIR}': {len(photo_files)}")

# 🔧 НОВОЕ: детальная диагностика
# 🔧 НОВОЕ: ищем аннотации в нескольких папках с приоритетом
annotations_map = {}
missing_annotations = []
invalid_annotations = []

for photo in photo_files:
    label_name = photo.rsplit('.', 1)[0] + '.txt'
    found = False
    
    for labels_dir in LABELS_DIRS:
        if not os.path.exists(labels_dir):
            continue
        label_path = os.path.join(labels_dir, label_name)
        if os.path.exists(label_path):
            valid = True
            with open(label_path, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:  # пропускаем пустые строки
                        continue
                    
                    parts = line.split()
                    
                    # 🔧 УНИВЕРСАЛЬНАЯ ПРОВЕРКА
                    # Допустимые форматы:
                    #   - bbox: 5 чисел (class xc yc w h)
                    #   - polygon: 7+ чисел (class + чётное количество координат, минимум 3 точки)
                    
                    if len(parts) < 5:
                        valid = False
                        invalid_annotations.append((photo, line_num, f"слишком мало чисел: {len(parts)}"))
                        break
                    
                    try:
                        # Проверяем ID класса
                        cls = int(parts[0])
                        if cls < 0 or cls >= len(custom_classes):
                            valid = False
                            invalid_annotations.append((photo, line_num, f"ID класса {cls} вне диапазона 0-{len(custom_classes)-1}"))
                            break
                        
                        # Проверяем координаты
                        coords_count = len(parts) - 1
                        
                        if coords_count == 4:
                            # BBox формат: xc yc w h — всегда валидно
                            pass
                        elif coords_count >= 6 and coords_count % 2 == 0:
                            # Polygon формат: минимум 3 точки, чётное число координат
                            pass
                        else:
                            # Невалидный формат (например, 5 координат = 2.5 точки)
                            valid = False
                            invalid_annotations.append((photo, line_num, 
                                f"невалидное число координат: {coords_count} (нужно 4 для bbox или 6+ чётных для полигона)"))
                            break
                        
                        # Проверяем, что все координаты — числа
                        for c in parts[1:]:
                            float(c)
                        
                    except ValueError as e:
                        valid = False
                        invalid_annotations.append((photo, line_num, f"некорректные числа: {e}"))
                        break
            
            if valid:
                annotations_map[photo] = label_path
                found = True
            break
    
    if not found and photo not in [x[0] for x in invalid_annotations]:
        missing_annotations.append(photo)

print(f"\n📊 СТАТИСТИКА:")
print(f"   ✅ Фото с валидными аннотациями: {len(annotations_map)}")
print(f"   ❌ Фото БЕЗ аннотаций: {len(missing_annotations)}")
print(f"   ⚠️  Фото с НЕВАЛИДНЫМИ аннотациями: {len(invalid_annotations)}")

if len(annotations_map) < 5:
    print("\n❌ Слишком мало валидных аннотаций!")
    exit(1)

# 🔧 НОВОЕ: показываем детали
if missing_annotations:
    print(f"\n⚠️  Фото без аннотаций (первые 10):")
    for f in missing_annotations[:10]:
        print(f"   - {f}")
    if len(missing_annotations) > 10:
        print(f"   ... и ещё {len(missing_annotations) - 10}")

if invalid_annotations:
    print(f"\n⚠️  Фото с невалидными аннотациями (первые 10):")
    for photo, cls, total in invalid_annotations[:10]:
        if cls >= 0:
            print(f"   - {photo}: ID класса {cls} вне диапазона 0-{total-1}")
        else:
            print(f"   - {photo}: некорректный формат")
    print(f"\n💡 Эти аннотации созданы со СТАРЫМИ ID классов.")
    print(f"   Решение: переразметить эти фото в correct_annotations.py")

# ========== 3. РАСПРЕДЕЛЕНИЕ КЛАССОВ ==========
print("\n📊 Распределение объектов по классам:")
class_distribution = {i: 0 for i in range(len(custom_classes))}

for photo, label_path in annotations_map.items():
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls = int(parts[0])
                class_distribution[cls] += 1

for cls_id, count in class_distribution.items():
    cls_name = custom_classes[cls_id]
    bar = "█" * min(count, 50)
    print(f"   {cls_id:2d} ({cls_name:20s}): {count:4d} {bar}")

# ========== 4. ПОДГОТОВКА ДАТАСЕТА ==========
print("\n📁 Подготовка структуры датасета...")

if os.path.exists(DATASET_DIR):
    shutil.rmtree(DATASET_DIR)

for split in ['train', 'val']:
    os.makedirs(os.path.join(DATASET_DIR, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(DATASET_DIR, 'labels', split), exist_ok=True)

photos_with_labels = list(annotations_map.keys())
random.seed(42)
random.shuffle(photos_with_labels)
val_count = max(1, int(len(photos_with_labels) * VAL_SPLIT))
val_files = photos_with_labels[:val_count]
train_files = photos_with_labels[val_count:]

print(f"🎲 Train: {len(train_files)} фото, Val: {len(val_files)} фото")

def copy_files(files, split):
    for f in files:
        src_img = os.path.join(PHOTOS_DIR, f)
        dst_img = os.path.join(DATASET_DIR, 'images', split, f)
        shutil.copy2(src_img, dst_img)
        
        src_lbl = annotations_map[f]
        label_file = f.rsplit('.', 1)[0] + '.txt'
        dst_lbl = os.path.join(DATASET_DIR, 'labels', split, label_file)
        shutil.copy2(src_lbl, dst_lbl)

copy_files(train_files, 'train')
copy_files(val_files, 'val')
print("✅ Файлы скопированы")

# ========== 5. СОЗДАНИЕ dataset.yaml ==========
print("\n📄 Создание dataset.yaml...")
names_dict = {i: name for i, name in enumerate(custom_classes)}

dataset_config = {
    'path': os.path.abspath(DATASET_DIR),
    'train': 'images/train',
    'val': 'images/val',
    'nc': len(custom_classes),
    'names': names_dict
}

yaml_path = os.path.join(DATASET_DIR, 'dataset.yaml')
with open(yaml_path, 'w', encoding='utf-8') as f:
    yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

print(f"✅ dataset.yaml создан")

# ========== 6. ОБУЧЕНИЕ ==========
print("\n🔄 Загрузка базовой модели...")
model = YOLO('yolov8n-seg.pt')

print(f"\n🚀 Начало обучения...")
print(f"   Эпох: {EPOCHS}, Batch: {BATCH_SIZE}, Device: {DEVICE}")

results = model.train(
    data=yaml_path,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,
    workers=2,
    patience=20,
    project='.',
    name='segment_model',  # ← новое имя папки
    exist_ok=True,
    verbose=True,
    cache=False,
    amp=False,
    task='segment',  # 🆕 ВАЖНО: задача сегментации
    # Аугментации
    degrees=10,
    translate=0.1,
    scale=0.3,
    fliplr=0.5,
    mosaic=1.0,
)

print("\n" + "="*50)
print("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
print("="*50)

# 🔧 ИСПРАВЛЕНИЕ: правильный путь к модели
best_model_path = 'runs/segment/segment_model/weights/best.pt'
if os.path.exists(best_model_path):
    print(f"\n📁 Лучшая модель: {best_model_path}")
    print(f"\n🧪 Для проверки:")
    print(f"   model = YOLO('{best_model_path}')")
    print(f"   results = model('new_photos', save=True)")
else:
    print("⚠️ Файл модели не найден. Проверьте логи.")