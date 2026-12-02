import os
from pathlib import Path
from PIL import Image, UnidentifiedImageError

RAW_DIR = Path("raw_data")
CLEAN_DIR = Path("clean_data")
MAX_SIDE = 800  

def clean_and_convert_dataset():
    if not RAW_DIR.exists():
        print(f"Ошибка: папка {RAW_DIR} не найдена!")
        return

    stats = {}
    broken_files = []

    for class_dir in sorted(RAW_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        target_class_dir = CLEAN_DIR / class_name
        target_class_dir.mkdir(parents=True, exist_ok=True)

        valid_count = 0
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file():
                continue

            try:
                with Image.open(file_path) as img:
                    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                        rgba = img.convert("RGBA")
                        background = Image.new("RGB", rgba.size, (255, 255, 255))
                        background.paste(rgba, mask=rgba.split()[3])
                        rgb_img = background
                    else:
                        rgb_img = img.convert("RGB")

                    rgb_img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

                    valid_count += 1
                    out_path = target_class_dir / f"{class_name}_{valid_count:03d}.jpg"
                    rgb_img.save(out_path, format="JPEG", quality=92)

            except (UnidentifiedImageError, OSError) as e:
                broken_files.append((str(file_path), str(e)))

        stats[class_name] = valid_count

    print("=== Итоги приведения к единому формату (RGB JPEG) ===")
    total = 0
    for cls, count in stats.items():
        print(f" - {cls}: {count} изображений")
        total += count
    print(f"Всего валидных файлов: {total}")

    if broken_files:
        print(f"\nПропущено битых файлов: {len(broken_files)}")
        for path, err in broken_files:
            print(f" * {path}: {err}")

if __name__ == "__main__":
    clean_and_convert_dataset()