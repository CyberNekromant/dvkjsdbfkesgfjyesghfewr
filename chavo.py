import argparse
import os
from PIL import Image
import torch
from realesrgan import RealESRGAN
from torchvision.transforms.functional import to_pil_image

# Предустановленные шаблоны размеров (ширина, высота)
TEMPLATES = {
    'instagram_post': (1080, 1080),
    'instagram_story': (1080, 1920),
    'twitter_post': (1200, 675),
    'facebook_cover': (820, 312),
    'youtube_thumbnail': (1280, 720),
    'pinterest_pin': (1000, 1500),
    'custom': None  # Позволяет указать свои размеры
}

def enhance_image(input_path, output_path, scale=4):
    """Улучшает качество изображения с помощью Real-ESRGAN"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RealESRGAN(device, scale=scale)
    model.load_weights(f"https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x{scale}plus.pth", download=True)
    
    image = Image.open(input_path).convert('RGB')
    enhanced = model.predict(image)
    enhanced.save(output_path)
    return output_path

def resize_to_template(image_path, output_path, template_name, custom_size=None):
    """Изменяет размер изображения под выбранный шаблон"""
    img = Image.open(image_path)
    target_size = TEMPLATES[template_name] if template_name != 'custom' else custom_size
    
    if not target_size:
        raise ValueError("Для шаблона 'custom' нужно указать размер через --size")
    
    # Сохраняем пропорции с добавлением белых полей
    img.thumbnail(target_size, Image.LANCZOS)
    new_img = Image.new("RGB", target_size, (255, 255, 255))
    new_img.paste(img, ((target_size[0] - img.width) // 2, 
                        (target_size[1] - img.height) // 2))
    new_img.save(output_path)
    return output_path

def process_image(input_path, output_path, template, size=None, scale=4):
    """Основной процесс обработки изображения"""
    temp_enhanced = "temp_enhanced.jpg"
    
    try:
        # Шаг 1: Улучшение качества
        enhance_image(input_path, temp_enhanced, scale)
        
        # Шаг 2: Изменение размера
        resize_to_template(temp_enhanced, output_path, template, size)
        
        print(f"? Изображение обработано: {output_path}")
        print(f"?? Использован шаблон: {template} ({TEMPLATES.get(template, size)})")
    finally:
        # Очистка временного файла
        if os.path.exists(temp_enhanced):
            os.remove(temp_enhanced)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Улучшение качества и ресайз изображений')
    parser.add_argument('-i', '--input', required=True, help='Путь к исходному изображению')
    parser.add_argument('-o', '--output', required=True, help='Путь для сохранения результата')
    parser.add_argument('-t', '--template', 
                        choices=TEMPLATES.keys(), 
                        default='instagram_post',
                        help='Шаблон для изменения размера')
    parser.add_argument('-s', '--size', 
                        nargs=2, 
                        type=int,
                        metavar=('WIDTH', 'HEIGHT'),
                        help='Пользовательский размер (только для шаблона "custom")')
    parser.add_argument('--scale', 
                        type=int, 
                        choices=[2, 4], 
                        default=4,
                        help='Коэффициент увеличения качества (2x или 4x)')
    
    args = parser.parse_args()
    
    if args.template == 'custom' and not args.size:
        parser.error("Для шаблона 'custom' обязательно укажите размер через --size")
    
    process_image(
        input_path=args.input,
        output_path=args.output,
        template=args.template,
        size=tuple(args.size) if args.size else None,
        scale=args.scale
    )