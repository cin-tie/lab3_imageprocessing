import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import Qt

def convert_cv_qt(image: np.ndarray) -> QPixmap:
    if len(image.shape) == 2:
        h, w = image.shape
        bytes_per_line = w
        q_image = QImage(image.data, w, h, bytes_per_line, QImage.Format.Format_Grayscale8)
    else:
        h, w, ch = image.shape
        bytes_per_line = ch * w
        rgb_image = np.stack([image[:,:,2], image[:,:,1], image[:,:,0]], axis=2)
        q_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    
    return QPixmap.fromImage(q_image)

def load_image(file_path: str) -> np.ndarray:
    pil_image = Image.open(file_path)
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')
    return np.array(pil_image)

def save_image(image: np.ndarray, file_path: str) -> bool:
    try:
        if len(image.shape) == 2:
            pil_image = Image.fromarray(image, mode='L')
        else:
            pil_image = Image.fromarray(image, mode='RGB')
        pil_image.save(file_path)
        return True
    except Exception:
        return False

def create_test_images():
    if not os.path.exists('test_images'):
        os.makedirs('test_images')
    
    clean_doc = np.ones((400, 600, 3), dtype=np.uint8) * 200
    clean_doc = draw_text(clean_doc, "Clean Document", (50, 200), 50)
    save_image(clean_doc, 'test_images/clean_document.jpg')
    
    doc_shadow = np.ones((400, 600, 3), dtype=np.uint8) * 200
    for i in range(600):
        intensity = min(200 + i//4, 255)
        doc_shadow[:, i, :] = intensity
    doc_shadow = draw_text(doc_shadow, "Document with Shadow", (50, 200), 30)
    save_image(doc_shadow, 'test_images/document_with_shadow.jpg')
    
    noisy = np.ones((400, 600, 3), dtype=np.uint8) * 128
    noise = np.random.normal(0, 25, (400, 600, 3)).astype(np.int16)
    noisy = np.clip(noisy + noise, 0, 255).astype(np.uint8)
    noisy = draw_text(noisy, "Gaussian Noise", (50, 200), 255)
    save_image(noisy, 'test_images/gaussian_noise.jpg')
    
    salt_pepper = np.ones((400, 600, 3), dtype=np.uint8) * 128
    noise_mask = np.random.random((400, 600))
    salt_mask = noise_mask > 0.95
    pepper_mask = noise_mask < 0.05
    salt_pepper[salt_mask] = 255
    salt_pepper[pepper_mask] = 0
    salt_pepper = draw_text(salt_pepper, "Salt & Pepper", (50, 200), 200)
    save_image(salt_pepper, 'test_images/salt_pepper.jpg')

def draw_text(image: np.ndarray, text: str, position: tuple, color=(0, 0, 0), font_size=32) -> np.ndarray:
    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)
    
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default(font_size)
    
    draw.text(position, text, fill=color, font=font)
    return np.array(pil_image)