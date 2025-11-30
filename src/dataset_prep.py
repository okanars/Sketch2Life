"""
Dataset preparation script for Sketch2Life ControlNet training.

This script processes raw images by:
1. Resizing and center cropping to 512x512
2. Generating Canny edge maps for conditioning
3. Creating metadata.jsonl compatible with HuggingFace datasets
"""

import cv2
import numpy as np
import os
from PIL import Image, ImageOps
from pathlib import Path
import json

def process_images(source_dir, output_dir, size=512):
    """
    Kaggle 'Modern Architecture' veri seti için özel hazırlık scripti.
    Klasör isimlerini (Apartment, House, Public vs.) prompt kategorisi olarak kullanır.
    """
    
    source_path = Path(source_dir)
    dest_path = Path(output_dir)
    
    img_dir = dest_path / "images"
    cond_dir = dest_path / "conditioning"
    
    img_dir.mkdir(parents=True, exist_ok=True)
    cond_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = []
    
    # Kaggle datasetlerinde olabilecek dosya tipleri
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif"}
    
    print(f"🔄 Tarama Başlıyor: {source_dir}")
    print(f"🎯 Hedef: {output_dir}")
    
    processed_count = 0
    error_count = 0
    
    # Tüm alt klasörleri (Recursive) tarar
    for file_path in source_path.rglob('*'):
        if file_path.suffix.lower() not in valid_extensions:
            continue
            
        try:
            # --- 1. Kategori Belirleme ---
            # Dosyanın içinde bulunduğu klasör adını al (Örn: 'church' veya 'office')
            category_raw = file_path.parent.name
            
            # Eğer resimler direkt kök dizindeyse 'building' de, değilse klasör adını kullan
            if category_raw == source_path.name:
                category_clean = "modern building"
            else:
                # 'public_building' -> 'public building' yap
                category_clean = category_raw.replace("_", " ").replace("-", " ")
            
            # --- 2. Resmi Yükle ve RGB Yap ---
            # Bazı Kaggle resimleri CMYK olabilir, bunu RGB'ye zorluyoruz
            image = Image.open(file_path)
            image = ImageOps.exif_transpose(image) # Resim yan dönmüşse düzelt
            image = image.convert("RGB")
            
            # --- 3. Boyutlandırma (Smart Resize) ---
            w, h = image.size
            scale = size / min(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            image = image.resize((new_w, new_h), resample=Image.LANCZOS)
            
            # Center Crop (Ortadan Kare Kırpma)
            left = (new_w - size) // 2
            top = (new_h - size) // 2
            image = image.crop((left, top, left + size, top + size))
            
            # --- 4. ControlNet İçin Canny Edge (Çizim Hali) ---
            image_np = np.array(image)
            
            # Kenar hassasiyeti (Thresholds). 
            # Mimari çizimler için 100-200 genelde iyidir ama detaylar kaybolursa düşürebiliriz.
            canny_image = cv2.Canny(image_np, 100, 200)
            
            # Tek kanalı 3 kanala çevir (RGB formatı gereği)
            canny_image = np.stack([canny_image] * 3, axis=-1)
            canny_pil = Image.fromarray(canny_image)
            
            # --- 5. Kayıt İşlemleri ---
            # Dosya ismini benzersiz yap: 'category_filename.jpg'
            safe_filename = f"{category_raw}_{file_path.stem}.jpg" # Her şeyi jpg yapalım
            
            image.save(img_dir / safe_filename, quality=95)
            canny_pil.save(cond_dir / safe_filename, quality=95)
            
            # --- 6. Prompt Oluşturma ---
            # Datasetin temasına uygun prompt şablonu
            prompt = f"architectural render of a {category_clean}, modern architecture style, photorealistic, 4k, highly detailed, exterior view"
            
            metadata.append({
                "text": prompt,
                "image": str(f"images/{safe_filename}"),
                "conditioning_image": str(f"conditioning/{safe_filename}")
            })
            
            processed_count += 1
            if processed_count % 50 == 0:
                print(f"✅ {processed_count} resim işlendi... (Son işlenen: {category_clean})")
            
        except Exception as e:
            error_count += 1
            # Hatalı resimleri (bozuk dosya vs) sessizce atla ama say
            continue

    # JSONL Kayıt
    with open(dest_path / "metadata.jsonl", "w") as f:
        for entry in metadata:
            json.dump(entry, f)
            f.write("\n")
            
    print(f"\n🎉 İŞLEM TAMAMLANDI!")
    print(f"📊 Toplam Başarılı: {processed_count}")
    print(f"🗑️  Hatalı/Atlanan: {error_count}")
    print(f"📂 Metadata: {dest_path / 'metadata.jsonl'}")

if __name__ == "__main__":
    # Kaggle datasetini buraya çıkardığını varsayıyoruz
    SOURCE = "data/raw_images" 
    DEST = "data/processed"
    
    if not os.path.exists(SOURCE):
        print(f"⚠️ HATA: '{SOURCE}' klasörü boş! Lütfen Kaggle datasetini buraya çıkarın.")
    else:
        process_images(SOURCE, DEST)