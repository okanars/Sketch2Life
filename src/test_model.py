import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from PIL import Image
import cv2
import numpy as np
import os

# --- AYARLAR ---
BASE_MODEL = "runwayml/stable-diffusion-v1-5"
TRAINED_MODEL_PATH = "models/my_controlnet" # train.py buraya kaydediyor
OUTPUT_IMAGE = "output_test.png"

# Test için kullanılacak rastgele bir çizim (Validation)
# data/processed/conditioning klasöründen rastgele bir dosya seç
TEST_IMAGE_PATH = "data/processed/conditioning/Appartments_image_001.jpg" 
# NOT: Yukarıdaki dosya ismini kendi klasöründeki gerçek bir dosya ismiyle değiştir!

def main():
    # 1. Donanım ayarı (Mac ise "mps", NVIDIA ise "cuda", yoksa "cpu")
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
        
    print(f"🚀 Cihaz: {device}")
    print("⏳ Modeller yükleniyor...")

    # 2. Eğittiğimiz ControlNet'i yükle
    try:
        controlnet = ControlNetModel.from_pretrained(TRAINED_MODEL_PATH, torch_dtype=torch.float32)
    except OSError:
        print("⚠️ Henüz eğitilmiş model bulunamadı! 'train.py' en az 1 epoch bitirdi mi?")
        return

    # 3. Pipeline'ı kur
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_MODEL, controlnet=controlnet, torch_dtype=torch.float32
    )

    # Hızlandırıcı Scheduler (Daha az adımda daha iyi sonuç)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    
    # Bellek optimizasyonu (Mac için şart olabilir)
    pipe.enable_attention_slicing()
    pipe.to(device)

    # 4. Test Resmini Hazırla
    if not os.path.exists(TEST_IMAGE_PATH):
        print(f"❌ Test resmi bulunamadı: {TEST_IMAGE_PATH}")
        print("Lütfen kodun başındaki TEST_IMAGE_PATH değişkenine geçerli bir Canny çizimi yolu yazın.")
        return

    image = Image.open(TEST_IMAGE_PATH).convert("RGB")
    
    # 5. Üretim (Inference)
    print("🎨 Resim üretiliyor...")
    
    prompt = "architectural render of a modern building, photorealistic, 4k, high quality"
    negative_prompt = "low quality, bad quality, sketches, blurry, ugly, disfigured"
    
    output = pipe(
        prompt,
        image=image,
        negative_prompt=negative_prompt,
        num_inference_steps=20,
        guidance_scale=7.5,
    ).images[0]

    # 6. Kaydet
    output.save(OUTPUT_IMAGE)
    print(f"✅ Sonuç kaydedildi: {OUTPUT_IMAGE}")

if __name__ == "__main__":
    main()