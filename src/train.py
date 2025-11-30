# Training loop will be implemented here

import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from diffusers import (
    ControlNetModel,
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
)
from transformers import AutoTokenizer, CLIPTextModel
from accelerate import Accelerator
from tqdm.auto import tqdm
import torch.nn.functional as F

# --- 1. AYARLAR (CONFIG) ---
MODEL_ID = "runwayml/stable-diffusion-v1-5"
OUTPUT_DIR = "models/my_controlnet"
DATA_DIR = "data/processed"
BATCH_SIZE = 1           # Bellek hatası alırsan 1'de kalsın, iyiyse 2-4 yapabilirsin
LEARNING_RATE = 1e-5
NUM_EPOCHS = 3           # Test için 3 epoch yeterli, sonra artırırız
SAVE_STEPS = 500         # Her 500 adımda bir kaydet

# --- 2. DATASET SINIFI ---
class Sketch2LifeDataset(Dataset):
    def __init__(self, data_dir, tokenizer):
        self.data = []
        self.root_dir = data_dir
        self.tokenizer = tokenizer
        self.metadata_path = os.path.join(data_dir, "metadata.jsonl")
        
        # Metadata dosyasını satır satır oku
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(f"Metadata bulunamadı: {self.metadata_path}")
            
        with open(self.metadata_path, 'r') as f:
            for line in f:
                try:
                    self.data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue # Bozuk satır varsa atla

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 1. Hedef Resim (Renkli Bina) -> [-1, 1] aralığına
        img_path = os.path.join(self.root_dir, item["image"])
        target_img = Image.open(img_path).convert("RGB")
        target_img = np.array(target_img).astype(np.float32) / 127.5 - 1.0
        target_img = torch.from_numpy(target_img).permute(2, 0, 1) # (Channels, Height, Width)
        
        # 2. Koşul Resmi (Canny Çizim) -> [0, 1] aralığına
        cond_path = os.path.join(self.root_dir, item["conditioning_image"])
        cond_img = Image.open(cond_path).convert("RGB")
        cond_img = np.array(cond_img).astype(np.float32) / 255.0
        cond_img = torch.from_numpy(cond_img).permute(2, 0, 1)
        
        # 3. Prompt (Metin)
        prompt = item["text"]
        inputs = self.tokenizer(
            prompt, max_length=77, padding="max_length", truncation=True, return_tensors="pt"
        )
        
        return {
            "pixel_values": target_img,
            "conditioning_pixel_values": cond_img,
            "input_ids": inputs.input_ids.squeeze(0)
        }

# --- 3. ANA EĞİTİM FONKSİYONU ---
def main():
    # Hızlandırıcıyı başlat (Mixed Precision otomatik algılanır)
    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=1)
    
    if accelerator.is_main_process:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"🚀 Eğitim Başlıyor! Model: {MODEL_ID}")
        print(f"📂 Veri Yolu: {DATA_DIR}")

    # --- Modelleri Yükle ---
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet")
    
    # ControlNet'i UNet ağırlıklarından kopyalayarak oluşturuyoruz
    if accelerator.is_main_process:
        print("🧠 ControlNet modeli başlatılıyor...")
    controlnet = ControlNetModel.from_unet(unet)
    
    # --- Freeze (Dondurma) ---
    # Sadece ControlNet eğitilecek, diğerleri sabit kalacak.
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)
    controlnet.train() 
    
    # Optimizer
    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=LEARNING_RATE)
    
    # Dataset & Loader
    dataset = Sketch2LifeDataset(DATA_DIR, tokenizer)
    train_dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # Noise Scheduler
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    
    # Accelerator Hazırlığı (Magic happens here)
    controlnet, optimizer, train_dataloader = accelerator.prepare(
        controlnet, optimizer, train_dataloader
    )
    
    # Modelleri GPU'ya gönder (Accelerator prepare yapmadıklarını elle atıyoruz)
    vae.to(accelerator.device)
    unet.to(accelerator.device)
    text_encoder.to(accelerator.device)

    # Eğitim Döngüsü
    global_step = 0
    
    for epoch in range(NUM_EPOCHS):
        progress_bar = tqdm(total=len(train_dataloader), disable=not accelerator.is_main_process, desc=f"Epoch {epoch}")
        
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(controlnet):
                # 1. Latent Uzaya Çevir (Resmi Sıkıştır)
                # float32 kullanmak VAE için daha güvenlidir
                latents = vae.encode(batch["pixel_values"].to(dtype=torch.float32)).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
                latents = latents.to(dtype=torch.float16 if accelerator.mixed_precision == "fp16" else torch.float32)

                # 2. Gürültü Ekle
                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                
                # 3. Metin Embedding'i
                encoder_hidden_states = text_encoder(batch["input_ids"])[0]
                
                # 4. ControlNet Tahmini
                down_block_res_samples, mid_block_res_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=batch["conditioning_pixel_values"].to(dtype=latents.dtype),
                    return_dict=False,
                )
                
                # 5. UNet Tahmini (ControlNet çıktıları ile birlikte)
                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                ).sample
                
                # 6. Loss (Hata) Hesapla
                loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
                
                # Backward
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()
            
            # Loglama
            progress_bar.update(1)
            progress_bar.set_postfix(loss=loss.item())
            global_step += 1
            
            # Ara Kayıt (Checkpoint)
            if global_step % SAVE_STEPS == 0:
                if accelerator.is_main_process:
                    save_path = os.path.join(OUTPUT_DIR, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path) # Tüm durumu kaydet
                    # Sadece modeli de ayrıca kaydedelim ki kolay yüklensin
                    controlnet.save_pretrained(save_path)
                    print(f"\n💾 Model kaydedildi: {save_path}")

    # Bitiş Kaydı
    if accelerator.is_main_process:
        print("\n🏆 Eğitim Tamamlandı! Final model kaydediliyor...")
        controlnet.save_pretrained(OUTPUT_DIR)
        print(f"✅ Model hazır: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()