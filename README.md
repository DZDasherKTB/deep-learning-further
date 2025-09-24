# 🌌 Deep Learning Further  
_By [DZDasherKTB](https://github.com/DZDasherKTB)_  

<p align="center">
  <img src="https://img.shields.io/badge/Framework-PyTorch-red?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/Language-Python-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Focus-Deep%20Learning%20Research-green?style=for-the-badge&logo=opencv" />
  <img src="https://img.shields.io/badge/Status-Learning%20%26%20Building-success?style=for-the-badge" />
</p>

---

## 🚀 About This Repository  

This repo is the **record of my AI journey** — a path that began with deep learning fundamentals, then expanded into:  

- **Recommendation Systems**  
- **Computer Vision (Segmentation & Detection)**  
- **Generative Models (GANs, Diffusion, Stable Diffusion)**  
- **Scaling, optimization, and handling compute constraints**  

Unlike typical implementations that rely on high-level libraries, I have **built every model from scratch in PyTorch**, re-deriving the math, reading research papers, and coding the layers, losses, and training pipelines myself.  

This README is not just documentation — it’s also my **storyboard of learnings, failures, and breakthroughs**.  

---

## 📂 Repository Map  

<details>
<summary><b>🗂️ Expand to view folders</b></summary>

| Folder | Description |
|--------|-------------|
| `book_collaborative_filtering_recommendation_system` | Collaborative filtering, content/hybrid recsys implementations |
| `movie_recommendation_system` | Applied recommendation system on movie dataset |
| `studying_dnn` | Notes + experiments on neural network fundamentals |
| `Jouney till U-Nets` | U-Net implementations & experiments for image segmentation |
| `Object Detection` | RCNN implementations, SIFT/ORB/algorithmic CV notes |
| `CGAN/SHOE_SANDAL_BOOT` | Conditional GAN experiments on footwear dataset |
| `Diffusion_Model` | Diffusion model implementation (flower dataset) |
| `Stable Diffusion` | Attempted full Stable Diffusion pipeline (VAE + UNet + cross-attention) |
</details>

---

## 🧩 My Learning Phases  

### 1️⃣ **Recommendation Systems**  
- Built **collaborative filtering, content-based, and hybrid** approaches.  
- Studied **YouTube’s deep recommendation system paper** & Instagram’s large-scale personalization engine.  
- Explored **embedding-based retrieval** and **candidate ranking** pipelines.  
- Learned how **scalability and personalization trade-offs** shape industrial systems.  

---

### 2️⃣ **Segmentation Models**  
- Implemented **U-Net from scratch**.  
- Progressed step-by-step through the **DeepLab series**:  
  - **v1** → atrous convolutions for large receptive fields  
  - **v2** → multi-scale context refinement  
  - **v3+** → encoder-decoder with advanced refinement modules  
- Applied on **images and real-world video segmentation**, achieving strong results.  

📌 *Research papers read:* Chen et al. "DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs".  

---

### 3️⃣ **Object Detection**  
- Started with **classical computer vision**:  
  - SIFT, Gaussian filters, edge detectors  
  - 3D image rendering and mapping concepts  
- Transitioned into **deep learning approaches**:  
  - R-CNN → Fast R-CNN → Faster R-CNN  
  - Understood ROI pooling, IoU, anchor boxes, VOC/COCO datasets  
- Implemented detection pipelines **in PyTorch, from scratch**.  
- Studied **YOLO architecture** (grid partitioning, bounding box regression, class confidence).  

---

### 4️⃣ **Generative Models (GANs)**  
- Built **DCGAN** for simple generation.  
- Extended into **Conditional GAN** (shoe/sandal dataset).  
- Explored **StyleGAN** principles for high-quality generation.  
- Learned how generator/discriminator dynamics evolve during training.  

📌 *Research papers read:* Goodfellow et al. "Generative Adversarial Nets", Karras et al. "Progressive Growing of GANs".  

---

### 5️⃣ **Diffusion Models**  
- Understood the **mathematical process of forward Gaussian noise addition** and reverse denoising.  
- Implemented a **diffusion model from scratch** on a flower dataset.  
- Learned how diffusion differs fundamentally from GANs (stability, iterative refinement).  

📌 *Research papers read:* Ho et al. "Denoising Diffusion Probabilistic Models (DDPM)".  

---

### 6️⃣ **Stable Diffusion (Multimodal Prompt-to-Image)**  
- Implemented **VAE encoder/decoder** and **UNet with cross-attention**.  
- Trained on RTX 3060 (limited GPU):  
  - ~0.8s/iteration after optimizations  
  - 1 epoch on 100k images → ~5 hours  
- Learned **trade-offs between training scale, output quality, and efficiency**.  
- Experimented with **optimizations, pruning, and reduced architectures**.  

📌 *Research papers read:* Rombach et al. "High-Resolution Image Synthesis with Latent Diffusion Models".  

---

## 🔬 Core Skills Demonstrated  

✔️ **PyTorch (from-scratch modeling)**  
✔️ **Mathematical rigor (losses, optimization, embeddings, convolutions)**  
✔️ **Paper-to-code translation** (taking research → math → implementation → experiments)  
✔️ **Model scaling & optimization under hardware limits**  
✔️ **Deep understanding of recommender systems, CV, and generative AI**  

---

## 📌 Usage Instructions  

Clone the repo:  

```bash
git clone https://github.com/DZDasherKTB/deep-learning-further.git
cd deep-learning-further
