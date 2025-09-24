# Deep Learning Further  
_By [DZDasherKTB](https://github.com/DZDasherKTB)_ ✨  

<p align="center">
  <img src="https://img.shields.io/badge/Framework-PyTorch-red?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/Language-Python-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Focus-Computer%20Vision-green?style=for-the-badge&logo=opencv" />
  <img src="https://img.shields.io/badge/Status-Active-success?style=for-the-badge" />
</p>

---

## 🚀 Overview  

This repo documents my **deep learning journey** — implementing and studying everything from **recommendation systems** to **diffusion models**.  
Unlike typical tutorials, everything here is **from scratch in PyTorch**. My focus: understanding the *mathematical foundations, research papers, and architectural innovations* that shaped today’s SOTA models.  

---

## 📂 Repository Map  

<details>
<summary><b>🗂️ Project Structure (click to expand)</b></summary>

| Folder | Description |
|--------|-------------|
| `book_collaborative_filtering_recommendation_system` | Collaborative filtering, content/hybrid recsys implementations |
| `movie_recommendation_system` | End-to-end recommendation system on movie data |
| `studying_dnn` | Neural network fundamentals and experiments |
| `Jouney till U-Nets` | U-Net implementations for segmentation |
| `Object Detection` | RCNN family implementations, classic CV methods |
| `CGAN/SHOE_SANDAL_BOOT` | Conditional GAN on footwear dataset |
| `Diffusion_Model` | Diffusion models from scratch (flower dataset) |
| `Stable Diffusion` | VAE + UNet + cross-attention implementation |
</details>

---

## 🛠️ Key Projects  

### 🔹 Recommendation Systems  
- Collaborative, content-based & hybrid approaches  
- Studied **YouTube’s deep recommendation paper** + Instagram’s architecture  
- Focused on embeddings, retrieval strategies & scalability  

### 🔹 Image Segmentation  
- Implemented **U-Net**  
- Explored **DeepLab v1 → v2 → v3+**  
  - Atrous convolutions, refinement, encoder-decoder  
- Applied segmentation to both **images and videos**  

### 🔹 Object Detection  
- Classic CV: **SIFT, Gaussian filters, 3D rendering**  
- Deep learning: **R-CNN family**, ROI pooling, IoU  
- **YOLO concepts studied** (grid, bbox regression, confidence scoring)  
- Implemented RCNN pipeline **in PyTorch from scratch**  

### 🔹 Generative Models  
- Built **DCGAN, Conditional GAN, StyleGAN**  
- Explored **CLIP embeddings**  
- Implemented **diffusion models from scratch**  

### 🔹 Stable Diffusion  
- Recreated **VAE + UNet + cross-attention**  
- Local training on **RTX 3060** (compute-constrained but optimized to ~0.8s/iter)  
- Learned tradeoffs between **scale, performance, efficiency**  

---

## 💡 Learnings  

✔️ Implementing from scratch forces mastery of **math & design tradeoffs**  
✔️ Hardware bottlenecks = opportunity for **optimization & creativity**  
✔️ Research → math → code → results is my **core loop**  

---

## 📌 Usage  

Clone and explore:  

```bash
git clone https://github.com/DZDasherKTB/deep-learning-further.git
cd deep-learning-further
