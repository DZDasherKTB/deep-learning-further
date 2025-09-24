# Deep Learning Further  
_By DZDasherKTB_

---

##  Overview  

This repository contains my deep learning explorations and implementations — everything from recommendation systems to state-of-the-art generative models — built **from scratch in PyTorch**.  
Along the way, I deeply studied research papers, mathematical foundations, and optimization techniques. What you see here is the result of a long, iterative journey through many subfields of AI/ML.

---

##  Repository Structure  

Here’s a high-level view of the directories/projects:

| Component | Description |
|---|---|
| **book_collaborative_filtering_recommendation_system** | My implementation and notes on collaborative filtering, content/hybrid methods, and recommendation system theory |
| **movie_recommendation_system** | Project applying recommendation techniques to movie data |
| **studying_dnn** | Experiments and notes on deep neural networks and foundational architectures |
| **Jouney till U-Nets** | Stepwise implementation and exploration of U-Net models for image segmentation |
| **Object Detection** | From algorithmic CV (SIFT, Gaussian) to RCNN-based detection pipelines implemented from scratch |
| **CGAN/ SHOE_SANDAL_BOOT** | Conditional GAN experiments on footwear datasets |
| **Diffusion_Model** | My scratch implementation of diffusion models for image generation |
| **Stable Diffusion** | Attempted full Stable Diffusion (VAE + UNet + cross-attention) under compute constraints |
| **.gitignore** | Files and folders excluded from version control |
| **README.md** | (This file) Explains the repo, your journey, and usage |

---

## 🛠️ Key Projects & Highlights  

### 1. **Recommendation Systems**  
- Implemented collaborative, content-based, and hybrid systems  
- Studied large-scale architectures (e.g. YouTube’s recommender systems)  
- Understood embedding strategies, similarity metrics, and retrieval pipelines  

### 2. **Segmentation (U-Net → DeepLab series)**  
- Built **U-Net** from scratch  
- Progressively studied and implemented **DeepLab v1 → v2 → v3+**  
  - Atrous convolution / dilated convolutions  
  - Refinement modules  
  - Encoder-decoder strategies  
- Applied to images & real-world video segmentation tasks  

### 3. **Object Detection & Localization**  
- Started with classical computer vision (SIFT, Gaussian filters, 3D rendering)  
- Then dived into deep models: R-CNN family, ROI pooling, IoU, bounding box regression  
- Designed and coded detection pipelines entirely in PyTorch (no high-level library shortcuts)  
- Understood YOLO architecture (though haven’t fully implemented it yet)  

### 4. **Generative Models**  
- Built **DCGAN**, **Conditional GAN**, and **StyleGAN** variants  
- Explored multimodal embeddings via **CLIP**  
- Implemented **diffusion models from scratch** on smaller datasets  

### 5. **Stable Diffusion (Prompt-to-Image)**  
- Recreated core components: VAE + UNet + cross-attention & residuals  
- Trained on an **RTX 3060** — faced compute/time constraints  
- Achieved ~0.8s/iteration optimizations; single epoch on 100k images took ~5 hours  
- Though results were limited by hardware, the insights into optimization, scaling, and tradeoffs were deeply educational  

---

##  What I Learned  

- **From-scratch implementation forces deep understanding** — no magic black boxes  
- Research → math → code → results is a **repetitive loop** that built intuition  
- Working under hardware constraints taught me optimization, pruning, efficiency tricks  
- Tradeoffs between model size, speed, and quality are not just theoretical — they’re real  

---

##  How to Use This Repo / Reproduce  

1. Clone the repo  
2. Dive into a module folder (e.g. `Diffusion_Model`)  
3. Read the notebooks / scripts and documentation  
4. Run experiments (you’ll need adequate GPU memory; many scripts assume PyTorch environment)  
5. (Optional) Extend or improve — many modules are intentionally modular  

---

##  What’s Next  

- Scale up multimodal and prompt-to-image generation  
- Explore **efficient training**, **model compression**, **distillation**, and **scalable pipelines**  
- Work on real-world datasets and deploy models  
- Experiment with recent SOTA models and novel architectures  

---

##  Let’s Connect  

I’m always open to collaboration, feedback, and interesting discussions.  
- Email: *dashpreetsinghhanda@gmail.com*  
- LinkedIn: *https://www.linkedin.com/in/dashpreet-singh-218403321/*  

If you're reviewing this, I hope my journey shows not just what I’ve built, but *how deeply I engage with the research, math, and engineering*.  

---

