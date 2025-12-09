# AI Facial Similarity & Human Detection System

### Dataset: CelebA • Framework: PyTorch + FaceNet • UI: Streamlit

Acest proiect implementează un sistem AI care:

- detectează fața dintr-o imagine
- extrage vectori de caracteristici (embeddings 512-d)
- compară embedding-ul cu baza CelebA
- decide dacă imaginea conține o față UMANĂ
- calculează procentul de similaritate cu fețele din CelebA
- afișează Top-K rezultate similare

---

## 🔧 Instalare & Setup

### 1. Creează mediul virtual

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows
```
