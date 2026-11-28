# 🌸 Flower Image Classification with Deep Learning

This project classifies flower images into **5 classes** (Lilly, Lotus, Orchid, Sunflower and Tulip) using deep learning in **PyTorch**. It compares a **custom CNN built from scratch** with three **pretrained transfer-learning models**: **VGG16**, **ResNet18** and **DenseNet121**. It also includes a **Gradio web app** where you can upload a flower photo and pick which model classifies it.

## 📂 Dataset

- Flower images dataset with 5 classes (4,999 images in total)
- A balanced subset of **600 images per class** (3,000 images) was sampled
- Stratified split:

| Split      | Images |
|------------|--------|
| Train      | 2,100 (70%) |
| Validation | 450 (15%) |
| Test       | 450 (15%) |

All images are resized to 128×128 before training.

## 🧠 Models

| Model | Type | Details |
|-------|------|---------|
| **CNN** | Built from scratch | 3 conv layers (32 → 64 → 128) with ReLU, max pooling and dropout (0.5) |
| **VGG16** | Transfer learning | Pretrained on ImageNet, frozen feature layers, new 5-class output layer |
| **ResNet18** | Transfer learning | Pretrained on ImageNet, frozen backbone, new fully connected layer |
| **DenseNet121** | Transfer learning | Pretrained on ImageNet, frozen backbone, new classifier layer |

## ⚙️ Experiments

Each model was trained for **10 epochs** under three settings:

| Experiment | Optimizer | Learning Rate |
|------------|-----------|---------------|
| Exp1 | Adam | 0.001 |
| Exp2 | Adam | 0.0005 |
| Exp3 | SGD  | 0.001 |

For each model, the version with the best validation accuracy was kept and evaluated on the test set.

## 📊 Results

| Model | Test Accuracy | Parameters | Model Size |
|-------|---------------|------------|------------|
| CNN (from scratch) | 75.56% | 3.3 M | 12.6 MB |
| VGG16 | 83.78% | 134.3 M | 512.3 MB |
| ResNet18 | 82.22% | 11.2 M | 42.7 MB |
| **DenseNet121** | **86.00%** ✅ | 7.0 M | 27.1 MB |

**Key findings:**
- **DenseNet121 had the best test accuracy (86%)** while staying small and efficient. It classified Sunflower perfectly (100% recall).
- All three transfer-learning models beat the CNN built from scratch.
- VGG16 is accurate, but it is about 19× larger than DenseNet121.
- Adam beat SGD in every experiment.
- Sunflower was the easiest class to recognize, and Lilly was the hardest (it was most often confused with Lotus and Tulip).

### Training data size experiment
DenseNet121 was retrained on 25%, 50%, 75% and 100% of the training data:

| Training data | Validation Accuracy |
|---------------|---------------------|
| 25%  | 74.67% |
| 50%  | 80.89% |
| 75%  | 84.22% |
| 100% | 84.89% |

Validation accuracy goes up with more data, but the gain levels off after about 75%.

## 📈 Evaluation

Each model is evaluated with:
- Accuracy (train, validation and test)
- Classification report (precision, recall and F1-score per class)
- Confusion matrix
- Learning curves
- Parameter count and saved model size

## 🖥️ Gradio Demo

The notebook launches an interactive **Flower Classification System**:
1. Upload a flower image
2. Pick a model: CNN, VGG16, ResNet18 or DenseNet121
3. Get the predicted flower class

## 🛠️ Tech Stack

- Python, PyTorch, Torchvision
- scikit-learn (data splitting and metrics)
- NumPy, Pandas, Matplotlib
- Gradio (web interface)
- Google Colab (GPU training)

## 🚀 How to Run

1. Open the notebook in **Google Colab**.
2. Upload the flower dataset ZIP to your Google Drive and update `zip_path` in the notebook.
3. Turn on the GPU (*Runtime → Change runtime type → GPU*).
4. Run all cells to train, evaluate and launch the Gradio app.

```bash
pip install torch torchvision scikit-learn pandas matplotlib gradio
```

## 📁 Output Files

- `best_cnn_model.pth`, `best_vgg16_model.pth`, `best_resnet18_model.pth`, `best_densenet121_model.pth`: the saved model weights
- `cnn_results.csv`, `vgg_results.csv`, `resnet_results.csv`, `densenet_results.csv`: the experiment results

> ⚠️ The model weight files are large (VGG16 is about 512 MB), which is over GitHub's 100 MB file limit. Don't upload them directly. Use Git LFS or host them on Google Drive or Hugging Face.

## 👤 Author

**Sadeen Abusoud** (Student ID: 23110161)
