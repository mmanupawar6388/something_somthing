# Resume Classification with RNN

End-to-end implementation for classifying resumes into job categories using Recurrent Neural Networks (LSTM) with attention mechanism.

## Dataset

Source: [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)

The dataset contains resumes categorized into various job categories such as:
- Software Engineer
- HR
- Marketing
- Sales
- Data Science
- Finance
- Design
- And more...

## Project Structure

```
.
├── resume_classifier.py          # Main TensorFlow implementation
├── resume_classifier_pytorch.py  # PyTorch implementation
├── resume_classifier_enhanced.py # Enhanced PyTorch with synthetic data
├── resume_classifier_improved.py # Improved model with better hyperparameters
├── app.py                        # Streamlit web interface
├── demo3.py                      # Interactive CLI demo
├── requirements.txt              # Dependencies
├── README.md                     # This file
├── data/                         # Dataset directory
├── models/                       # Saved models
└── plots/                        # Training plots
```

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# For Kaggle API (optional)
pip install kaggle
```

## Usage

### 1. Download Dataset

Option A: Kaggle API
```bash
# Set up Kaggle credentials
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_key

python resume_classifier.py
```

Option B: Manual Download
1. Download from [Kaggle](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
2. Extract to `data/` directory

### 2. Run Training

```bash
# Standard PyTorch version
python resume_classifier_pytorch.py

# Enhanced version with synthetic data augmentation
python resume_classifier_enhanced.py

# Improved version with better hyperparameters
python resume_classifier_improved.py
```

### 3. Web Interface (Streamlit)

```bash
streamlit run app.py
```

This will open a web browser where you can:
- Paste resume text for classification
- Upload CSV files for batch classification
- View confidence scores and top predictions

### 4. Interactive Demo

```bash
python demo3.py
```

This provides a CLI-based interactive demo for classifying resumes.

### 5. Use as a Library

```python
from resume_classifier_enhanced import ResumeClassifier, Config

# Initialize classifier
classifier = ResumeClassifier(Config)

# Load and prepare data
df = pd.read_csv('data/resume.csv')
X, y, num_classes = classifier.prepare_data(df)

# Train
classifier.train(X, y, num_classes)

# Predict
result = classifier.predict("Your resume text here...")
print(result)
```

## Model Architecture

```
Embedding Layer (vocab_size -> embedding_dim)
    ↓
Bidirectional LSTM Layer 1
    ↓
Bidirectional LSTM Layer 2
    ↓
Attention Mechanism
    ↓
Dense Layers (128 -> 64)
    ↓
Output Layer (num_classes)
```

### Key Features:
- **Bidirectional LSTM**: Captures context from both directions
- **Attention Mechanism**: Focuses on important parts of the resume
- **Dropout**: Prevents overfitting
- **Early Stopping**: Automatic training termination
- **Learning Rate Reduction**: Adaptive learning rate

## Text Preprocessing

The pipeline includes comprehensive text preprocessing:
- Lowercasing
- URL and email removal
- Special character removal
- Stop word removal
- Short word filtering

## Training Configuration

```python
# Standard Configuration
VOCAB_SIZE = 10000
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 20
MAX_SEQUENCE_LENGTH = 500

# Improved Configuration (resume_classifier_improved.py)
VOCAB_SIZE = 15000
EMBEDDING_DIM = 256
HIDDEN_DIM = 256
NUM_LAYERS = 3
DROPOUT = 0.4
LEARNING_RATE = 0.002
BATCH_SIZE = 16
EPOCHS = 50
MAX_SEQUENCE_LENGTH = 300
```

## Results

Expected performance varies based on dataset size. Typical accuracy:
- Small datasets (~200 samples): 70-80%
- Medium datasets (~1000 samples): 80-90%
- Large datasets (~2000+ samples): 90%+

## Inference

```python
# Single prediction
result = classifier.predict("Experienced software engineer with Python expertise...")

# Result contains:
# {
#     'category': 'Software Engineer',
#     'confidence': 0.85
# }
```

## Saving and Loading Models

```python
# Save
classifier.save_model('models/my_model.pt')

# Load
classifier.load_model('models/my_model.pt')
```

## Requirements

- Python 3.8+
- PyTorch 2.0+ or TensorFlow 2.10+
- 8GB RAM (16GB recommended)
- GPU recommended for faster training

## Web Interface Features

The Streamlit web interface (`app.py`) provides:
- Real-time resume classification
- Confidence visualization
- Batch processing for CSV files
- Top-5 predictions with probabilities
- Downloadable results

## License

MIT License
