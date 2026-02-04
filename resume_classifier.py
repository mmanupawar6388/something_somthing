"""
Resume Classification using RNN (LSTM)
=====================================
End-to-end implementation for classifying resumes into job categories.
Dataset: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
"""

import os
import numpy as np
import pandas as pd
import re
import string
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)

# Try to import kaggle, if not available, use alternative data loading
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False

# ========================
# CONFIGURATION
# ========================
class Config:
    # Model hyperparameters
    VOCAB_SIZE = 10000
    EMBEDDING_DIM = 128
    HIDDEN_DIM = 128
    NUM_LAYERS = 2
    DROPOUT = 0.3
    LEARNING_RATE = 0.001
    
    # Training hyperparameters
    BATCH_SIZE = 32
    EPOCHS = 20
    MAX_SEQUENCE_LENGTH = 500
    
    # Paths
    DATA_PATH = 'data/'
    MODEL_PATH = 'models/'
    LOG_PATH = 'logs/'


# ========================
# DATA PREPROCESSING
# ========================
class TextPreprocessor:
    """Text preprocessing for resume data"""
    
    def __init__(self):
        self.stop_words = {
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
            "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
            'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
            'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
            'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do',
            'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because',
            'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against',
            'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
            'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
            'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
            'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
            'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
            'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're',
            've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't",
            'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't",
            'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn',
            "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren',
            "weren't", 'won', "won't", 'wouldn', "wouldn't"
        }
    
    def clean_text(self, text):
        """Clean and preprocess text"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        
        # Remove special characters and digits (keep only letters and spaces)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove short words (less than 2 characters)
        words = text.split()
        words = [w for w in words if len(w) > 2]
        
        # Remove stop words
        words = [w for w in words if w not in self.stop_words]
        
        return ' '.join(words)
    
    def preprocess_dataframe(self, df, text_column='Resume', category_column='Category'):
        """Preprocess entire dataframe"""
        print("Preprocessing text data...")
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        
        # Remove empty texts
        df = df[df['cleaned_text'].str.len() > 0]
        
        print(f"Preprocessing complete. Samples: {len(df)}")
        return df


# ========================
# VOCABULARY AND TOKENIZER
# ========================
class Vocabulary:
    """Build vocabulary from text corpus"""
    
    def __init__(self, freq_threshold=2):
        self.itos = {0: "<PAD>", 1: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<UNK>": 1}
        self.freq_threshold = freq_threshold
    
    def __len__(self):
        return len(self.itos)
    
    def build_vocabulary(self, sentence_list):
        """Build vocabulary from list of sentences"""
        frequencies = Counter()
        idx = 2
        
        for sentence in sentence_list:
            for word in sentence.split():
                frequencies[word] += 1
        
        # Add words that meet frequency threshold
        for word, count in frequencies.items():
            if count >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1
        
        print(f"Vocabulary size: {len(self)}")
    
    def numericalize(self, text):
        """Convert text to indices"""
        return [
            self.stoi[token] if token in self.stoi else self.stoi["<UNK>"]
            for token in text.split()
        ]


class Tokenizer:
    """Text tokenization and padding"""
    
    def __init__(self, vocab_size=Config.VOCAB_SIZE, max_len=Config.MAX_SEQUENCE_LENGTH):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.vocab = Vocabulary(freq_threshold=2)
    
    def fit(self, texts):
        """Fit tokenizer on texts"""
        self.vocab.build_vocabulary(texts)
        
        if len(self.vocab) > self.vocab_size:
            # Trim vocabulary to max size
            self.vocab.itos = {i: self.vocab.itos[i] for i in range(min(len(self.vocab), self.vocab_size))}
            self.vocab.stoi = {word: idx for word, idx in self.vocab.stoi.items() if idx < self.vocab_size}
    
    def transform(self, texts):
        """Transform texts to sequences"""
        sequences = []
        for text in texts:
            seq = self.vocab.numericalize(text)
            # Truncate or pad
            if len(seq) > self.max_len:
                seq = seq[:self.max_len]
            else:
                seq = seq + [0] * (self.max_len - len(seq))
            sequences.append(seq)
        
        return np.array(sequences)
    
    def get_vocab_size(self):
        return len(self.vocab)


# ========================
# RNN MODEL
# ========================
class AttentionLayer(tf.keras.layers.Layer):
    """Attention mechanism for RNN"""
    
    def __init__(self, units):
        super(AttentionLayer, self).__init__()
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V = tf.keras.layers.Dense(1)
    
    def call(self, query, values):
        # query: (batch_size, hidden_dim)
        # values: (batch_size, timesteps, hidden_dim)
        
        # Expand query to match timesteps
        query_with_time_axis = tf.expand_dims(query, 1)
        
        # Compute attention scores
        score = self.V(tf.nn.tanh(self.W1(query_with_time_axis) + self.W2(values)))
        
        # Softmax to get attention weights
        attention_weights = tf.nn.softmax(score, axis=1)
        
        # Weighted sum of values
        context_vector = attention_weights * values
        context_vector = tf.reduce_sum(context_vector, axis=1)
        
        return context_vector, attention_weights


class ResumeClassifierRNN(tf.keras.Model):
    """RNN-based resume classifier"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, 
                 num_layers=2, dropout=0.3):
        super(ResumeClassifierRNN, self).__init__()
        
        self.embedding = tf.keras.layers.Embedding(
            vocab_size, 
            embedding_dim,
            mask_zero=True
        )
        
        # Bidirectional LSTM layers
        self.lstm_layers = []
        for i in range(num_layers):
            return_sequences = (i < num_layers - 1)
            self.lstm_layers.append(
                tf.keras.layers.Bidirectional(
                    tf.keras.layers.LSTM(
                        hidden_dim // 2,  # Since bidirectional
                        return_sequences=return_sequences,
                        dropout=dropout if i == num_layers - 1 else 0
                    ),
                    name=f'bidirectional_lstm_{i}'
                )
            )
        
        # Attention mechanism
        self.attention = AttentionLayer(hidden_dim)
        
        # Classification layers
        self.dropout = tf.keras.layers.Dropout(dropout)
        self.dense1 = tf.keras.layers.Dense(hidden_dim, activation='relu')
        self.dense2 = tf.keras.layers.Dense(hidden_dim // 2, activation='relu')
        self.output_layer = tf.keras.layers.Dense(num_classes, activation='softmax')
    
    def call(self, inputs, training=False):
        # Embedding: (batch_size, seq_len) -> (batch_size, seq_len, embedding_dim)
        embedded = self.embedding(inputs)
        
        # Pass through LSTM layers
        x = embedded
        for lstm in self.lstm_layers:
            x = lstm(x)
        
        # Get the last hidden state for attention
        # For attention, we use the output of the last LSTM
        context, attention_weights = self.attention(x[:, -1, :], x)
        
        # Classification
        x = self.dropout(context)
        x = self.dense1(x)
        x = self.dropout(x)
        x = self.dense2(x)
        x = self.dropout(x)
        output = self.output_layer(x)
        
        return output
    
    def get_attention_weights(self, inputs):
        """Get attention weights for interpretability"""
        embedded = self.embedding(inputs)
        x = embedded
        for lstm in self.lstm_layers:
            x = lstm(x)
        _, attention_weights = self.attention(x[:, -1, :], x)
        return attention_weights


# ========================
# DATA LOADING
# ========================
def load_kaggle_dataset():
    """Load dataset from Kaggle"""
    if not KAGGLE_AVAILABLE:
        print("Kaggle API not available. Please install kaggle: pip install kaggle")
        return None
    
    api = KaggleApi()
    api.authenticate()
    
    # Download dataset
    api.dataset_download_files('snehaanbhawal/resume-dataset', path=Config.DATA_PATH, unzip=True)
    
    # Find and load CSV
    files = os.listdir(Config.DATA_PATH)
    csv_files = [f for f in files if f.endswith('.csv')]
    
    if csv_files:
        return pd.read_csv(os.path.join(Config.DATA_PATH, csv_files[0]))
    
    return None


def create_sample_dataset():
    """Create sample dataset for demonstration"""
    resumes = [
        ("Experienced software engineer with expertise in Python, Java, and machine learning algorithms. "
         "Led development of cloud-native applications using AWS and Docker. Strong background in data structures "
         "and algorithms with 5 years of experience in full-stack development.", "Software Engineer"),
        
        ("Human resources professional with expertise in talent acquisition, employee relations, and HRIS systems. "
         "Managed recruitment for Fortune 500 companies. Strong background in labor law and compliance.", "HR"),
        
        ("Marketing specialist with digital marketing expertise, SEO, content strategy, and social media management. "
         "Increased brand awareness by 200% through targeted campaigns. Experience with Google Analytics and CRM tools.", "Marketing"),
        
        ("Sales executive with proven track record in B2B sales, client relationships, and revenue growth. "
         "Expert in cold calling, negotiation, and closing deals. Managed portfolio of enterprise clients.", "Sales"),
        
        ("Data scientist with PhD in statistics, expertise in machine learning, deep learning, and data visualization. "
         "Published research in top conferences. Proficient in Python, R, SQL, and big data technologies.", "Data Science"),
        
        ("Financial analyst with CFA certification, expertise in financial modeling, risk assessment, and investment analysis. "
         "Managed portfolios worth $50M+. Strong background in accounting and market research.", "Finance"),
        
        ("Graphic designer with expertise in Adobe Creative Suite, UI/UX design, and brand identity. "
         "Created award-winning designs for Fortune 500 companies. Proficient in Figma, Sketch, and prototyping.", "Design"),
        
        ("Project manager with PMP certification, expertise in Agile, Scrum, and waterfall methodologies. "
         "Delivered projects on time and under budget. Managed cross-functional teams of 20+ members.", "Project Management"),
        
        ("Customer success manager with expertise in client onboarding, retention strategies, and account management. "
         "Improved customer retention by 35%. Strong communication and problem-solving skills.", "Customer Support"),
        
        ("DevOps engineer with expertise in CI/CD, Kubernetes, Terraform, and cloud infrastructure. "
         "Automated deployment pipelines reducing release time by 60%. Proficient in AWS, Azure, and GCP.", "DevOps"),
        
        ("Legal counsel with JD degree, expertise in corporate law, contracts, and intellectual property. "
         "Represented clients in mergers and acquisitions. Strong negotiation skills.", "Legal"),
        
        ("Operations manager with expertise in supply chain optimization, process improvement, and lean manufacturing. "
         "Reduced operational costs by 25%. Strong analytical and leadership skills.", "Operations"),
        
        ("Healthcare professional with nursing degree, expertise in patient care, medical terminology, and HIPAA compliance. "
         "Managed patient records and coordinated care teams. Strong interpersonal skills.", "Healthcare"),
        
        ("Education professional with teaching certification, expertise in curriculum development and assessment. "
         "Improved student outcomes by 40% through innovative teaching methods. Strong communication skills.", "Education"),
        
        ("Research scientist with PhD in computer vision, expertise in deep learning, object detection, and robotics. "
         "Published 20+ papers in top journals. Proficient in PyTorch, TensorFlow, and OpenCV.", "Research"),
        
        ("Business analyst with MBA, expertise in requirements gathering, process mapping, and data analysis. "
         "Led digital transformation initiatives. Proficient in SQL, Tableau, and Excel.", "Business Analyst"),
        
        ("Quality assurance engineer with expertise in test automation, Selenium, and CI/CD pipelines. "
         "Implemented QA processes reducing defects by 50%. Proficient in Python and Java.", "QA Engineer"),
        
        ("System administrator with expertise in Linux, Windows Server, and network security. "
         "Managed infrastructure for 1000+ users. Strong background in cloud computing and virtualization.", "System Administrator"),
        
        ("Technical writer with expertise in API documentation, user guides, and technical content. "
         "Created documentation for complex software products. Proficient in Markdown, Git, and documentation tools.", "Technical Writer"),
        
        ("Product manager with expertise in product strategy, roadmap planning, and agile methodologies. "
         "Launched products generating $10M+ revenue. Strong analytical and communication skills.", "Product Manager"),
    ]
    
    df = pd.DataFrame(resumes, columns=['Resume', 'Category'])
    return df


def load_data(data_path=None):
    """Load dataset from Kaggle or create sample"""
    if data_path and os.path.exists(data_path):
        # Try to load from local path
        files = os.listdir(data_path)
        csv_files = [f for f in files if f.endswith('.csv')]
        if csv_files:
            return pd.read_csv(os.path.join(data_path, csv_files[0]))
    
    # Try Kaggle
    df = load_kaggle_dataset()
    if df is not None:
        return df
    
    # Create sample dataset
    print("Creating sample dataset for demonstration...")
    return create_sample_dataset()


# ========================
# TRAINING PIPELINE
# ========================
class ResumeClassifier:
    """End-to-end resume classifier"""
    
    def __init__(self, config=Config):
        self.config = config
        self.preprocessor = TextPreprocessor()
        self.tokenizer = None
        self.label_encoder = None
        self.model = None
        self.history = None
    
    def prepare_data(self, df, text_column='Resume', category_column='Category'):
        """Prepare data for training"""
        print("=" * 60)
        print("DATA PREPARATION")
        print("=" * 60)
        
        # Preprocess text
        df = self.preprocessor.preprocess_dataframe(df, text_column, category_column)
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(df['Category'])
        num_classes = len(self.label_encoder.classes_)
        
        print(f"\nCategories ({num_classes}):")
        for i, cat in enumerate(self.label_encoder.classes_):
            count = (y == i).sum()
            print(f"  {i+1}. {cat}: {count} samples")
        
        # Initialize tokenizer
        self.tokenizer = Tokenizer(
            vocab_size=self.config.VOCAB_SIZE,
            max_len=self.config.MAX_SEQUENCE_LENGTH
        )
        self.tokenizer.fit(df['cleaned_text'].tolist())
        
        # Transform texts to sequences
        X = self.tokenizer.transform(df['cleaned_text'].tolist())
        
        print(f"\nData shape: X={X.shape}, y={y.shape}")
        print(f"Vocabulary size: {self.tokenizer.get_vocab_size()}")
        
        return X, y, num_classes
    
    def build_model(self, vocab_size, num_classes):
        """Build the RNN model"""
        print("\n" + "=" * 60)
        print("MODEL ARCHITECTURE")
        print("=" * 60)
        
        self.model = ResumeClassifierRNN(
            vocab_size=vocab_size,
            embedding_dim=self.config.EMBEDDING_DIM,
            hidden_dim=self.config.HIDDEN_DIM,
            num_classes=num_classes,
            num_layers=self.config.NUM_LAYERS,
            dropout=self.config.DROPOUT
        )
        
        # Compile model
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model.summary()
        
        return self.model
    
    def train(self, X, y, num_classes, validation_split=0.2):
        """Train the model"""
        print("\n" + "=" * 60)
        print("TRAINING")
        print("=" * 60)
        
        # Build model
        self.build_model(self.tokenizer.get_vocab_size(), num_classes)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        print(f"\nTraining samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        
        # Create callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=3,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                os.path.join(self.config.MODEL_PATH, 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config.EPOCHS,
            batch_size=self.config.BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model"""
        print("\n" + "=" * 60)
        print("EVALUATION")
        print("=" * 60)
        
        # Predictions
        y_pred_proba = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nTest Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            y_test, 
            y_pred, 
            target_names=self.label_encoder.classes_
        ))
        
        return accuracy, y_pred, y_pred_proba
    
    def predict(self, text):
        """Predict category for a single resume text"""
        # Preprocess
        cleaned_text = self.preprocessor.clean_text(text)
        
        # Tokenize
        sequence = self.tokenizer.transform([cleaned_text])
        
        # Predict
        prediction = self.model.predict(sequence, verbose=0)
        predicted_idx = np.argmax(prediction[0])
        confidence = prediction[0][predicted_idx]
        
        category = self.label_encoder.inverse_transform([predicted_idx])[0]
        
        # Get top 3 predictions
        top_3_idx = np.argsort(prediction[0])[-3:][::-1]
        top_3 = [(self.label_encoder.inverse_transform([idx])[0], prediction[0][idx]) 
                 for idx in top_3_idx]
        
        return {
            'predicted_category': category,
            'confidence': float(confidence),
            'top_predictions': top_3
        }
    
    def explain_prediction(self, text):
        """Get attention weights for interpretability"""
        cleaned_text = self.preprocessor.clean_text(text)
        sequence = self.tokenizer.transform([cleaned_text])
        
        # Get attention weights
        attention_weights = self.model.get_attention_weights(sequence)
        attention_weights = attention_weights.numpy()
        
        return {
            'text': cleaned_text,
            'attention_weights': attention_weights.tolist()
        }
    
    def save_model(self, path=None):
        """Save the model"""
        if path is None:
            path = os.path.join(self.config.MODEL_PATH, 'resume_classifier')
        
        # Save model
        self.model.save(os.path.join(path, 'model.h5'))
        
        # Save tokenizer
        import pickle
        with open(os.path.join(path, 'tokenizer.pkl'), 'wb') as f:
            pickle.dump(self.tokenizer, f)
        
        # Save label encoder
        with open(os.path.join(path, 'label_encoder.pkl'), 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        print(f"Model saved to: {path}")
    
    def load_model(self, path):
        """Load a saved model"""
        # Load model
        self.model = tf.keras.models.load_model(os.path.join(path, 'model.h5'))
        
        # Load tokenizer
        import pickle
        with open(os.path.join(path, 'tokenizer.pkl'), 'rb') as f:
            self.tokenizer = pickle.load(f)
        
        # Load label encoder
        with open(os.path.join(path, 'label_encoder.pkl'), 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        print(f"Model loaded from: {path}")


# ========================
# MAIN EXECUTION
# ========================
def main():
    """Main execution function"""
    print("=" * 60)
    print("RESUME CLASSIFICATION USING RNN")
    print("=" * 60)
    
    # Create directories
    os.makedirs(Config.DATA_PATH, exist_ok=True)
    os.makedirs(Config.MODEL_PATH, exist_ok=True)
    os.makedirs(Config.LOG_PATH, exist_ok=True)
    
    # Load data
    df = load_data(Config.DATA_PATH)
    
    if df is None or len(df) == 0:
        print("Error: Could not load dataset")
        return
    
    print(f"\nDataset loaded: {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    
    # Initialize classifier
    classifier = ResumeClassifier(Config)
    
    # Prepare data
    X, y, num_classes = classifier.prepare_data(df)
    
    # Train
    history = classifier.train(X, y, num_classes)
    
    # Evaluate
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    accuracy, y_pred, y_pred_proba = classifier.evaluate(X_test, y_test)
    
    # Save model
    classifier.save_model()
    
    # Demo predictions
    print("\n" + "=" * 60)
    print("DEMO PREDICTIONS")
    print("=" * 60)
    
    sample_resumes = [
        "Senior Python developer with Django and Flask experience. Led agile teams and implemented CI/CD pipelines.",
        "Recruitment specialist focused on technical hiring. Managed campus recruitment programs for top universities.",
        "Digital marketing manager with expertise in SEO, SEM, and social media advertising. Increased ROI by 150%."
    ]
    
    for resume in sample_resumes:
        result = classifier.predict(resume)
        print(f"\nResume: {resume[:80]}...")
        print(f"Predicted Category: {result['predicted_category']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("Top Predictions:")
        for cat, conf in result['top_predictions']:
            print(f"  - {cat}: {conf:.4f}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    
    return classifier, history


if __name__ == "__main__":
    main()
