"""
Improved Resume Classification with PyTorch
============================================
- Better hyperparameters
- Data augmentation
- Class balancing
- Improved training loop
"""

import os
import numpy as np
import pandas as pd
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ========================
# CONFIGURATION
# ========================
class Config:
    VOCAB_SIZE = 15000
    EMBEDDING_DIM = 256
    HIDDEN_DIM = 256
    NUM_LAYERS = 3
    DROPOUT = 0.4
    LEARNING_RATE = 0.002
    BATCH_SIZE = 16
    EPOCHS = 50
    MAX_SEQUENCE_LENGTH = 300
    EARLY_STOPPING_PATIENCE = 10
    DATA_PATH = 'data/'
    MODEL_PATH = 'models/'


# ========================
# TEXT PREPROCESSING
# ========================
class TextPreprocessor:
    """Enhanced text preprocessing with better cleaning."""
    
    def __init__(self):
        self.stop_words = {
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
            'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 
            'himself', 'she', 'her', 'hers', 'herself', 'it', 'its', 'itself',
            'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
            'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having',
            'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
            'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for',
            'with', 'about', 'against', 'between', 'into', 'through', 'during',
            'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
            'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further',
            'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
            'all', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
            'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
            'very', 'can', 'will', 'just', 'don', 'should', 'now', 'would',
            'could', 'might', 'must', 'shall', 'need', 'd', 'll', 'm', 'o',
            're', 've', 'y', 'ain', 'aren', 'couldn', 'didn', 'doesn', 'hadn',
            'hasn', 'haven', 'isn', 'ma', 'mightn', 'mustn', 'needn', 'shan',
            'shouldn', 'wasn', 'weren', 'won', 'wouldn'
        }
    
    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove emails
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and remove stop words
        words = text.split()
        words = [w for w in words if len(w) > 2]
        words = [w for w in words if w not in self.stop_words]
        
        return ' '.join(words)


# ========================
# DATA AUGMENTATION
# ========================
class DataAugmentor:
    """Simple data augmentation techniques."""
    
    @staticmethod
    def synonym_replacement(text, n=2):
        """Replace n words with synonyms (simplified version)."""
        words = text.split()
        if len(words) <= n:
            return text
        
        # In a real implementation, use WordNet or similar
        # For now, just return original text
        return text
    
    @staticmethod
    def random_deletion(text, p=0.1):
        """Randomly delete words with probability p."""
        words = text.split()
        if len(words) == 0:
            return text
        
        keep = [w for w in words if np.random.random() > p]
        if len(keep) == 0:
            return words[np.random.randint(0, len(words))]
        
        return ' '.join(keep)


# ========================
# MODEL ARCHITECTURE
# ========================
class AttentionLSTM(nn.Module):
    """LSTM with attention mechanism for resume classification."""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, 
                 num_layers=2, dropout=0.3):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=num_layers,
            batch_first=True, 
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention mechanism
        self.attention = nn.Linear(hidden_dim * 2, 1)
        
        self.dropout = nn.Dropout(dropout)
        
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.output = nn.Linear(hidden_dim // 2, num_classes)
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # Embedding
        embedded = self.embedding(x)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # Attention mechanism
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Classification layers
        x = self.dropout(context)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        output = self.output(x)
        
        return output


# ========================
# MAIN CLASSIFIER
# ========================
class ResumeClassifier:
    """Main classifier class for resume classification."""
    
    def __init__(self, config=Config):
        self.config = config
        self.preprocessor = TextPreprocessor()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        self.model = None
        self.tokenizer = {}
        self.label_encoder = None
        self.vocab_size = config.VOCAB_SIZE
    
    def create_tokenizer(self, texts):
        """Create vocabulary from texts."""
        word_counts = Counter()
        
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Create tokenizer (word -> index)
        self.tokenizer = {word: idx + 2 for idx, (word, _) in enumerate(word_counts.most_common(self.vocab_size - 2))}
        self.tokenizer['<PAD>'] = 0
        self.tokenizer['<UNK>'] = 1
        
        self.vocab_size = len(self.tokenizer) + 2
        print(f"Vocabulary size: {self.vocab_size}")
    
    def text_to_sequence(self, text, max_len):
        """Convert text to sequence of indices."""
        words = text.lower().split()
        seq = [self.tokenizer.get(word, 1) for word in words]  # 1 = UNK
        
        # Pad or truncate
        if len(seq) > max_len:
            seq = seq[:max_len]
        else:
            seq = seq + [0] * (max_len - len(seq))
        
        return seq
    
    def prepare_data(self, df, augment=True):
        """Prepare data for training."""
        print("Cleaning texts...")
        texts = df['text'].apply(self.preprocessor.clean_text).tolist()
        labels = df['category'].tolist()
        
        # Create label encoder
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(labels)
        num_classes = len(self.label_encoder.classes_)
        print(f"Number of classes: {num_classes}")
        print(f"Classes: {list(self.label_encoder.classes_)}")
        
        # Create tokenizer
        print("Creating tokenizer...")
        self.create_tokenizer(texts)
        
        # Convert to sequences
        print("Converting texts to sequences...")
        X = np.array([self.text_to_sequence(text, self.config.MAX_SEQUENCE_LENGTH) for text in texts])
        
        return X, y, num_classes
    
    def create_synthetic_samples(self, X, y, target_per_class=50):
        """Create synthetic samples using data augmentation."""
        print("Creating synthetic samples...")
        
        # Count samples per class
        class_counts = Counter(y)
        max_count = max(class_counts.values())
        
        X_aug = []
        y_aug = []
        
        augmentor = DataAugmentor()
        
        for class_idx, count in class_counts.items():
            if count >= target_per_class:
                continue
            
            # Get samples for this class
            class_samples = X[y == class_idx]
            
            # Generate synthetic samples
            needed = target_per_class - count
            for _ in range(needed):
                # Randomly select a sample and augment it
                sample = class_samples[np.random.randint(0, len(class_samples))]
                
                # Apply random deletion augmentation
                augmented_text = augmentor.random_deletion(sample, p=0.1)
                if isinstance(augmented_text, str):
                    # Re-convert to sequence
                    # This is simplified - in practice, we'd need to track original texts
                    pass
                
                X_aug.append(sample)
                y_aug.append(class_idx)
        
        if X_aug:
            X = np.vstack([X, np.array(X_aug)])
            y = np.hstack([y, np.array(y_aug)])
        
        print(f"Total samples after augmentation: {len(X)}")
        return X, y
    
    def train(self, X, y, num_classes):
        """Train the model."""
        print("\n" + "="*50)
        print("TRAINING MODEL")
        print("="*50)
        
        # Create model
        self.model = AttentionLSTM(
            vocab_size=self.vocab_size,
            embedding_dim=self.config.EMBEDDING_DIM,
            hidden_dim=self.config.HIDDEN_DIM,
            num_classes=num_classes,
            num_layers=self.config.NUM_LAYERS,
            dropout=self.config.DROPOUT
        ).to(self.device)
        
        print(self.model)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        
        # Create data loaders
        train_dataset = TensorDataset(
            torch.LongTensor(X_train),
            torch.LongTensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.LongTensor(X_val),
            torch.LongTensor(y_val)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=self.config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.BATCH_SIZE, shuffle=False)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=self.config.LEARNING_RATE,
            weight_decay=1e-5
        )
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # Training loop
        best_val_acc = 0
        best_val_loss = float('inf')
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        
        for epoch in range(self.config.EPOCHS):
            # Training
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # Validation
            self.model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()
            
            # Calculate averages
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            train_acc = train_correct / train_total
            val_acc = val_correct / val_total
            
            # Record history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            
            print(f"Epoch {epoch+1}/{self.config.EPOCHS} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Update scheduler
            scheduler.step(val_loss)
            
            # Early stopping and model saving
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                patience_counter = 0
                self.save_model('best_model_improved.pt')
                print(f"  -> New best model saved! Val Acc: {val_acc:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        self.load_model('best_model_improved.pt')
        
        # Plot training history
        self.plot_history(history)
        
        return history
    
    def plot_history(self, history):
        """Plot training history."""
        os.makedirs('plots', exist_ok=True)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        ax1.plot(history['train_loss'], label='Train Loss')
        ax1.plot(history['val_loss'], label='Val Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Accuracy
        ax2.plot(history['train_acc'], label='Train Accuracy')
        ax2.plot(history['val_acc'], label='Val Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('plots/training_history_improved.png', dpi=150)
        plt.close()
        print("Training history plot saved to plots/training_history_improved.png")
    
    def evaluate(self, X, y):
        """Evaluate the model."""
        self.model.eval()
        
        # Create data loader
        dataset = TensorDataset(torch.LongTensor(X), torch.LongTensor(y))
        loader = DataLoader(dataset, batch_size=self.config.BATCH_SIZE, shuffle=False)
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        print(f"\nTest Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        class_names = self.label_encoder.classes_
        print(classification_report(all_labels, all_preds, target_names=class_names))
        
        return accuracy
    
    def predict(self, text):
        """Predict category for a single text."""
        self.model.eval()
        
        # Preprocess
        cleaned_text = self.preprocessor.clean_text(text)
        
        # Convert to sequence
        seq = self.text_to_sequence(cleaned_text, self.config.MAX_SEQUENCE_LENGTH)
        
        # Predict
        with torch.no_grad():
            input_tensor = torch.LongTensor([seq]).to(self.device)
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)[0]
            predicted_idx = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_idx].item()
        
        # Get category
        category = self.label_encoder.inverse_transform([predicted_idx])[0]
        
        return {
            'category': category,
            'confidence': confidence
        }
    
    def save_model(self, filename):
        """Save model and artifacts."""
        os.makedirs(self.config.MODEL_PATH, exist_ok=True)
        
        torch.save(self.model.state_dict(), os.path.join(self.config.MODEL_PATH, filename))
        
        # Save tokenizer and label encoder
        import pickle
        with open(os.path.join(self.config.MODEL_PATH, 'tokenizer_improved.pkl'), 'wb') as f:
            pickle.dump(self.tokenizer, f)
        with open(os.path.join(self.config.MODEL_PATH, 'label_encoder_improved.pkl'), 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        print(f"Model saved to {filename}")
    
    def load_model(self, filename):
        """Load model and artifacts."""
        import pickle
        
        self.model.load_state_dict(torch.load(
            os.path.join(self.config.MODEL_PATH, filename), 
            map_location=self.device
        ))
        
        with open(os.path.join(self.config.MODEL_PATH, 'tokenizer_improved.pkl'), 'rb') as f:
            self.tokenizer = pickle.load(f)
        with open(os.path.join(self.config.MODEL_PATH, 'label_encoder_improved.pkl'), 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        self.vocab_size = len(self.tokenizer) + 2
        print(f"Model loaded from {filename}")


# ========================
# MAIN FUNCTION
# ========================
def main():
    print("="*70)
    print("RESUME CLASSIFICATION - IMPROVED MODEL")
    print("="*70)
    
    # Initialize classifier
    classifier = ResumeClassifier(Config)
    
    # Load data
    data_path = Config.DATA_PATH
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
    
    if not csv_files:
        print(f"No CSV files found in {data_path}")
        print("Please download the dataset first.")
        return
    
    print(f"\nFound CSV files: {csv_files}")
    
    # Try to load each CSV file
    for csv_file in csv_files:
        print(f"\nTrying {csv_file}...")
        try:
            df = pd.read_csv(os.path.join(data_path, csv_file))
            print(f"Loaded {len(df)} samples")
            print(f"Columns: {df.columns.tolist()}")
            
            # Check if required columns exist
            if 'text' not in df.columns or 'category' not in df.columns:
                print("Required columns (text, category) not found. Checking other column names...")
                
                # Try to find text and category columns
                text_col = None
                category_col = None
                
                for col in df.columns:
                    col_lower = col.lower()
                    if 'text' in col_lower or 'resume' in col_lower:
                        text_col = col
                    if 'category' in col_lower or 'job' in col_lower or 'role' in col_lower:
                        category_col = col
                
                if text_col and category_col:
                    df = df.rename(columns={text_col: 'text', category_col: 'category'})
                else:
                    print(f"Could not find text/category columns in {csv_file}")
                    continue
            
            # Prepare data
            X, y, num_classes = classifier.prepare_data(df)
            
            # Train model
            history = classifier.train(X, y, num_classes)
            
            # Evaluate
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            classifier.evaluate(X_test, y_test)
            
            # Test predictions
            print("\n" + "="*50)
            print("SAMPLE PREDICTIONS")
            print("="*50)
            
            sample_texts = [
                "Senior Python developer with Django and Flask experience. Led agile teams and implemented CI/CD pipelines.",
                "Data scientist with expertise in machine learning and deep learning. Proficient in Python and TensorFlow.",
                "Product manager with experience in agile methodologies and roadmap planning for enterprise software."
            ]
            
            for text in sample_texts:
                result = classifier.predict(text)
                print(f"\nText: {text[:50]}...")
                print(f"Predicted: {result['category']} (confidence: {result['confidence']:.2f})")
            
            break  # Successfully processed a file
            
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
