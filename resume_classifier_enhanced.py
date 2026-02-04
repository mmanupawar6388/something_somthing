"""
Enhanced Resume Classification with RNN (PyTorch)
=================================================
- Larger synthetic dataset
- Training visualization
- Model evaluation plots
- GPU support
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
from sklearn.metrics import (classification_report, accuracy_score, 
                            confusion_matrix, f1_score, precision_score, recall_score)
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set seeds
np.random.seed(42)
torch.manual_seed(42)

# ========================
# CONFIGURATION
# ========================
class Config:
    VOCAB_SIZE = 10000
    EMBEDDING_DIM = 128
    HIDDEN_DIM = 128
    NUM_LAYERS = 2
    DROPOUT = 0.3
    LEARNING_RATE = 0.001
    BATCH_SIZE = 32
    EPOCHS = 30
    MAX_SEQUENCE_LENGTH = 500
    DATA_PATH = 'data/'
    MODEL_PATH = 'models/'


# ========================
# TEXT PREPROCESSING
# ========================
class TextPreprocessor:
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
        
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        words = text.split()
        words = [w for w in words if len(w) > 2]
        words = [w for w in words if w not in self.stop_words]
        
        return ' '.join(words)


# ========================
# VOCABULARY & TOKENIZER
# ========================
class Vocabulary:
    def __init__(self, freq_threshold=2):
        self.itos = {0: "<PAD>", 1: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<UNK>": 1}
        self.freq_threshold = freq_threshold
    
    def __len__(self):
        return len(self.itos)
    
    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 2
        
        for sentence in sentence_list:
            for word in sentence.split():
                frequencies[word] += 1
        
        for word, count in frequencies.items():
            if count >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1
    
    def numericalize(self, text):
        return [self.stoi.get(token, self.stoi["<UNK>"]) for token in text.split()]


class Tokenizer:
    def __init__(self, vocab_size=Config.VOCAB_SIZE, max_len=Config.MAX_SEQUENCE_LENGTH):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.vocab = Vocabulary(freq_threshold=2)
    
    def fit(self, texts):
        self.vocab.build_vocabulary(texts)
    
    def transform(self, texts):
        sequences = []
        for text in texts:
            seq = self.vocab.numericalize(text)
            if len(seq) > self.max_len:
                seq = seq[:self.max_len]
            else:
                seq = seq + [0] * (self.max_len - len(seq))
            sequences.append(seq)
        return np.array(sequences)
    
    def get_vocab_size(self):
        return len(self.vocab)


# ========================
# ATTENTION LAYER
# ========================
class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super(AttentionLayer, self).__init__()
        self.W1 = nn.Linear(hidden_dim, hidden_dim)
        self.W2 = nn.Linear(hidden_dim, hidden_dim)
        self.V = nn.Linear(hidden_dim, 1)
    
    def forward(self, query, values):
        query_with_time_axis = query.unsqueeze(1)
        score = self.V(torch.tanh(self.W1(query_with_time_axis) + self.W2(values)))
        attention_weights = torch.softmax(score, dim=1)
        context_vector = attention_weights * values
        context_vector = torch.sum(context_vector, dim=1)
        return context_vector, attention_weights


# ========================
# RNN MODEL
# ========================
class ResumeClassifierRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, 
                 num_layers=2, dropout=0.3):
        super(ResumeClassifierRNN, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.lstm_layers = nn.ModuleList()
        for i in range(num_layers):
            self.lstm_layers.append(
                nn.LSTM(
                    embedding_dim if i == 0 else hidden_dim,
                    hidden_dim // 2,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                    dropout=dropout if i == num_layers - 1 else 0
                )
            )
        
        self.attention = AttentionLayer(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.output = nn.Linear(hidden_dim // 2, num_classes)
    
    def forward(self, x):
        embedded = self.embedding(x)
        x = embedded
        
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
        
        context, attention_weights = self.attention(x[:, -1, :], x)
        
        x = self.dropout(context)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        output = self.output(x)
        
        return output


# ========================
# LARGE SAMPLE DATASET
# ========================
def create_large_dataset():
    """Create a larger synthetic dataset for demonstration"""
    
    categories = {
        'Software Engineer': [
            "software engineer python django flask react nodejs javascript typescript aws docker kubernetes",
            "full stack developer java spring boot angular vuejs mongodb postgresql linux git",
            "backend engineer golang grpc microservices postgres redis kafka cloud native",
            "frontend developer react redux javascript css html responsive web design ui ux",
            "mobile developer ios android react native flutter swift kotlin mobile apps",
            "senior engineer python machine learning tensorflow pytorch data science ai ml",
            "devops engineer ci cd jenkins terraform kubernetes aws azure gcp cloud",
            "data engineer spark hadoop kafka etl data pipelines big data hdfs",
            "machine learning engineer deep learning neural networks computer vision nlp",
            "cloud architect aws azure microservices serverless lambda docker kubernetes"
        ],
        'Data Scientist': [
            "data scientist python r sql machine learning deep learning statistics visualization",
            "senior data scientist tensorflow pytorch neural networks deep learning research",
            "data analyst tableau excel sql python analytics dashboard reporting",
            "machine learning scientist nlp natural language processing bert gpt transformers",
            "business analyst mba sql tableau python analytics business intelligence",
            "research scientist phd computer vision robotics autonomous vehicles",
            "quantitative analyst finance trading algorithms risk management python",
            "data mining specialist predictive modeling machine learning statistical analysis",
            "bi analyst healthcare clinical data statistics epidemiology research",
            "marketing analyst digital marketing analytics customer segmentation python"
        ],
        'Product Manager': [
            "product manager agile scrum jira roadmap product strategy user stories",
            "senior product manager product lifecycle growth strategy market analysis",
            "technical product manager api integrations technical background software",
            "product owner agile scrum backlog sprint planning user stories",
            "growth product manager a b testing metrics user acquisition retention",
            "hardware product manager mechanical electrical engineering manufacturing",
            "software product manager technical products agile development roadmap",
            "product marketing manager positioning messaging go to market strategy",
            "enterprise product manager b2b saas enterprise software sales",
            "consumer product manager mobile apps user experience growth metrics"
        ],
        'UX Designer': [
            "ux designer user research usability testing wireframes prototyping figma",
            "ui designer visual design typography color theory adobe creative suite",
            "product designer design systems component library figma sketch zeplin",
            "interaction designer motion design animation after effects principle",
            "user experience researcher usability studies qualitative quantitative analysis",
            "visual designer branding identity logo design marketing materials",
            "mobile designer ios android responsive design mobile app design",
            "web designer html css javascript responsive design wordpress",
            "design lead team management design strategy brand guidelines",
            "accessibility designer wcag compliance accessibility audit inclusive design"
        ],
        'Marketing Manager': [
            "marketing manager digital marketing seo sem ppc social media analytics",
            "content marketing manager content strategy seo blog writing copy editing",
            "brand manager brand identity messaging positioning go to market strategy",
            "growth marketer acquisition retention a b testing conversion optimization",
            "email marketing manager automation hubspot mailchimp customer journey",
            "social media manager instagram linkedin twitter facebook content strategy",
            "demand generation manager lead generation funnel marketing automation",
            "product marketing manager positioning messaging competitive analysis",
            "marketing analytics manager data visualization tableau dashboard reporting",
            "regional marketing manager international markets localization cultural adaptation"
        ],
        'Sales Manager': [
            "sales manager b2b sales enterprise sales deal negotiation closing",
            "account executive salesforce crm pipeline management enterprise deals",
            "business development manager partnerships strategic alliances deal negotiation",
            "regional sales manager team management quota attainment revenue growth",
            "inside sales representative lead qualification cold calling outreach",
            "technical sales engineer solution architecture pre sales support",
            "key account manager relationship management upselling customer success",
            "sales operations manager salesforce process improvement analytics",
            "territory sales manager market expansion new business development",
            "channel sales manager partner relationships reseller channel development"
        ],
        'HR Manager': [
            "hr manager talent acquisition recruitment employee relations hrIS systems",
            "senior hr business partner strategic hr workforce planning talent management",
            "recruitment manager technical recruiting campus hiring executive search",
            "compensation analyst salary benchmarking job evaluation pay equity analysis",
            "learning development manager training programs leadership development",
            "employee experience manager engagement culture wellness programs",
            "diversity inclusion manager equity initiatives underrepresented groups",
            "hr analytics manager people analytics metrics dashboards reporting",
            "labor relations manager union negotiations collective bargaining agreements",
            "hr systems manager workday sap successfactors hr technology implementation"
        ],
        'Finance Manager': [
            "finance manager financial planning analysis fp&a budgeting forecasting",
            "financial analyst modeling valuation dcf comparable company analysis",
            "controller accounting financial reporting gaap ifrs compliance",
            "treasury manager cash management risk management liquidity planning",
            "investment analyst portfolio management asset allocation risk analysis",
            "corporate finance manager m&a due diligence capital raising transactions",
            "credit analyst commercial lending risk assessment loan portfolio",
            "tax manager corporate tax planning compliance strategy optimization",
            "audit manager internal audit sox compliance risk assessment",
            "revenue manager pricing strategy revenue optimization forecasting"
        ]
    }
    
    # Generate multiple samples per category
    resumes = []
    for category, templates in categories.items():
        for i, template in enumerate(templates):
            # Add variations to make each resume unique
            experience = np.random.randint(1, 15)
            company_size = np.random.choice(['startup', 'mid-size', 'enterprise', 'fortune 500'])
            
            resume = f"{category} with {experience} years experience at {company_size} company. "
            resume += f"Expert in {template}. "
            resume += f"Managed teams of {np.random.randint(2, 20)} people. "
            resume += f"Increased revenue by {np.random.randint(10, 100)}% through strategic initiatives. "
            resume += "Strong communication and leadership skills. "
            resume += f"Education: {np.random.choice(['MIT', 'Stanford', 'Harvard', 'Berkeley', 'CMU', 'NYU'])} {np.random.choice(['BS', 'MS', 'PhD'])}. "
            resume += "Certifications: " + ", ".join(np.random.choice(
                ['PMP', 'MBA', 'CFA', 'CPA', 'AWS', 'Six Sigma', 'Agile', 'Scrum'], 
                size=np.random.randint(1, 4)
            ))
            
            resumes.append((resume, category))
    
    df = pd.DataFrame(resumes, columns=['Resume', 'Category'])
    return df


# ========================
# TRAINING VISUALIZATION
# ========================
def plot_training_history(history, save_path='training_history.png'):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s')
    axes[0].set_title('Training and Validation Loss', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy
    axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o')
    axes[1].plot(history['val_acc'], label='Val Accuracy', marker='s')
    axes[1].set_title('Training and Validation Accuracy', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training history saved to: {save_path}")


def plot_confusion_matrix(y_true, y_pred, classes, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")


def plot_classification_metrics(y_true, y_pred, classes, save_path='classification_report.png'):
    """Plot classification metrics per class"""
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    
    # Extract metrics
    precision = [report[cls]['precision'] for cls in classes]
    recall = [report[cls]['recall'] for cls in classes]
    f1 = [report[cls]['f1-score'] for cls in classes]
    
    x = np.arange(len(classes))
    width = 0.25
    
    plt.figure(figsize=(14, 6))
    plt.bar(x - width, precision, width, label='Precision', color='steelblue')
    plt.bar(x, recall, width, label='Recall', color='darkorange')
    plt.bar(x + width, f1, width, label='F1-Score', color='forestgreen')
    
    plt.title('Classification Metrics by Category', fontsize=14)
    plt.xlabel('Category')
    plt.ylabel('Score')
    plt.xticks(x, classes, rotation=45, ha='right')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Classification metrics saved to: {save_path}")


# ========================
# MAIN CLASSIFIER
# ========================
class EnhancedResumeClassifier:
    def __init__(self, config=Config):
        self.config = config
        self.preprocessor = TextPreprocessor()
        self.tokenizer = None
        self.label_encoder = None
        self.model = None
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    def prepare_data(self, df, text_column='Resume', category_column='Category'):
        print("=" * 60)
        print("DATA PREPARATION")
        print("=" * 60)
        
        df['cleaned_text'] = df[text_column].apply(self.preprocessor.clean_text)
        df = df[df['cleaned_text'].str.len() > 0]
        
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(df['Category'])
        num_classes = len(self.label_encoder.classes_)
        
        print(f"\nDataset Size: {len(df)}")
        print(f"Number of Categories: {num_classes}")
        print(f"\nCategory Distribution:")
        for i, cat in enumerate(self.label_encoder.classes_):
            count = (y == i).sum()
            pct = count / len(y) * 100
            print(f"  {i+1}. {cat}: {count} ({pct:.1f}%)")
        
        self.tokenizer = Tokenizer(
            vocab_size=self.config.VOCAB_SIZE,
            max_len=self.config.MAX_SEQUENCE_LENGTH
        )
        self.tokenizer.fit(df['cleaned_text'].tolist())
        
        X = self.tokenizer.transform(df['cleaned_text'].tolist())
        
        print(f"\nData shape: X={X.shape}, y={y.shape}")
        print(f"Vocabulary size: {self.tokenizer.get_vocab_size()}")
        
        return X, y, num_classes
    
    def build_model(self, vocab_size, num_classes):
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
        ).to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(self.model)
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        return self.model
    
    def train(self, X, y, num_classes, validation_split=0.2):
        print("\n" + "=" * 60)
        print("TRAINING")
        print("=" * 60)
        
        self.build_model(self.tokenizer.get_vocab_size(), num_classes)
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        print(f"\nTraining samples: {len(X_train)}")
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
        val_loader = DataLoader(val_dataset, batch_size=self.config.BATCH_SIZE)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3
        )
        
        best_val_loss = float('inf')
        patience = 5
        patience_counter = 0
        
        print(f"\nStarting training for {self.config.EPOCHS} epochs...")
        print("-" * 80)
        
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
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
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
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            train_acc = train_correct / train_total
            val_acc = val_correct / val_total
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            print(f"Epoch {epoch+1:3d}/{self.config.EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                os.makedirs(self.config.MODEL_PATH, exist_ok=True)
                torch.save(self.model.state_dict(), 
                          os.path.join(self.config.MODEL_PATH, 'best_model_enhanced.pt'))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        self.model.load_state_dict(torch.load(
            os.path.join(self.config.MODEL_PATH, 'best_model_enhanced.pt')
        ))
        print("-" * 80)
        
        return self.model
    
    def evaluate(self, X_test, y_test):
        print("\n" + "=" * 60)
        print("EVALUATION")
        print("=" * 60)
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.LongTensor(X_test).to(self.device)
            outputs = self.model(X_tensor)
            _, y_pred = torch.max(outputs.data, 1)
            y_pred = y_pred.cpu().numpy()
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        weighted_f1 = f1_score(y_test, y_pred, average='weighted')
        macro_precision = precision_score(y_test, y_pred, average='macro')
        macro_recall = recall_score(y_test, y_pred, average='macro')
        
        print(f"\n{'='*40}")
        print("MODEL PERFORMANCE SUMMARY")
        print(f"{'='*40}")
        print(f"Accuracy:           {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Macro F1-Score:     {macro_f1:.4f}")
        print(f"Weighted F1-Score:  {weighted_f1:.4f}")
        print(f"Macro Precision:    {macro_precision:.4f}")
        print(f"Macro Recall:       {macro_recall:.4f}")
        print(f"{'='*40}")
        
        # Generate plots
        classes = self.label_encoder.classes_
        plot_training_history(self.history, 'plots/training_history.png')
        plot_confusion_matrix(y_test, y_pred, classes, 'plots/confusion_matrix.png')
        plot_classification_metrics(y_test, y_pred, classes, 'plots/classification_report.png')
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=classes))
        
        return accuracy, y_pred
    
    def predict(self, text):
        """Predict category for a single resume"""
        self.model.eval()
        
        cleaned_text = self.preprocessor.clean_text(text)
        sequence = self.tokenizer.transform([cleaned_text])
        
        with torch.no_grad():
            X_tensor = torch.LongTensor(sequence).to(self.device)
            output = self.model(X_tensor)
            probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
            predicted_idx = np.argmax(probabilities)
        
        category = self.label_encoder.inverse_transform([predicted_idx])[0]
        confidence = probabilities[predicted_idx]
        
        top_3_idx = np.argsort(probabilities)[-3:][::-1]
        top_3 = [(self.label_encoder.inverse_transform([idx])[0], probabilities[idx]) 
                 for idx in top_3_idx]
        
        return {
            'predicted_category': category,
            'confidence': float(confidence),
            'top_predictions': top_3
        }
    
    def save_model(self, path=None):
        if path is None:
            path = self.config.MODEL_PATH
        
        os.makedirs(path, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(path, 'model_enhanced.pt'))
        
        import pickle
        with open(os.path.join(path, 'tokenizer_enhanced.pkl'), 'wb') as f:
            pickle.dump(self.tokenizer, f)
        with open(os.path.join(path, 'label_encoder_enhanced.pkl'), 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save training history
        import json
        with open(os.path.join(path, 'training_history.json'), 'w') as f:
            json.dump(self.history, f)
        
        print(f"Model saved to: {path}")


# ========================
# MAIN EXECUTION
# ========================
def main():
    print("=" * 70)
    print("ENHANCED RESUME CLASSIFICATION WITH RNN (PyTorch)")
    print("=" * 70)
    
    # Create plots directory
    os.makedirs('plots', exist_ok=True)
    
    # Create large synthetic dataset
    df = create_large_dataset()
    print(f"\nDataset created: {len(df)} samples across {df['Category'].nunique()} categories")
    
    # Initialize classifier
    classifier = EnhancedResumeClassifier(Config)
    
    # Prepare data
    X, y, num_classes = classifier.prepare_data(df)
    
    # Train
    classifier.train(X, y, num_classes)
    
    # Evaluate
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    accuracy, y_pred = classifier.evaluate(X_test, y_test)
    
    # Save model
    classifier.save_model()
    
    # Demo predictions
    print("\n" + "=" * 70)
    print("DEMO PREDICTIONS")
    print("=" * 70)
    
    sample_resumes = [
        "Senior Python developer with Django and Flask experience. Led agile teams and implemented CI/CD pipelines. 10 years experience.",
        "Data scientist with expertise in machine learning, deep learning, and statistical analysis. PhD in statistics from MIT.",
        "Product manager with experience in agile methodologies and roadmap planning. Managed enterprise software products.",
        "UX designer specializing in user research and prototyping with Figma. Created design systems for mobile apps."
    ]
    
    for resume in sample_resumes:
        result = classifier.predict(resume)
        print(f"\nResume: {resume[:60]}...")
        print(f"Predicted Category: {result['predicted_category']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("Top Predictions:")
        for cat, conf in result['top_predictions']:
            print(f"  - {cat}: {conf:.4f}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - models/best_model_enhanced.pt (trained model)")
    print("  - plots/training_history.png (loss/accuracy curves)")
    print("  - plots/confusion_matrix.png (confusion matrix)")
    print("  - plots/classification_report.png (per-class metrics)")
    
    return classifier


if __name__ == "__main__":
    main()
