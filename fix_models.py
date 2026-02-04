"""
Fix Models Script
==================
Addresses training issues in the resume classifier models.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import re
import warnings
warnings.filterwarnings('ignore')

# Set seeds for reproducibility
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
    MAX_SEQUENCE_LENGTH = 200
    EARLY_STOPPING_PATIENCE = 7
    DATA_PATH = 'data/'
    MODEL_PATH = 'models/'


# ========================
# TEXT PREPROCESSING
# ========================
class TextPreprocessor:
    """Enhanced text preprocessing."""
    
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
            'could', 'might', 'must', 'shall', 'need'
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
        
        # Remove special characters but keep spaces and hyphens for skills
        text = re.sub(r'[^a-zA-Z0-9\s\-]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and remove stop words
        words = text.split()
        words = [w for w in words if len(w) > 2 and w not in self.stop_words]
        
        return ' '.join(words)
    
    def build_vocab(self, texts, max_vocab_size=Config.VOCAB_SIZE):
        """Build vocabulary from texts."""
        word_counts = {}
        for text in texts:
            words = text.split()
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # Sort by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Create vocabulary with special tokens
        vocab = {'<PAD>': 0, '<UNK>': 1}
        for idx, (word, count) in enumerate(sorted_words[:max_vocab_size-2]):
            vocab[word] = idx + 2
        
        return vocab
    
    def text_to_sequence(self, text, vocab, max_len=Config.MAX_SEQUENCE_LENGTH):
        """Convert text to sequence of indices."""
        words = text.split()[:max_len]
        seq = [vocab.get(w, vocab['<UNK>']) for w in words]
        
        # Pad sequence
        if len(seq) < max_len:
            seq = seq + [vocab['<PAD>']] * (max_len - len(seq))
        
        return seq


# ========================
# MODEL ARCHITECTURE
# ========================
class AttentionLayer(nn.Module):
    """Self-attention mechanism for better text understanding."""
    
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Linear(hidden_dim * 2, 1)
    
    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_dim * 2)
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        context = torch.sum(attention_weights * lstm_output, dim=1)
        return context


class ResumeClassifierLSTM(nn.Module):
    """LSTM classifier with attention mechanism."""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout, num_classes):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers,
                           batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.attention = AttentionLayer(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        embedded = self.embedding(x)  # (batch, seq, embed)
        lstm_out, _ = self.lstm(embedded)  # (batch, seq, hidden*2)
        context = self.attention(lstm_out)  # (batch, hidden*2)
        x = self.dropout(context)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ========================
# TRAINING FUNCTIONS
# ========================
def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_x, batch_y in dataloader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == batch_y).sum().item()
        total += batch_y.size(0)
    
    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
    
    return total_loss / len(dataloader), correct / total, all_preds, all_labels


# ========================
# MAIN TRAINING FUNCTION
# ========================
def train_and_save():
    """Main training function with fixes."""
    
    # Load data
    print("Loading data...")
    data_path = Config.DATA_PATH
    
    # Try to find data files
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')] if os.path.exists(data_path) else []
    
    if not csv_files:
        print("No CSV files found in data/. Creating enhanced sample data...")
        # Create enhanced sample data for demonstration
        categories = ['Software Engineer', 'HR', 'Marketing', 'Sales', 'Data Science', 'Finance', 'Design', 'Operations']
        texts = []
        labels = []
        
        # Expanded sample texts for each category
        sample_texts = {
            'Software Engineer': [
                'python java c programming software development algorithms data structures',
                'react nodejs web development full stack javascript typescript frontend backend',
                'machine learning deep learning neural networks tensorflow pytorch AI ML',
                'agile scrum software engineering practices devops ci cd pipeline',
                'database sql mysql postgresql nosql mongodb backend development api rest',
                'kubernetes docker microservices architecture cloud aws azure gcp',
                'python django flask fastapi backend development restful api design',
                'angular react vue frontend development responsive design css html javascript',
                'software testing unit testing integration testing selenium automation',
                'system design distributed systems scalability high availability'
            ],
            'HR': [
                'human resources recruitment talent acquisition employee relations staffing',
                'performance management employee evaluation feedback coaching development',
                'hr policies benefits compensation employee engagement workforce planning',
                'training development onboarding learning management succession planning',
                'labor law compliance hr systems hris employee lifecycle talent management',
                'employee retention engagement culture change management organizational development',
                'recruitment sourcing interviewing hiring onboarding background verification',
                'hr analytics workforce reporting metrics hr dashboard people operations',
                'employee relations conflict resolution grievance handling labor relations union',
                'benefits administration wellness programs employee assistance hr technology'
            ],
            'Marketing': [
                'digital marketing social media advertising content marketing brand management',
                'seo sem search engine optimization google analytics marketing automation',
                'brand management marketing strategy customer acquisition retention campaigns',
                'content marketing copywriting blog writing social media management influencer',
                'market research customer insights product marketing positioning messaging',
                'email marketing campaign management marketing automation hubspot mailchimp',
                'ppc advertising google ads facebook ads instagram marketing roi optimization',
                'marketing analytics data driven marketing attribution tracking reporting',
                'pr media relations corporate communications reputation management crisis',
                'product marketing go-to-market strategy launch planning competitive analysis'
            ],
            'Sales': [
                'sales negotiation client relationship b2b b2c account management pipeline',
                'business development revenue growth strategic partnerships enterprise sales',
                'crm salesforce hubspot sales pipeline management forecasting quota achievement',
                'lead generation prospecting cold calling email outreach sales enablement',
                'account management customer success upselling cross-selling relationship building',
                'sales strategy territory planning sales operations deal closing negotiation',
                'solution selling consultative sales value proposition roi analysis proposal',
                'sales training coaching performance management sales leadership team management',
                'revenue operations sales analytics dashboard reporting kpi metrics',
                'channel sales partnership distribution reseller management ecosystem'
            ],
            'Data Science': [
                'data analysis machine learning python r sql statistics predictive modeling',
                'data visualization tableau powerbi Looker dashboard design storytelling',
                'deep learning neural networks tensorflow keras pytorch computer vision nlp',
                'big data hadoop spark etl data pipeline data warehousing analytics engineering',
                'statistical analysis hypothesis testing a/b testing experimentation design',
                'data mining feature engineering model evaluation metrics regression classification',
                'natural language processing nlp text analysis sentiment extraction chatbot',
                'mlops model deployment production machine learning engineering model monitoring',
                'time series forecasting anomaly detection recommendation systems collaborative filtering',
                'data science research academic publications conference presentations documentation'
            ],
            'Finance': [
                'financial analysis accounting bookkeeping financial reporting budgeting forecasting',
                'investment banking portfolio management wealth management asset allocation',
                'risk management financial modeling valuation due diligence m&a advisory',
                'corporate finance strategic planning financial planning analysis fp&a controller',
                'tax planning audit compliance sox internal controls regulatory reporting',
                'treasury management cash flow working capital liquidity capital raising',
                'credit analysis underwriting loan structuring risk assessment financial services',
                'financial technology fintech blockchain cryptocurrency digital payments regtech',
                'mergers acquisitions due diligence integration post deal synergy realization',
                'investor relations fundraising venture capital private equity strategic finance'
            ],
            'Design': [
                'ui ux design figma adobe xd sketch prototyping wireframing user research',
                'graphic design photoshop illustrator indesign branding visual identity poster design',
                'product design user experience research prototyping usability testing design thinking',
                'visual design brand identity logo design typography illustration iconography',
                'motion design animation after effects cinema 4d 3d modeling character animation',
                'web design responsive design css html front end design systems component library',
                'interaction design microanimations user flows journey mapping information architecture',
                'print design packaging design signage environmental graphics brand guidelines',
                'design leadership art direction creative direction team management critique',
                'photography photo editing retouching color correction studio lighting portrait'
            ],
            'Operations': [
                'supply chain logistics procurement inventory management demand planning forecasting',
                'project management agile waterfall scrum kanban sprint planning stakeholder management',
                'process improvement operational efficiency lean six sigma continuous improvement kaizen',
                'quality control quality assurance iso standards auditing compliance documentation',
                'vendor management supplier relationship contract negotiation procurement sourcing',
                'operations strategy planning capacity utilization throughput bottleneck optimization',
                'business operations general management administrative support office management',
                'customer support operations call center service delivery quality monitoring',
                'facilities management workspace planning maintenance security safety compliance',
                'data operations data governance data quality metadata management pipeline monitoring'
            ]
        }
        
        # Create more samples per category by varying the text combinations
        import random
        random.seed(42)
        
        for category in categories:
            base_texts = sample_texts[category]
            # Generate more samples by combining and varying
            for i in range(20):  # 20 samples per category = 160 total
                # Randomly combine and modify texts
                selected = random.sample(base_texts, 3)
                text = ' '.join(selected)
                # Add some variation
                words = text.split()
                random.shuffle(words)
                text = ' '.join(words[:30])  # Limit to 30 words
                texts.append(text)
                labels.append(category)
        
        df = pd.DataFrame({'text': texts, 'label': labels})
    else:
        # Load actual data
        df = pd.read_csv(os.path.join(data_path, csv_files[0]))
        # Handle different column names
        if 'Resume' in df.columns:
            df['text'] = df['Resume']
        elif 'resume' in df.columns:
            df['text'] = df['resume']
        elif 'text' not in df.columns:
            df['text'] = df.iloc[:, 0].astype(str)
        
        if 'Category' in df.columns:
            df['label'] = df['Category']
        elif 'category' in df.columns:
            df['label'] = df['category']
    
    print(f"Loaded {len(df)} samples")
    print(f"Categories: {df['label'].unique()}")
    
    # Preprocess text
    print("Preprocessing text...")
    preprocessor = TextPreprocessor()
    df['cleaned_text'] = df['text'].apply(preprocessor.clean_text)
    
    # Remove empty texts
    df = df[df['cleaned_text'].str.len() > 0]
    
    # Encode labels
    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['label'])
    num_classes = len(label_encoder.classes_)
    
    print(f"Number of classes: {num_classes}")
    
    # Build vocabulary
    print("Building vocabulary...")
    vocab = preprocessor.build_vocab(df['cleaned_text'].tolist())
    
    # Convert to sequences
    print("Converting to sequences...")
    df['sequence'] = df['cleaned_text'].apply(
        lambda x: preprocessor.text_to_sequence(x, vocab)
    )
    
    # Split data
    X = np.array(df['sequence'].tolist())
    y = np.array(df['label_encoded'].tolist())
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create dataloaders
    train_dataset = TensorDataset(
        torch.LongTensor(X_train), torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.LongTensor(X_val), torch.LongTensor(y_val)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = ResumeClassifierLSTM(
        vocab_size=len(vocab),
        embedding_dim=Config.EMBEDDING_DIM,
        hidden_dim=Config.HIDDEN_DIM,
        num_layers=Config.NUM_LAYERS,
        dropout=Config.DROPOUT,
        num_classes=num_classes
    ).to(device)
    
    # Loss with class weighting for imbalanced data
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_weights)
    class_weights = torch.FloatTensor(class_weights).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training loop
    print("Starting training...")
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }
    
    best_val_acc = 0
    patience_counter = 0
    
    for epoch in range(Config.EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{Config.EPOCHS} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(Config.MODEL_PATH, 'best_model_fixed.pt'))
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= Config.EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Final evaluation
    print("\nFinal Evaluation:")
    model.load_state_dict(torch.load(os.path.join(Config.MODEL_PATH, 'best_model_fixed.pt')))
    val_loss, val_acc, all_preds, all_labels = evaluate(model, val_loader, criterion, device)
    
    print(f"Validation Accuracy: {val_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))
    
    # Save artifacts
    print("\nSaving artifacts...")
    
    # Save model
    torch.save(model.state_dict(), os.path.join(Config.MODEL_PATH, 'best_model_fixed.pt'))
    
    # Save label encoder
    import pickle
    with open(os.path.join(Config.MODEL_PATH, 'label_encoder_fixed.pkl'), 'wb') as f:
        pickle.dump(label_encoder, f)
    
    # Save vocabulary
    with open(os.path.join(Config.MODEL_PATH, 'vocab_fixed.pkl'), 'wb') as f:
        pickle.dump(vocab, f)
    
    # Save training history
    import json
    with open(os.path.join(Config.MODEL_PATH, 'training_history_fixed.json'), 'w') as f:
        json.dump(history, f)
    
    # Plot training history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_title('Loss')
    ax1.legend()
    
    ax2.plot(history['train_acc'], label='Train Acc')
    ax2.plot(history['val_acc'], label='Val Acc')
    ax2.set_title('Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join('plots', 'training_history_fixed.png'), dpi=150)
    plt.close()
    
    print("Done! Model saved to models/best_model_fixed.pt")
    
    return model, label_encoder, vocab


if __name__ == '__main__':
    train_and_save()
