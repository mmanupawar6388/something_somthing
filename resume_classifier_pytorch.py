"""
Resume Classification using PyTorch RNN
=====================================
Alternative implementation using PyTorch (compatible with Python 3.13)
"""

import os
import numpy as np
import pandas as pd
import re
import string
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Set random seeds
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
    EPOCHS = 20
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
            "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself',
            'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her',
            'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them',
            'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
            'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having',
            'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
            'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for',
            'with', 'about', 'against', 'between', 'into', 'through', 'during',
            'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
            'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further',
            'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
            'all', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
            'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
            'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
            "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain',
            'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn',
            "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't",
            'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't",
            'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
            'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn',
            "wouldn't"
        }
    
    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        words = text.split()
        words = [w for w in words if len(w) > 2]
        words = [w for w in words if w not in self.stop_words]
        
        return ' '.join(words)


# ========================
# VOCABULARY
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
        
        print(f"Vocabulary size: {len(self)}")
    
    def numericalize(self, text):
        return [
            self.stoi.get(token, self.stoi["<UNK>"])
            for token in text.split()
        ]


# ========================
# RNN MODEL (PyTorch)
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


class ResumeClassifierRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, 
                 num_layers=2, dropout=0.3):
        super(ResumeClassifierRNN, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.lstm_layers = nn.ModuleList()
        for i in range(num_layers):
            return_sequences = (i < num_layers - 1)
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
# TOKENIZER
# ========================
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
# SAMPLE DATA (Multiple samples per class)
# ========================
def create_sample_dataset():
    resumes = [
        # Software Engineer (5 samples)
        ("Experienced software engineer with expertise in Python, Java, and machine learning algorithms. "
         "Led development of cloud-native applications using AWS and Docker. Strong background in data structures "
         "and algorithms with 5 years of experience in full-stack development.", "Software Engineer"),
        ("Senior Python developer proficient in Django, Flask, and FastAPI. Built microservices architecture "
         "using Kubernetes and Terraform. Experience with PostgreSQL, Redis, and RabbitMQ.", "Software Engineer"),
        ("Full-stack developer with React, Node.js, and TypeScript expertise. Implemented CI/CD pipelines "
         "with GitHub Actions. Strong focus on code quality and testing.", "Software Engineer"),
        ("Backend engineer specializing in scalable systems using Go and gRPC. Optimized database queries "
         "reducing latency by 40%. Experience with Apache Kafka and Elasticsearch.", "Software Engineer"),
        ("Mobile developer with iOS and Android expertise using React Native. Published 10+ apps on App Store. "
         "Strong focus on user experience and performance optimization.", "Software Engineer"),
        
        # HR (5 samples)
        ("Human resources professional with expertise in talent acquisition, employee relations, and HRIS systems. "
         "Managed recruitment for Fortune 500 companies. Strong background in labor law and compliance.", "HR"),
        ("Senior HR manager with 10 years experience in tech recruitment. Led campus hiring programs "
         "hiring 200+ engineers annually. Expertise in employer branding and onboarding.", "HR"),
        ("Recruitment specialist focused on technical hiring. Managed executive search for C-suite positions. "
         "Proficient with LinkedIn Recruiter and ATS systems.", "HR"),
        ("HR business partner working with product and engineering teams. Implemented performance management systems. "
         "Expertise in compensation analysis and workforce planning.", "HR"),
        ("Talent acquisition lead with experience in diversity hiring initiatives. Built recruiting operations "
         "from scratch. Strong analytical skills and data-driven approach.", "HR"),
        
        # Marketing (5 samples)
        ("Marketing specialist with digital marketing expertise, SEO, content strategy, and social media management. "
         "Increased brand awareness by 200% through targeted campaigns. Experience with Google Analytics and CRM tools.", "Marketing"),
        ("Digital marketing manager with expertise in PPC campaigns, email marketing, and conversion optimization. "
         "Managed $500K monthly ad budget. Strong analytical and reporting skills.", "Marketing"),
        ("Content marketing lead creating SEO-optimized content strategy. Grew organic traffic by 300%. "
         "Expertise in WordPress, HubSpot, and content management systems.", "Marketing"),
        ("Social media manager with experience managing brand presence across Instagram, LinkedIn, and Twitter. "
         "Created viral campaigns reaching millions of users. Strong creative skills.", "Marketing"),
        ("Growth marketer focused on user acquisition and retention. A/B testing and conversion funnel optimization. "
         "Experience with Mixpanel, Amplitude, and growth hacking techniques.", "Marketing"),
        
        # Sales (5 samples)
        ("Sales executive with proven track record in B2B sales, client relationships, and revenue growth. "
         "Expert in cold calling, negotiation, and closing deals. Managed portfolio of enterprise clients.", "Sales"),
        ("Account executive closing $1M+ deals annually. Experience with SaaS sales and enterprise selling. "
         "Strong presentation and negotiation skills. CRM proficiency with Salesforce.", "Sales"),
        ("Business development manager creating strategic partnerships. Negotiated contracts worth $5M+. "
         "Strong network in technology and finance industries.", "Sales"),
        ("Inside sales representative with expertise in lead qualification and prospecting. "
         "Achieved 150% of quota for 3 consecutive years. Strong communication skills.", "Sales"),
        ("Regional sales director managing team of 15 reps. Grew regional revenue by 40%. "
         "Experience with sales training and team management.", "Sales"),
        
        # Data Science (5 samples)
        ("Data scientist with PhD in statistics, expertise in machine learning, deep learning, and data visualization. "
         "Published research in top conferences. Proficient in Python, R, SQL, and big data technologies.", "Data Science"),
        ("Senior data scientist building recommendation systems using collaborative filtering. "
         "Increased user engagement by 25%. Experience with TensorFlow and PyTorch.", "Data Science"),
        ("ML engineer deploying models to production using MLflow and Kubeflow. "
         "Expertise in feature engineering and model optimization. Strong software engineering skills.", "Data Science"),
        ("Data analyst with expertise in SQL, Tableau, and Excel. Created dashboards and reports for executive team. "
         "Statistical analysis and hypothesis testing experience.", "Data Science"),
        ("NLP scientist building language models and sentiment analysis systems. "
         "Experience with transformers, BERT, and GPT models. Published research in NLP conferences.", "Data Science"),
        
        # Finance (5 samples)
        ("Financial analyst with CFA certification, expertise in financial modeling, risk assessment, and investment analysis. "
         "Managed portfolios worth $50M+. Strong background in accounting and market research.", "Finance"),
        ("Investment analyst conducting due diligence on potential acquisitions. Created financial models and DCF analysis. "
         "Experience with LBO modeling and valuation methods.", "Finance"),
        ("Accountant with expertise in GAAP and IFRS standards. Managed monthly close processes and financial reporting. "
         "Strong attention to detail and analytical skills.", "Finance"),
        ("Risk manager assessing credit and market risk for trading portfolios. "
         "Implemented risk models and stress testing frameworks. Regulatory compliance experience.", "Finance"),
        ("Corporate finance manager leading M&A activities and strategic planning. "
         "Managed relationships with investment banks and auditors. Strong Excel and financial modeling skills.", "Finance"),
        
        # Design (5 samples)
        ("Graphic designer with expertise in Adobe Creative Suite, UI/UX design, and brand identity. "
         "Created award-winning designs for Fortune 500 companies. Proficient in Figma, Sketch, and prototyping.", "Design"),
        ("UI/UX designer creating intuitive user interfaces and experiences. Conducted user research and usability testing. "
         "Expertise in design systems and component libraries.", "Design"),
        ("Product designer with experience in mobile and web applications. Created wireframes, prototypes, and high-fidelity designs. "
         "Proficient in Figma, Adobe XD, and Principle.", "Design"),
        ("Visual designer specializing in brand identity and marketing materials. Created logos, brochures, and digital assets. "
         "Strong typography and color theory skills.", "Design"),
        ("Motion designer with expertise in After Effects and animations. Created engaging motion graphics for videos and presentations. "
         "Experience with 3D modeling in Cinema 4D.", "Design"),
    ]
    
    df = pd.DataFrame(resumes, columns=['Resume', 'Category'])
    return df


# ========================
# TRAINER
# ========================
class ResumeClassifierPyTorch:
    def __init__(self, config=Config):
        self.config = config
        self.preprocessor = TextPreprocessor()
        self.tokenizer = None
        self.label_encoder = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
    
    def prepare_data(self, df, text_column='Resume', category_column='Category'):
        print("=" * 60)
        print("DATA PREPARATION")
        print("=" * 60)
        
        df['cleaned_text'] = df[text_column].apply(self.preprocessor.clean_text)
        df = df[df['cleaned_text'].str.len() > 0]
        
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(df['Category'])
        num_classes = len(self.label_encoder.classes_)
        
        print(f"\nCategories ({num_classes}):")
        for i, cat in enumerate(self.label_encoder.classes_):
            count = (y == i).sum()
            print(f"  {i+1}. {cat}: {count} samples")
        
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
        
        print(self.model)
        print(f"\nTotal parameters: {sum(p.numel() for p in self.model.parameters())}")
        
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
        
        best_val_loss = float('inf')
        patience = 3
        patience_counter = 0
        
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
            
            print(f"Epoch {epoch+1}/{self.config.EPOCHS} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                os.makedirs(self.config.MODEL_PATH, exist_ok=True)
                torch.save(self.model.state_dict(), 
                          os.path.join(self.config.MODEL_PATH, 'best_model_pytorch.pt'))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        self.model.load_state_dict(torch.load(
            os.path.join(self.config.MODEL_PATH, 'best_model_pytorch.pt')
        ))
        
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
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nTest Accuracy: {accuracy:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(
            y_test, 
            y_pred, 
            target_names=self.label_encoder.classes_
        ))
        
        return accuracy, y_pred
    
    def predict(self, text):
        """Predict category for a single resume text"""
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
        
        # Get top 3 predictions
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
        
        # Save model
        torch.save(self.model.state_dict(), os.path.join(path, 'model_pytorch.pt'))
        
        # Save tokenizer and label encoder
        import pickle
        with open(os.path.join(path, 'tokenizer_pytorch.pkl'), 'wb') as f:
            pickle.dump(self.tokenizer, f)
        with open(os.path.join(path, 'label_encoder_pytorch.pkl'), 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        print(f"Model saved to: {path}")


# ========================
# MAIN EXECUTION
# ========================
def main():
    print("=" * 60)
    print("RESUME CLASSIFICATION USING PyTorch RNN")
    print("=" * 60)
    
    # Create sample dataset
    df = create_sample_dataset()
    print(f"\nDataset loaded: {len(df)} samples")
    
    # Initialize classifier
    classifier = ResumeClassifierPyTorch(Config)
    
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
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    
    return classifier


if __name__ == "__main__":
    main()
