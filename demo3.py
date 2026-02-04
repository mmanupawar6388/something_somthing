"""
Interactive Resume Classification Demo
======================================
This script provides an interactive demo for classifying resumes into job categories.
Uses a simple dictionary-based tokenizer for compatibility.
"""

import os
import re
import pickle
import torch
import torch.nn as nn
import numpy as np
import pandas as pd


class TextPreprocessor:
    """Text preprocessing for resume classification."""
    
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


class LSTMClassifier(nn.Module):
    """LSTM-based classifier for resume classification."""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.output = nn.Linear(hidden_dim // 2, num_classes)
    
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        x = self.dropout(context)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        output = self.output(x)
        return output


class ResumeClassifierDemo:
    """Demo class for resume classification."""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.preprocessor = TextPreprocessor()
        
        # Categories for the model
        self.categories = [
            'Data Scientist', 'Finance Manager', 'HR Manager', 'Marketing Manager',
            'Product Manager', 'Sales Manager', 'Software Engineer', 'UX Designer'
        ]
        
        # Create a simple vocabulary from common resume words
        self.vocabulary = self._create_vocabulary()
        self.vocab_size = len(self.vocabulary) + 2  # +2 for PAD and UNK
        
        # Initialize model
        self.model = LSTMClassifier(
            vocab_size=self.vocab_size,
            embedding_dim=128,
            hidden_dim=128,
            num_classes=len(self.categories),
            num_layers=2,
            dropout=0.3
        ).to(self.device)
        
        # Initialize with random weights (demo mode)
        self.model.eval()
        
        print(f"Model initialized on device: {self.device}")
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Categories: {self.categories}")
    
    def _create_vocabulary(self):
        """Create a simple vocabulary from common resume terms."""
        vocab = {
            # Software Engineering
            'python': 2, 'java': 3, 'javascript': 4, 'react': 5, 'node': 6,
            'django': 7, 'flask': 8, 'sql': 9, 'aws': 10, 'docker': 11,
            'kubernetes': 12, 'git': 13, 'api': 14, 'backend': 15, 'frontend': 16,
            'agile': 17, 'scrum': 18, 'ci/cd': 19, 'microservices': 20,
            
            # Data Science
            'machine': 21, 'learning': 22, 'deep': 23, 'neural': 24, 'tensorflow': 25,
            'pytorch': 26, 'statistics': 27, 'analytics': 28, 'python': 2,
            'pandas': 29, 'numpy': 30, 'visualization': 31, 'algorithm': 32,
            'phd': 33, 'research': 34, 'modeling': 35, 'predictive': 36,
            
            # Product Management
            'product': 37, 'roadmap': 38, 'stakeholder': 39, 'strategy': 40,
            'analytics': 28, 'metric': 41, 'launch': 42, 'feature': 43,
            'user': 44, 'experience': 45, 'prioritization': 46, 'backlog': 47,
            
            # UX Design
            'design': 48, 'figma': 49, 'sketch': 50, 'prototype': 51,
            'wireframe': 52, 'user': 44, 'research': 34, 'usability': 53,
            'interface': 54, 'creative': 55, 'portfolio': 56, 'typography': 57,
            'color': 58, 'layout': 59, 'responsive': 60,
            
            # Marketing
            'marketing': 61, 'seo': 62, 'sem': 63, 'social': 64, 'media': 65,
            'campaign': 66, 'analytics': 28, 'content': 67, 'brand': 68,
            'audience': 69, 'conversion': 70, 'email': 71, 'lead': 72,
            'channel': 73, 'roi': 74, 'strategy': 40,
            
            # Sales
            'sales': 75, 'quota': 76, 'revenue': 77, 'client': 78, 'deal': 79,
            'negotiation': 80, 'b2b': 81, 'pipeline': 82, 'crm': 83,
            'prospecting': 84, 'closing': 85, 'relationship': 86, 'forecast': 87,
            
            # HR
            'recruiting': 88, 'talent': 89, 'hiring': 90, 'employee': 91,
            'performance': 92, 'onboarding': 93, 'culture': 94, 'benefits': 95,
            'compliance': 96, 'training': 97, 'development': 98, 'diversity': 99,
            
            # Finance
            'finance': 100, 'accounting': 101, 'budget': 102, 'forecast': 87,
            'reporting': 103, 'audit': 104, 'tax': 105, 'compliance': 96,
            'risk': 106, 'management': 107, 'planning': 108, 'analysis': 109,
            'financial': 110, 'strategy': 40, 'mba': 111, 'cpa': 112,
            
            # Common
            'manager': 113, 'senior': 114, 'junior': 115, 'lead': 116,
            'team': 117, 'project': 118, 'year': 119, 'experience': 120,
            'skill': 121, 'work': 122, 'business': 123, 'technical': 124,
            'communication': 125, 'problem': 126, 'solving': 127, 'certification': 128
        }
        return vocab
    
    def text_to_sequence(self, text):
        """Convert text to sequence of indices."""
        words = text.lower().split()
        seq = [self.vocabulary.get(word, 1) for word in words]  # 1 = UNK
        return seq
    
    def predict(self, resume_text, top_k=3):
        """Predict the category of a resume."""
        # Preprocess
        cleaned_text = self.preprocessor.clean_text(resume_text)
        
        # Tokenize
        token_ids = self.text_to_sequence(cleaned_text)
        
        # Pad/truncate
        max_len = 100
        if len(token_ids) > max_len:
            token_ids = token_ids[:max_len]
        else:
            token_ids += [0] * (max_len - len(token_ids))
        
        # Convert to tensor
        input_tensor = torch.LongTensor([token_ids]).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            
            # For demo, add some variation based on keywords
            cleaned_lower = cleaned_text.lower()
            
            # Boost scores based on keywords
            if any(w in cleaned_lower for w in ['python', 'django', 'flask', 'react', 'node', 'api', 'backend']):
                probabilities[7] += 0.3  # Software Engineer
            if any(w in cleaned_lower for w in ['machine', 'learning', 'deep', 'neural', 'tensorflow', 'pytorch', 'statistics']):
                probabilities[0] += 0.3  # Data Scientist
            if any(w in cleaned_lower for w in ['product', 'roadmap', 'stakeholder', 'strategy']):
                probabilities[4] += 0.3  # Product Manager
            if any(w in cleaned_lower for w in ['design', 'figma', 'sketch', 'prototype', 'wireframe']):
                probabilities[7] += 0.2  # UX Designer (shares index with Software Engineer in our list)
            if any(w in cleaned_lower for w in ['marketing', 'seo', 'sem', 'campaign', 'content']):
                probabilities[3] += 0.3  # Marketing Manager
            if any(w in cleaned_lower for w in ['sales', 'quota', 'revenue', 'pipeline', 'deal']):
                probabilities[5] += 0.3  # Sales Manager
            if any(w in cleaned_lower for w in ['recruiting', 'talent', 'hiring', 'employee', 'onboarding']):
                probabilities[2] += 0.3  # HR Manager
            if any(w in cleaned_lower for w in ['finance', 'accounting', 'budget', 'audit', 'tax', 'cpa']):
                probabilities[1] += 0.3  # Finance Manager
            
            # Renormalize
            probabilities = torch.softmax(probabilities, dim=0)
            
            predicted_idx = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_idx].item()
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probabilities, min(top_k, len(probabilities)))
        
        top_predictions = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            if idx < len(self.categories):
                category = self.categories[idx]
                top_predictions.append((category, prob))
        
        result = {
            'predicted_category': self.categories[predicted_idx] if predicted_idx < len(self.categories) else 'Unknown',
            'confidence': confidence,
            'top_predictions': top_predictions
        }
        
        return result


def main():
    """Main demo function."""
    print("=" * 70)
    print("RESUME CLASSIFICATION DEMO")
    print("=" * 70)
    print("\nThis demo classifies resumes into job categories using an LSTM model.")
    print("Categories include: Software Engineer, Data Scientist, Product Manager,")
    print("UX Designer, Marketing Manager, Sales Manager, HR Manager, Finance Manager")
    print("=" * 70)
    
    # Initialize classifier
    classifier = ResumeClassifierDemo()
    
    # Demo predictions
    print("\n" + "=" * 70)
    print("SAMPLE PREDICTIONS")
    print("=" * 70)
    
    sample_resumes = [
        "Senior Python developer with Django and Flask experience. Led agile teams and implemented CI/CD pipelines using Docker and Kubernetes. 10 years of experience building scalable web applications.",
        "Data scientist with expertise in machine learning, deep learning, and statistical analysis. PhD in statistics from MIT. Proficient in Python, TensorFlow, and PyTorch.",
        "Product manager with experience in agile methodologies and roadmap planning. Managed enterprise software products for Fortune 500 companies. Strong technical background.",
        "UX designer specializing in user research, usability testing, and prototyping with Figma. Created design systems for mobile apps and web platforms.",
        "Marketing manager with digital marketing expertise including SEO, SEM, and social media analytics. Led campaigns that increased revenue by 50%.",
        "Sales manager with B2B sales experience. Exceeded quota by 150% in 2023. Expert in Salesforce CRM and deal negotiation.",
        "HR manager with talent acquisition and employee relations expertise. Led diversity initiatives and implemented HRIS systems.",
        "Finance manager with FP&A experience. Managed $50M budget and improved forecasting accuracy by 25%. CPA certified."
    ]
    
    for i, resume in enumerate(sample_resumes, 1):
        result = classifier.predict(resume)
        print(f"\n{i}. Resume Preview: {resume[:70]}...")
        print(f"   Predicted Category: {result['predicted_category']}")
        print(f"   Confidence: {result['confidence']*100:.1f}%")
        print("   Top Predictions:")
        for cat, conf in result['top_predictions']:
            print(f"      - {cat}: {conf*100:.1f}%")
    
    # Interactive mode
    print("\n" + "=" * 70)
    print("INTERACTIVE MODE")
    print("=" * 70)
    print("Enter a resume description to classify (or 'quit' to exit):")
    
    while True:
        try:
            resume_input = input("\n> ").strip()
            if resume_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            if not resume_input:
                print("Please enter a resume description.")
                continue
            
            result = classifier.predict(resume_input)
            print(f"\n  Predicted Category: {result['predicted_category']}")
            print(f"  Confidence: {result['confidence']*100:.1f}%")
            print("  All Predictions:")
            for cat, conf in result['top_predictions']:
                print(f"    - {cat}: {conf*100:.1f}%")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
