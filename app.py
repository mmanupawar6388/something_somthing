"""
Streamlit Web Interface for Resume Classification
==================================================
A user-friendly web interface for classifying resumes into job categories.
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import re
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Resume Classifier",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================
# MODEL AND PREPROCESSING
# ========================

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


class AttentionLSTM(nn.Module):
    """LSTM with attention mechanism."""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, 
                 num_layers=2, dropout=0.3):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, bidirectional=True, 
                           dropout=dropout if num_layers > 1 else 0)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.output = nn.Linear(hidden_dim // 2, num_classes)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        x = self.dropout(context)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        output = self.output(x)
        return output


@st.cache_resource
def load_model():
    """Load the trained model and artifacts."""
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load artifacts
        tokenizer = pickle.load(open('models/tokenizer_enhanced.pkl', 'rb'))
        label_encoder = pickle.load(open('models/label_encoder_enhanced.pkl', 'rb'))
        
        vocab_size = len(tokenizer) + 2
        num_classes = len(label_encoder.classes_)
        
        # Initialize model
        model = AttentionLSTM(
            vocab_size=vocab_size,
            embedding_dim=128,
            hidden_dim=128,
            num_classes=num_classes,
            num_layers=2,
            dropout=0.3
        ).to(device)
        
        # Load weights
        model.load_state_dict(torch.load('models/best_model_enhanced.pt', map_location=device))
        model.eval()
        
        return model, tokenizer, label_encoder, device
    
    except FileNotFoundError:
        return None, None, None, None


# ========================
# STREAMLIT UI
# ========================

def main():
    # Header
    st.title("📄 Resume Classifier")
    st.markdown("""
    This application uses an LSTM neural network with attention mechanism to classify 
    resumes into job categories such as Software Engineer, Data Scientist, Product Manager, etc.
    """)
    
    # Load model
    model, tokenizer, label_encoder, device = load_model()
    
    if model is None:
        st.error("Model files not found. Please run `resume_classifier_enhanced.py` first to train the model.")
        return
    
    st.success(f"Model loaded successfully! Running on: {device}")
    
    # Sidebar
    st.sidebar.header("About")
    st.sidebar.info("""
    **Model Architecture:**
    - Bidirectional LSTM
    - Attention Mechanism
    - Dropout Regularization
    
    **Supported Categories:**
    """)
    
    for cat in label_encoder.classes_:
        st.sidebar.markdown(f"- {cat}")
    
    # Main content
    st.header("Classify a Resume")
    
    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        ["Paste Resume Text", "Upload CSV File"]
    )
    
    preprocessor = TextPreprocessor()
    
    if input_method == "Paste Resume Text":
        resume_text = st.text_area(
            "Paste resume text here:",
            height=200,
            placeholder="Enter the resume text you want to classify..."
        )
        
        if st.button("Classify Resume", type="primary"):
            if resume_text.strip():
                with st.spinner("Classifying..."):
                    # Preprocess
                    cleaned_text = preprocessor.clean_text(resume_text)
                    
                    # Tokenize
                    tokens = cleaned_text.split()
                    token_ids = [tokenizer.get(token, 1) for token in tokens]
                    
                    # Pad/truncate
                    max_len = 500
                    if len(token_ids) > max_len:
                        token_ids = token_ids[:max_len]
                    else:
                        token_ids += [0] * (max_len - len(token_ids))
                    
                    # Predict
                    with torch.no_grad():
                        input_tensor = torch.LongTensor([token_ids]).to(device)
                        outputs = model(input_tensor)
                        probabilities = torch.softmax(outputs, dim=1)[0]
                        predicted_idx = torch.argmax(probabilities).item()
                        confidence = probabilities[predicted_idx].item()
                        
                        # Get top predictions
                        top_probs, top_indices = torch.topk(probabilities, min(5, len(probabilities)))
                        
                        top_predictions = []
                        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
                            category = label_encoder.inverse_transform([idx])[0]
                            top_predictions.append((category, prob))
                    
                    # Display results
                    st.divider()
                    st.subheader("Classification Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric(
                            "Predicted Category", 
                            label_encoder.inverse_transform([predicted_idx])[0],
                            delta=f"{confidence*100:.1f}% confidence"
                        )
                    
                    with col2:
                        st.progress(confidence)
                        st.caption("Confidence Score")
                    
                    # Top predictions chart
                    st.subheader("Top Predictions")
                    
                    df_predictions = pd.DataFrame(top_predictions, columns=['Category', 'Probability'])
                    df_predictions['Probability %'] = df_predictions['Probability'] * 100
                    
                    st.bar_chart(
                        df_predictions.set_index('Category')['Probability %'],
                        horizontal=True
                    )
                    
                    # Detailed breakdown
                    with st.expander("See detailed breakdown"):
                        for cat, prob in top_predictions:
                            st.write(f"**{cat}**: {prob*100:.1f}%")
                    
                    # Cleaned text preview
                    with st.expander("See cleaned text"):
                        st.text(cleaned_text[:500] + "..." if len(cleaned_text) > 500 else cleaned_text)
            
            else:
                st.warning("Please enter resume text to classify.")
    
    else:  # Upload CSV
        uploaded_file = st.file_uploader(
            "Upload a CSV file with resume data",
            type=['csv'],
            help="CSV should have 'text' and 'category' columns"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write(f"Loaded {len(df)} resumes")
                
                # Show preview
                with st.expander("Preview uploaded data"):
                    st.dataframe(df.head())
                
                # Check columns
                if 'text' not in df.columns:
                    st.error("CSV must have a 'text' column containing resume text")
                    return
                
                # Classify all
                if st.button("Classify All Resumes", type="primary"):
                    results = []
                    
                    progress_bar = st.progress(0)
                    
                    for i, row in df.iterrows():
                        cleaned_text = preprocessor.clean_text(str(row['text']))
                        
                        tokens = cleaned_text.split()
                        token_ids = [tokenizer.get(token, 1) for token in tokens]
                        
                        max_len = 500
                        if len(token_ids) > max_len:
                            token_ids = token_ids[:max_len]
                        else:
                            token_ids += [0] * (max_len - len(token_ids))
                        
                        with torch.no_grad():
                            input_tensor = torch.LongTensor([token_ids]).to(device)
                            outputs = model(input_tensor)
                            probabilities = torch.softmax(outputs, dim=1)[0]
                            predicted_idx = torch.argmax(probabilities).item()
                            confidence = probabilities[predicted_idx].item()
                            
                            predicted_category = label_encoder.inverse_transform([predicted_idx])[0]
                        
                        results.append({
                            'text': row['text'][:100] + '...',
                            'predicted_category': predicted_category,
                            'confidence': confidence
                        })
                        
                        progress_bar.progress((i + 1) / len(df))
                    
                    progress_bar.empty()
                    
                    # Show results
                    results_df = pd.DataFrame(results)
                    st.subheader("Classification Results")
                    st.dataframe(results_df)
                    
                    # Download results
                    csv = results_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "Download Results",
                        csv,
                        "classification_results.csv",
                        "text/csv"
                    )
                    
                    # Statistics
                    st.subheader("Prediction Statistics")
                    category_counts = results_df['predicted_category'].value_counts()
                    st.bar_chart(category_counts)
                    
                    if 'category' in df.columns:
                        st.subheader("Comparison with Original Labels")
                        accuracy = (results_df['predicted_category'] == df['category']).mean()
                        st.metric("Accuracy (if original labels provided)", f"{accuracy*100:.1f}%")
            
            except Exception as e:
                st.error(f"Error processing file: {e}")
    
    # Footer
    st.divider()
    st.caption("Resume Classification System | Built with PyTorch and Streamlit")


if __name__ == "__main__":
    main()
