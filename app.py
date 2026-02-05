"""
Streamlit Web Interface for Resume Classification
==================================================
A user-friendly web interface for classifying resumes into job categories.
Uses keyword-based classification for reliable results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
from pathlib import Path
import os

# ========================
# SAMPLE RESUMES FOR TESTING
# ========================

SAMPLE_RESUMES = [
    {
        "name": "Software Engineer",
        "text": """Senior Python Developer with extensive experience in Django and Flask frameworks.
        Led agile development teams and implemented CI/CD pipelines using Docker and Kubernetes.
        10+ years of experience building scalable web applications and RESTful APIs.
        Proficient in JavaScript, React, Node.js, PostgreSQL, and AWS cloud services."""
    },
    {
        "name": "Data Scientist",
        "text": """Data Scientist with PhD in Statistics from MIT.
        Expert in machine learning, deep learning, and neural networks.
        Proficient in Python, TensorFlow, PyTorch, pandas, and numpy.
        Published research in top conferences on predictive modeling and AI algorithms."""
    },
    {
        "name": "Product Manager",
        "text": """Product Manager with experience in agile methodologies and product roadmap planning.
        Managed enterprise software products for Fortune 500 companies.
        Strong technical background with expertise in stakeholder management and product strategy.
        Launched products that generated $10M+ in revenue."""
    },
    {
        "name": "UX Designer",
        "text": """UX Designer specializing in user research, usability testing, and prototyping.
        Expert in Figma, Sketch, and Adobe XD for creating design systems.
        Created intuitive interfaces for mobile apps and web platforms.
        Portfolio includes work with major tech companies and startups."""
    },
    {
        "name": "Marketing Manager",
        "text": """Marketing Manager with digital marketing expertise including SEO, SEM, and social media.
        Led marketing campaigns that increased brand awareness by 200%.
        Expert in content marketing, email campaigns, and analytics.
        Managed marketing budgets exceeding $500K annually."""
    },
    {
        "name": "Sales Manager",
        "text": """Sales Manager with B2B sales experience and track record of exceeding quotas.
        Expert in Salesforce CRM, deal negotiation, and pipeline management.
        Generated $5M+ in revenue through strategic client relationships.
        Strong background in sales forecasting and team leadership."""
    },
    {
        "name": "HR Manager",
        "text": """HR Manager with talent acquisition and employee relations expertise.
        Led diversity initiatives and implemented HRIS systems across the organization.
        Skilled in performance management, onboarding, and training development.
        Certified SHRM-SCP with 15 years of HR experience."""
    },
    {
        "name": "Finance Manager",
        "text": """Finance Manager with FP&A experience and CPA certification.
        Managed $50M budgets and improved forecasting accuracy by 25%.
        Expert in financial analysis, risk management, and strategic planning.
        Strong background in accounting, auditing, and tax compliance."""
    }
]

# ========================
# KEYWORD-BASED CLASSIFIER
# ========================

class KeywordClassifier:
    """Keyword-based classifier for resume categorization."""
    
    CATEGORIES = [
        'Data Scientist', 'Finance Manager', 'HR Manager', 'Marketing Manager',
        'Product Manager', 'Sales Manager', 'Software Engineer', 'UX Designer'
    ]
    
    KEYWORDS = {
        'Data Scientist': [
            'machine learning', 'deep learning', 'neural network', 'tensorflow',
            'pytorch', 'statistics', 'analytics', 'python', 'data science',
            'phd', 'research', 'modeling', 'predictive', 'algorithm', 'ai',
            'artificial intelligence', 'data analysis', 'big data', 'sql'
        ],
        'Finance Manager': [
            'finance', 'accounting', 'budget', 'forecast', 'reporting', 'audit',
            'tax', 'compliance', 'risk', 'management', 'planning', 'analysis',
            'financial', 'strategy', 'mba', 'cpa', 'cfo', 'treasury', 'investment'
        ],
        'HR Manager': [
            'recruiting', 'talent', 'hiring', 'employee', 'performance',
            'onboarding', 'culture', 'benefits', 'compliance', 'training',
            'development', 'diversity', 'hr', 'human resources', 'shrm',
            'labor relations', 'compensation', 'workforce'
        ],
        'Marketing Manager': [
            'marketing', 'seo', 'sem', 'social media', 'campaign', 'analytics',
            'content', 'brand', 'audience', 'conversion', 'email', 'lead',
            'channel', 'roi', 'strategy', 'digital marketing', 'growth',
            'engagement', 'reach'
        ],
        'Product Manager': [
            'product', 'roadmap', 'stakeholder', 'strategy', 'analytics',
            'metric', 'launch', 'feature', 'user', 'experience', 'prioritization',
            'backlog', 'agile', 'scrum', 'jira', 'roadmapping', 'vision'
        ],
        'Sales Manager': [
            'sales', 'quota', 'revenue', 'client', 'deal', 'negotiation',
            'b2b', 'pipeline', 'crm', 'prospecting', 'closing', 'relationship',
            'forecast', 'territory', 'account', 'lead generation', 'cold calling'
        ],
        'Software Engineer': [
            'python', 'java', 'javascript', 'react', 'node', 'django', 'flask',
            'sql', 'aws', 'docker', 'kubernetes', 'git', 'api', 'backend',
            'frontend', 'agile', 'scrum', 'ci/cd', 'microservices', 'cloud',
            'programming', 'developer', 'software'
        ],
        'UX Designer': [
            'design', 'figma', 'sketch', 'prototype', 'wireframe', 'usability',
            'interface', 'creative', 'portfolio', 'typography', 'color', 'layout',
            'responsive', 'user research', 'ux', 'ui', 'visual', 'interaction'
        ]
    }
    
    def __init__(self):
        self.categories = self.CATEGORIES
        self.keywords = self.KEYWORDS
    
    def clean_text(self, text):
        """Clean and preprocess text."""
        if not isinstance(text, str):
            return ""
        return text.lower()
    
    def classify(self, text):
        """Classify resume text into category."""
        cleaned_text = self.clean_text(text)
        
        scores = {cat: 0 for cat in self.categories}
        
        # Count keyword matches
        for category, keywords in self.keywords.items():
            for keyword in keywords:
                if keyword.lower() in cleaned_text:
                    scores[category] += 1
        
        # Find top categories
        sorted_cats = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        if sorted_cats[0][1] == 0:
            # No keywords matched, return default
            return {
                'predicted_category': 'Software Engineer',
                'confidence': 0.25,
                'top_predictions': [('Software Engineer', 0.25)] + 
                                  [(cat, 0.25/7) for cat in self.categories[1:]]
            }
        
        # Normalize scores to probabilities
        total = sum(scores.values())
        probs = {cat: score/total for cat, score in scores.items()}
        
        # Sort by probability
        top_predictions = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # Get top category and confidence
        predicted_category, confidence = top_predictions[0]
        
        # Renormalize top predictions
        top_conf = sum(p[1] for p in top_predictions)
        top_predictions = [(cat, prob/top_conf) for cat, prob in top_predictions]
        
        return {
            'predicted_category': predicted_category,
            'confidence': confidence,
            'top_predictions': top_predictions
        }


# Page configuration
st.set_page_config(
    page_title="Resume Classifier",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================
# MAIN APPLICATION
# ========================

def main():
    st.title("📄 Resume Job Category Detector")
    st.markdown("Paste your resume text below to instantly detect the job category!")
    
    # Initialize classifier
    classifier = KeywordClassifier()
    
    # Sidebar - Info
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This AI-powered tool analyzes resume text and predicts the most suitable job category using keyword analysis.
        
        **Supported Categories:**
        - Data Scientist
        - Finance Manager
        - HR Manager
        - Marketing Manager
        - Product Manager
        - Sales Manager
        - Software Engineer
        - UX Designer
        """)
        
        st.divider()
        
        st.info("🔍 Uses keyword matching for reliable classification")
    
    # Tabs for different modes
    tab1, tab2, tab3 = st.tabs(["🔍 Single Resume", "📋 Batch Prediction", "🧪 Try Samples"])
    
    with tab1:
        st.divider()
        st.subheader("Enter Resume Text")
        resume_text = st.text_area(
            "Paste your resume content here:",
            height=250,
            placeholder="Copy and paste your resume text here... The model will automatically detect the job category."
        )
        
        col1, col2 = st.columns([3, 1])
        
        with col2:
            classify_btn = st.button("🔍 Detect", type="primary", use_container_width=True)
        
        if classify_btn or resume_text:
            if resume_text.strip() and classify_btn:
                with st.spinner("🔄 Analyzing resume..."):
                    result = classifier.classify(resume_text)
                
                _display_results(result, resume_text, classifier.categories)
            
            elif resume_text.strip() == "":
                st.info("👆 Paste your resume text above to get started!")
    
    with tab2:
        st.divider()
        st.subheader("📋 Batch Resume Classification")
        st.markdown("Upload a CSV file with resumes to classify multiple entries at once.")
        
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'], help="CSV should have a column with resume text")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write("Preview of uploaded data:")
                st.dataframe(df.head())
                
                # Let user select which column contains the text
                text_columns = df.columns.tolist()
                selected_column = st.selectbox("Select column with resume text:", text_columns)
                
                if st.button("🚀 Run Batch Classification"):
                    results = []
                    progress_bar = st.progress(0)
                    
                    for i, (_, row) in enumerate(df.iterrows()):
                        resume_text = str(row[selected_column])
                        result = classifier.classify(resume_text)
                        results.append({
                            'Resume': resume_text[:100] + '...' if len(resume_text) > 100 else resume_text,
                            'Predicted Category': result['predicted_category'],
                            'Confidence': f"{result['confidence']*100:.1f}%"
                        })
                        progress_bar.progress((i + 1) / len(df))
                    
                    results_df = pd.DataFrame(results)
                    st.write("### Classification Results:")
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Download button
                    csv = results_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📥 Download Results",
                        csv,
                        "classification_results.csv",
                        "text/csv",
                        key='download-csv'
                    )
                    
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    with tab3:
        st.divider()
        st.subheader("🧪 Try Sample Resumes")
        st.markdown("Click on any sample resume to see how the classifier performs:")
        
        # Create columns for sample buttons
        cols = st.columns(4)
        for i, sample in enumerate(SAMPLE_RESUMES):
            with cols[i % 4]:
                if st.button(f"📝 {sample['name']}", key=f"sample_{i}", use_container_width=True):
                    st.session_state['sample_text'] = sample['text']
        
        # Show selected sample and classify
        if 'sample_text' in st.session_state and st.session_state['sample_text']:
            sample_text = st.session_state['sample_text']
            
            st.markdown("---")
            st.markdown("**Selected Sample Resume:**")
            st.info(sample_text)
            
            if st.button("🔍 Classify This Sample", type="primary"):
                with st.spinner("🔄 Analyzing resume..."):
                    result = classifier.classify(sample_text)
                
                _display_results(result, sample_text, classifier.categories)
            
            if st.button("❌ Clear Sample"):
                del st.session_state['sample_text']
                st.rerun()


def _display_results(result, original_text, categories):
    """Display classification results."""
    st.divider()
    st.subheader("📊 Detection Results")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.metric(
            "Detected Category",
            result['predicted_category'],
            f"{result['confidence']*100:.1f}% confidence"
        )
    
    with col2:
        st.metric("Confidence Score", f"{result['confidence']*100:.0f}%")
    
    with col3:
        st.metric("Total Categories", len(categories))
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Top 5 Matches")
        df_pred = pd.DataFrame(result['top_predictions'], columns=['Category', 'Probability'])
        df_pred['Confidence'] = (df_pred['Probability'] * 100).round(1).astype(str) + '%'
        st.dataframe(
            df_pred[['Category', 'Confidence']],
            use_container_width=True,
            hide_index=True
        )
    
    with col2:
        st.subheader("📈 Confidence Distribution")
        df_pred['Probability %'] = df_pred['Probability'] * 100
        st.bar_chart(
            df_pred.set_index('Category')['Probability %'],
            height=300
        )
    
    st.divider()
    st.subheader("📝 Processing Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Original Text Length", f"{len(original_text)} characters")
    
    with col2:
        cleaned = original_text.lower()
        word_count = len([w for w in cleaned.split() if len(w) > 2])
        st.metric("Word Count", word_count)


if __name__ == "__main__":
    main()
