import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import time
import warnings

# Suppress sklearn version warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Page config
st.set_page_config(
    page_title="Intelligent IDS Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Title
st.title("🚨 Intelligent Intrusion Detection System (IDS) Dashboard")
st.markdown("Real-time network traffic analysis and intrusion detection.")

# Fixed analysis parameters (no configuration)
interval = 0.2  # seconds per packet
max_rows_input = 500  # packets to analyze

# Load model artifacts
@st.cache_resource
def load_model_artifacts():
    try:
        model = xgb.Booster()
        model.load_model("models/xgboost_model.json")
        st.sidebar.info("✓ Model loaded")
    except Exception as e:
        st.sidebar.error(f"Model load error: {e}")
        raise
    
    try:
        with open("models/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        st.sidebar.info("✓ Scaler loaded")
    except Exception as e:
        st.sidebar.error(f"Scaler load error: {e}")
        raise
    
    try:
        with open("models/label_encoders.pkl", "rb") as f:
            label_encoders = pickle.load(f)
        st.sidebar.info("✓ Label encoders loaded")
    except Exception as e:
        st.sidebar.error(f"Label encoders load error: {e}")
        raise
    
    try:
        with open("models/feature_columns.pkl", "rb") as f:
            feature_columns = pickle.load(f)
        st.sidebar.info(f"✓ Feature columns loaded ({len(feature_columns) if feature_columns else 0} features)")
    except Exception as e:
        st.sidebar.error(f"Feature columns load error: {e}")
        raise
    
    # Optional: class labels for multi-class attack types
    class_labels = None
    try:
        with open("models/class_labels.pkl", "rb") as f:
            class_labels = pickle.load(f)
        st.sidebar.info(f"✓ Class labels loaded ({len(class_labels) if class_labels else 0} classes)")
    except Exception:
        st.sidebar.info("ℹ️ No class labels file (using defaults)")
    
    return model, scaler, label_encoders, feature_columns, class_labels

try:
    model, scaler, label_encoders, feature_columns, class_labels = load_model_artifacts()
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# Robust CSV reader with encoding fallback
def read_csv_with_fallback(file_path):
    """Read a CSV file, trying common encodings.
    Falls back to replacing undecodable bytes to avoid UnicodeDecodeError.
    """
    encodings = ["utf-8", "cp1252", "latin1", "iso-8859-1"]
    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            if enc != "utf-8":
                st.sidebar.info(f"ℹ️ Used fallback encoding: {enc}")
            return df
        except UnicodeDecodeError:
            continue
        except Exception as e:
            # Other read errors should surface to the user
            st.sidebar.warning(f"CSV read warning with {enc}: {e}")
            continue
    # Final fallback: replace undecodable characters
    return pd.read_csv(file_path, encoding="utf-8", encoding_errors="replace")

# Load CSV file
@st.cache_data
def load_traffic_data():
    """Load UNSW-NB15 testing set from the same directory as app.py"""
    csv_path = "UNSW_NB15_testing-set.csv"
    df = read_csv_with_fallback(csv_path)
    return df.reset_index(drop=True)

# Main content
try:
    df = load_traffic_data()
    st.sidebar.success(f"✅ Loaded {len(df)} traffic records")
except Exception as e:
    st.error(f"❌ Error loading CSV file: {e}")
    st.info("Please ensure 'UNSW_NB15_testing-set.csv' is in the same directory as app.py")
    st.stop()

# Dataset loaded (no preview shown)

# Preprocess function (adjust based on your training preprocessing)
def preprocess_input(df, feature_columns, label_encoders, scaler):
    # Ensure columns match training
    df = df.copy()
    
    # Validate inputs
    if feature_columns is None:
        raise ValueError("feature_columns is None - model artifacts not loaded correctly")
    if label_encoders is None:
        raise ValueError("label_encoders is None - model artifacts not loaded correctly")
    if scaler is None:
        raise ValueError("scaler is None - model artifacts not loaded correctly")
    
    # Encode categorical features if present
    for col, le in label_encoders.items():
        if col in df.columns:
            # Map unseen categories to a known one to avoid errors
            try:
                valid = set(le.classes_.tolist())
                df[col] = df[col].apply(lambda x: x if x in valid else le.classes_[0])
                df[col] = le.transform(df[col])
            except Exception:
                # If transform fails, fill with first class code
                df[col] = le.transform([le.classes_[0]])[0]
    
    # Align columns with training
    missing_cols = set(feature_columns) - set(df.columns)
    for col in missing_cols:
        df[col] = 0
    
    df = df[feature_columns]
    
    # Scale
    df_scaled = scaler.transform(df)
    
    return df_scaled

# Live Network Traffic Detection
st.subheader("📡 Live Network Traffic Detection")

max_rows = min(int(max_rows_input), len(df))

# Preprocess once
X_processed = preprocess_input(df, feature_columns, label_encoders, scaler)
confidences = []
counts = {}
# Use loaded class labels or fallback
if class_labels and len(class_labels) > 0:
    labels = class_labels
else:
    labels = ['DoS', 'Exploits', 'Fuzzers', 'Generic', 'Normal', 'Other Attacks']
    
for lbl in labels:
    counts[lbl] = 0

# Create placeholders
line_placeholder = st.empty()
bar_placeholder = st.empty()
status_placeholder = st.empty()
metrics_placeholder = st.empty()

# Stream rows with error handling
for i in range(max_rows):
    try:
        row = X_processed[i:i+1]
        dmatrix = xgb.DMatrix(row)
        proba = model.predict(dmatrix)
        
        if proba.ndim == 1:
            conf = float(proba[0])
            pred_idx = int(conf > 0.5)
            pred_label = labels[pred_idx] if pred_idx < len(labels) else str(pred_idx)
        else:
            pred_idx = int(np.argmax(proba[0]))
            pred_label = labels[pred_idx] if pred_idx < len(labels) else str(pred_idx)
            conf = float(np.max(proba[0]))
        
        confidences.append({"row": i+1, "confidence": conf, "label": pred_label})
        counts[pred_label] = counts.get(pred_label, 0) + 1
        
        # Update line chart (confidence over time)
        conf_df = pd.DataFrame(confidences)
        fig_line = px.line(conf_df, x="row", y="confidence", color="label", 
                          title="Prediction Confidence Over Time",
                          labels={"row": "Packet #", "confidence": "Confidence", "label": "Prediction"})
        fig_line.update_yaxes(range=[0, 1])
        fig_line.update_layout(height=400)
        line_placeholder.plotly_chart(fig_line, use_container_width=True)
        
        # Update bar chart (class counts)
        cnt_df = pd.DataFrame({"label": list(counts.keys()), "count": list(counts.values())})
        fig_bar = px.bar(cnt_df, x="label", y="count", 
                        title="Detected Traffic Types",
                        labels={"label": "Type", "count": "Count"},
                        color="label")
        fig_bar.update_layout(height=400, showlegend=False)
        bar_placeholder.plotly_chart(fig_bar, use_container_width=True)
        
        # Metrics
        total = sum(counts.values())
        metrics_cols = metrics_placeholder.columns(len(counts) + 1)
        metrics_cols[0].metric("Total Packets", total)
        for idx, (lbl, cnt) in enumerate(counts.items(), 1):
            pct = (cnt / total * 100) if total > 0 else 0
            metrics_cols[idx].metric(lbl, cnt, f"{pct:.1f}%")
        
        status_placeholder.info(f"⚡ Processing: {i+1}/{max_rows} packets • Last: **{pred_label}** (confidence: {conf:.2%})")
        time.sleep(interval)
    except Exception as e:
        # Handle WebSocket errors gracefully (user closed browser, connection lost, etc.)
        if "WebSocket" in str(type(e).__name__) or "Stream" in str(type(e).__name__):
            status_placeholder.warning(f"⚠️ Connection closed. Processed {i}/{max_rows} packets.")
            break
        else:
            # Re-raise other exceptions
            raise

status_placeholder.success(f"✅ Analysis complete! Processed {len(confidences)} packets.")

# Final summary
st.markdown("---")
st.subheader("📊 Session Summary")
summary_df = pd.DataFrame(confidences)

col1, col2 = st.columns(2)
with col1:
    st.metric("Average Confidence", f"{summary_df['confidence'].mean():.2%}")
    st.metric("Min Confidence", f"{summary_df['confidence'].min():.2%}")
with col2:
    st.metric("Max Confidence", f"{summary_df['confidence'].max():.2%}")
    most_common = summary_df['label'].mode()[0]
    st.metric("Most Common Prediction", most_common)

# Download results
csv = summary_df.to_csv(index=False)
st.download_button(
        label="📥 Download Results (CSV)",
        data=csv,
        file_name="ids_results.csv",
)

# Footer
st.markdown("---")
st.caption("Intelligent IDS Dashboard | Project 1 - IDS Intelligent | Powered by XGBoost & Streamlit")
