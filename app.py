import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest

# Page configuration
st.set_page_config(page_title="AI Insight Engine", layout="wide")

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .stApp { background-color: #0e1117; color: #ffffff; }
    h1 { color: #58a6ff !important; text-align: center; }
    .stButton>button { width: 100%; border-radius: 5px; background-color: #238636; color: white; }
    </style>
    """, unsafe_allow_html=True)

st.title("🚀 AI-Powered Data Insight Engine")
st.markdown("<p style='text-align: center;'>Advanced Anomaly Detection & Pattern Recognition</p>", unsafe_allow_html=True)
st.markdown("---")

uploaded_file = st.file_uploader("📂 Upload your CSV file here", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, encoding='latin1', low_memory=False)
        st.success("✅ File loaded successfully!")
        
        tab1, tab2, tab3 = st.tabs(["📊 Data Overview", "📋 Structure", "🤖 AI Anomaly Detection"])
        
        with tab1:
            st.dataframe(df.head(10), use_container_width=True)
            
        with tab2:
            st.table(pd.DataFrame({"Data Type": df.dtypes, "Null Values": df.isnull().sum()}))

        with tab3:
            numeric_df = df.select_dtypes(include=['number'])
            
            if not numeric_df.empty:
                # Anomaly Detection
                model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
                df['anomaly'] = model.fit_predict(numeric_df.fillna(0))
                
                # --- NEW STEP: 3D Visualization (Advanced Chart) ---
                st.write("### 3D Pattern Analysis: Normal (Blue) vs Anomalies (Red)")
                # Selecting first three columns for 3D plot, or cycling through
                x_col = numeric_df.columns[0]
                y_col = numeric_df.columns[1] if len(numeric_df.columns) > 1 else numeric_df.columns[0]
                z_col = numeric_df.columns[2] if len(numeric_df.columns) > 2 else numeric_df.columns[0]
                
                fig = px.scatter_3d(df, x=x_col, y=y_col, z=z_col, color=df['anomaly'].astype(str),
                                    title="Interactive 3D Pattern Explorer",
                                    labels={x_col: x_col, y_col: y_col, z_col: z_col, 'color': 'Cluster Type'},
                                    color_discrete_map={"1": "#1f77b4", "-1": "#d62728"},
                                    opacity=0.7)
                # Improving plot style
                fig.update_layout(scene=dict(xaxis=dict(gridcolor="white"), yaxis=dict(gridcolor="white"), zaxis=dict(gridcolor="white")),
                                 margin=dict(r=20, l=10, b=10, t=40))
                st.plotly_chart(fig, use_container_width=True)
                # -----------------------------------------------------

                # Anomaly Report
                anomalies = df[df['anomaly'] == -1]
                st.write(f"⚠️ Found {len(anomalies)} potential anomalies.")
                st.dataframe(anomalies, use_container_width=True)
                
                # Download Feature
                csv = anomalies.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Anomaly Report (CSV)", csv, "anomalies.csv", "text/csv")
            else:
                st.warning("No numeric columns found for analysis.")
                
    except Exception as e:
        st.error(f"Error loading file: {e}")