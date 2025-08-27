import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="CVD Risk Assessment Tool",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-card {
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .risk-low {
        background-color: #d4edda;
        border: 2px solid #28a745;
        color: #155724;
    }
    .risk-moderate {
        background-color: #fff3cd;
        border: 2px solid #ffc107;
        color: #856404;
    }
    .risk-high {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_threshold():
    """Load the trained model and optimal threshold"""
    try:
        with open("best_cvd_model.pkl", "rb") as f:
            model = pickle.load(f)
        try:
            with open("optimal_threshold.pkl", "rb") as f:
                threshold = pickle.load(f)
        except FileNotFoundError:
            threshold = 0.5
            st.warning("Threshold file not found, using default threshold of 0.5")
        return model, threshold
    except FileNotFoundError:
        st.error("Model file not found. Please ensure 'best_cvd_model.pkl' is in the app directory.")
        return None, None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

def get_risk_category(probability):
    """Categorize risk based on probability"""
    if probability < 0.15:
        return "Low", "risk-low"
    elif probability < 0.35:
        return "Moderate", "risk-moderate"
    else:
        return "High", "risk-high"

def create_feature_importance_chart():
    """Create feature importance visualization"""
    # Your model's feature importance from Phase 3
    importance_dict = {
        'Difficulty Walking': 31.8,
        'High Blood Pressure': 27.8,
        'Age': 11.5,
        'High Cholesterol': 11.2,
        'Diabetes': 6.2,
        'Smoking History': 5.2,
        'Physical Health Days': 3.0,
        'Income Level': 2.1,
        'Education Level': 0.6,
        'Physical Activity': 0.5
    }
    
    fig = px.bar(
        x=list(importance_dict.keys()),
        y=list(importance_dict.values()),
        title="Feature Importance in CVD Risk Prediction",
        labels={'x': 'Health Indicators', 'y': 'Importance (%)'},
        color=list(importance_dict.values()),
        color_continuous_scale='Reds'
    )
    fig.update_layout(height=400, showlegend=False, xaxis_tickangle=-45)
    return fig

def main():
    st.markdown('<h1 class="main-header">Cardiovascular Disease Risk Assessment</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    model, threshold = load_model_and_threshold()
    if model is None:
        st.stop()
    
    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Demographics & Physical Health")
        
        # Age (1-13 scale from your data)
        age = st.selectbox(
            "Age Group",
            options=list(range(1, 14)),
            format_func=lambda x: {
                1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44",
                6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69",
                11: "70-74", 12: "75-79", 13: "80+"
            }.get(x, f"Group {x}"),
            index=4
        )
        
        # Physical health days (0-30)
        phys_hlth = st.slider(
            "Physical Health Issues (days in past 30 days)",
            min_value=0, max_value=30, value=0,
            help="Days when physical health was not good"
        )
        
        # Difficulty walking
        diff_walk = st.radio(
            "Difficulty Walking or Climbing Stairs",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
            index=0
        )
        
        # Physical activity
        phys_activity = st.radio(
            "Physical Activity (past 30 days, not including job)",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
            index=1
        )
        
        # Income (1-8 scale)
        income = st.selectbox(
            "Annual Household Income",
            options=list(range(1, 9)),
            format_func=lambda x: {
                1: "Less than $10,000", 2: "$10,000-$15,000", 3: "$15,000-$20,000",
                4: "$20,000-$25,000", 5: "$25,000-$35,000", 6: "$35,000-$50,000",
                7: "$50,000-$75,000", 8: "$75,000 or more"
            }.get(x, f"Level {x}"),
            index=5
        )
    
    with col2:
        st.subheader("Health Conditions & Lifestyle")
        
        # Diabetes
        diabetes = st.radio(
            "Diabetes Status",
            options=[0, 1],
            format_func=lambda x: "No Diabetes" if x == 0 else "Prediabetes or Diabetes",
            index=0
        )
        
        # High Blood Pressure
        high_bp = st.radio(
            "High Blood Pressure",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
            index=0
        )
        
        # High Cholesterol
        high_chol = st.radio(
            "High Cholesterol",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
            index=0
        )
        
        # Smoking
        smoker = st.radio(
            "Smoking History (100+ cigarettes in lifetime)",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
            index=0
        )
        
        # Education (1-6 scale)
        education = st.selectbox(
            "Education Level",
            options=list(range(1, 7)),
            format_func=lambda x: {
                1: "Never attended or kindergarten only", 2: "Elementary (Grades 1-8)",
                3: "Some high school (Grades 9-11)", 4: "High school graduate/GED",
                5: "Some college/technical school", 6: "College graduate"
            }.get(x, f"Level {x}"),
            index=3
        )
    
    st.markdown("---")
    
    # Prediction button
    if st.button("Calculate CVD Risk", type="primary", use_container_width=True):
        try:
            # Prepare input data - EXACT order from your Phase 3 training
            input_data = pd.DataFrame({
                'DiffWalk': [diff_walk],
                'Age': [age],
                'HighBP': [high_bp],
                'PhysHlth': [phys_hlth],
                'HighChol': [high_chol],
                'Diabetes_binary': [diabetes],
                'Income': [income],
                'Smoker': [smoker],
                'Education': [education],
                'PhysActivity': [phys_activity]
            })
            
            # Make prediction
            probability = model.predict_proba(input_data)[0][1]
            prediction = 1 if probability >= threshold else 0
            
            # Display results
            st.markdown("## Risk Assessment Results")
            
            # Risk probability
            risk_category, risk_class = get_risk_category(probability)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    label="CVD Risk Probability",
                    value=f"{probability:.1%}",
                    delta=f"Threshold: {threshold:.3f}"
                )
            
            with col2:
                st.markdown(f'<div class="risk-card {risk_class}"><h3>Risk Level: {risk_category}</h3></div>', 
                           unsafe_allow_html=True)
            
            with col3:
                st.metric(
                    label="Model Prediction",
                    value="Positive" if prediction == 1 else "Negative",
                    delta="CVD Risk Detected" if prediction == 1 else "Low CVD Risk"
                )
            
            # Feature importance chart
            st.markdown("## Understanding Your Risk Factors")
            fig = create_feature_importance_chart()
            st.plotly_chart(fig, use_container_width=True)
            
            # Personalized recommendations
            st.markdown("## Personalized Recommendations")
            
            recommendations = []
            
            if high_bp == 1:
                recommendations.append("🩺 **High Blood Pressure**: Monitor regularly and follow medical treatment plan")
            
            if high_chol == 1:
                recommendations.append("🥗 **High Cholesterol**: Consider dietary changes and medication as prescribed")
            
            if diabetes == 1:
                recommendations.append("💊 **Diabetes Management**: Maintain blood sugar control and regular monitoring")
            
            if smoker == 1:
                recommendations.append("🚭 **Smoking**: Consider smoking cessation programs and support")
            
            if phys_activity == 0:
                recommendations.append("🏃‍♂️ **Physical Activity**: Aim for at least 150 minutes moderate exercise weekly")
            
            if diff_walk == 1:
                recommendations.append("🚶‍♀️ **Mobility**: Consult healthcare provider about safe exercise options")
            
            # General recommendations
            recommendations.extend([
                "👨‍⚕️ **Regular Check-ups**: Schedule regular cardiovascular screenings",
                "🥙 **Healthy Diet**: Follow heart-healthy eating patterns",
                "😴 **Sleep**: Maintain 7-9 hours of quality sleep nightly",
                "🧘‍♂️ **Stress Management**: Practice stress reduction techniques"
            ])
            
            for rec in recommendations:
                st.markdown(f"- {rec}")
            
            # Diabetes-specific insights
            if diabetes == 1:
                st.markdown("### Diabetes & CVD Connection")
                st.info("""
                **Research Finding**: People with diabetes have a 2.83× higher risk of cardiovascular disease.
                This assessment incorporates this elevated risk into your personalized prediction.
                
                **Key Actions for Diabetic Patients:**
                - Maintain HbA1c levels as recommended by your doctor
                - Monitor blood pressure closely (target <130/80 mmHg)
                - Take prescribed medications consistently
                - Schedule regular cardiology evaluations
                """)
                
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            st.error("Please check that your model file is compatible.")
    
    # Model information
    with st.expander("About This Assessment Tool"):
        st.markdown("""
        **Model Performance:**
        - Accuracy: 88.1%
        - AUC Score: 0.817 (Excellent)
        - Optimized for improved CVD detection
        
        **Data Source:** 
        Based on 253,680 individuals from the Behavioral Risk Factor Surveillance System (BRFSS) 2015
        
        **Important Note:** 
        This tool is for educational purposes only and should not replace professional medical advice. 
        Always consult with healthcare providers for proper diagnosis and treatment.
        """)

if __name__ == "__main__":
    main()
