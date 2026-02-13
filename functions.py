import pandas as pd
import numpy as np
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import VotingClassifier
import joblib
import os

# Feature statistics for validation and display
FEATURE_STATS = {
    'koi_score': {'type': 'number', 'mean': 0.4584518332636275, 'std': 0.44123148353121955, 'min': 0.0, 'max': 1.0},
    'koi_period': {'type': 'number', 'mean': 62.26732860817468, 'std': 126.6168568639902, 'min': 0.293630085, 'max': 1693.663623},
    'koi_eccen': {'type': 'number', 'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0},
    'koi_impact': {'type': 'number', 'mean': 0.6878297783354245, 'std': 2.9382626684669937, 'min': 0.0, 'max': 100.806},
    'koi_duration': {'type': 'number', 'mean': 5.639043539662624, 'std': 6.533960015986627, 'min': 0.052, 'max': 138.54},
    'koi_depth': {'type': 'number', 'mean': 22944.69293182769, 'std': 81329.60633180614, 'min': 0.0, 'max': 1540000.0},
    'koi_prad': {'type': 'number', 'mean': 91.74992611180816, 'std': 2887.187566596238, 'min': 0.08, 'max': 200346.0},
    'koi_teq': {'type': 'number', 'mean': 1076.5279520423812, 'std': 846.8074503744664, 'min': 92.0, 'max': 14667.0},
    'koi_max_sngle_ev': {'type': 'number', 'mean': 161.11716896188483, 'std': 760.3584700731476, 'min': 2.4174368, 'max': 22982.162},
    'koi_max_mult_ev': {'type': 'number', 'mean': 933.8409393549839, 'std': 4084.8307318472553, 'min': 7.1052256, 'max': 120049.68},
    'koi_model_snr': {'type': 'number', 'mean': 252.59742088387003, 'std': 790.8093263109375, 'min': 0.0, 'max': 9054.7},
    'koi_count': {'type': 'number', 'mean': 1.410149170500488, 'std': 0.8793140119871554, 'min': 1.0, 'max': 7.0},
    'koi_num_transits': {'type': 'number', 'mean': 356.68297783354245, 'std': 522.5582669635414, 'min': 0.0, 'max': 2664.0},
    'koi_bin_oedp_sig': {'type': 'number', 'mean': 0.41955990520005576, 'std': 0.4616369604461472, 'min': -1.0, 'max': 1.0},
    'koi_steff': {'type': 'number', 'mean': 5712.019657047261, 'std': 784.8739137880359, 'min': 2661.0, 'max': 15896.0},
    'koi_slogg': {'type': 'number', 'mean': 4.3171341140387565, 'std': 0.42347118039809906, 'min': 0.047, 'max': 5.283},
    'koi_srad': {'type': 'number', 'mean': 1.7064635438449742, 'std': 6.290912550056108, 'min': 0.116, 'max': 229.908},
    'koi_smass': {'type': 'number', 'mean': 1.0197575630837863, 'std': 0.3346207981518798, 'min': 0.0, 'max': 3.735},
    'koi_kepmag': {'type': 'number', 'mean': 14.257916213578698, 'std': 1.3929874806027713, 'min': 6.966, 'max': 20.003},
    'koi_fwm_stat_sig': {'type': 'number', 'mean': 0.13631660393140946, 'std': 0.24347494720257057, 'min': 0.0, 'max': 1.0},
    'koi_fwm_prao': {'type': 'number', 'mean': 0.00025513655374320384, 'std': 0.06185536217988318, 'min': -4.0, 'max': 1.19},
    'koi_fwm_pdeco': {'type': 'number', 'mean': -0.0011149393280356894, 'std': 0.10130647874202707, 'min': -6.0, 'max': 5.0},
    'koi_dicco_mra': {'type': 'number', 'mean': -0.033339188624006685, 'std': 2.272793239079727, 'min': -25.1, 'max': 29.0},
    'koi_dicco_msky': {'type': 'number', 'mean': 1.7552152516380872, 'std': 2.7503355933661315, 'min': 0.0, 'max': 42.5},
    'koi_dikco_mra': {'type': 'number', 'mean': -0.030579813188345174, 'std': 2.238788335034144, 'min': -27.8, 'max': 30.0},
    'koi_dikco_msky': {'type': 'number', 'mean': 1.7060469817370696, 'std': 2.742066763587043, 'min': 0.0, 'max': 42.4}
}

# Feature descriptions for better UX
FEATURE_DESCRIPTIONS = {
    'koi_score': 'KOI Score - Overall score for the candidate',
    'koi_period': 'Orbital Period (days) - Time for one complete orbit',
    'koi_eccen': 'Eccentricity - Orbital shape (0=circular, >0=elliptical)',
    'koi_impact': 'Impact Parameter - How centered the transit is',
    'koi_duration': 'Transit Duration (hours) - How long the transit lasts',
    'koi_depth': 'Transit Depth (ppm) - How much light is blocked',
    'koi_prad': 'Planet Radius (Earth radii) - Size compared to Earth',
    'koi_teq': 'Equilibrium Temperature (K) - Expected planet temperature',
    'koi_max_sngle_ev': 'Max Single Event Statistic - Strongest single transit',
    'koi_max_mult_ev': 'Max Multiple Event Statistic - Strongest multiple transit',
    'koi_model_snr': 'Model Signal-to-Noise Ratio - Quality of detection',
    'koi_count': 'Planet Count - Number of planets in system',
    'koi_num_transits': 'Number of Transits - Total observed transits',
    'koi_bin_oedp_sig': 'Binary Discrimination Test - Eclipsing binary test',
    'koi_steff': 'Stellar Effective Temperature (K) - Host star temperature',
    'koi_slogg': 'Stellar Surface Gravity (log g) - Host star gravity',
    'koi_srad': 'Stellar Radius (Solar radii) - Host star size',
    'koi_smass': 'Stellar Mass (Solar masses) - Host star mass',
    'koi_kepmag': 'Kepler Magnitude - Apparent brightness',
    'koi_fwm_stat_sig': 'FW Momentum Dump Statistical Significance',
    'koi_fwm_prao': 'FW Momentum Dump Phase Rate of Change',
    'koi_fwm_pdeco': 'FW Momentum Dump Phase Decorrelation',
    'koi_dicco_mra': 'Difference Image Centroid RA Offset',
    'koi_dicco_msky': 'Difference Image Centroid Sky Offset',
    'koi_dikco_mra': 'Difference Image KIC RA Offset',
    'koi_dikco_msky': 'Difference Image KIC Sky Offset'
}

CLASS_LABELS = {
    0: "False Positive",
    1: "Planet Candidate", 
    2: "Confirmed Planet"
}

def feature_engineer(X):
    """
    Feature engineering function - placeholder for the actual implementation
    You should replace this with your actual feature engineering logic
    """
    # This is a placeholder - implement your actual feature engineering here
    X_engineered = X.copy()
    
    # Example feature engineering (replace with your actual logic):
    # X_engineered['period_log'] = np.log1p(X_engineered['koi_period'])
    # X_engineered['temp_ratio'] = X_engineered['koi_teq'] / X_engineered['koi_steff']
    
    return X_engineered

@st.cache_data
def load_models():
    """
    Load pre-trained models
    Replace the paths with your actual model file paths
    """
    models = {}
    model_files = {
        'XGBoost': 'xgb_pipeline.joblib',
        'CatBoost': 'cat_pipeline.joblib', 
        'LightGBM': 'light_pipeline.joblib',
        'Voting Ensemble': 'voting_pipeline.joblib'
    }
    
    for name, filepath in model_files.items():
        if os.path.exists(filepath):
            try:
                models[name] = joblib.load(filepath)
            except Exception as e:
                st.warning(f"Could not load {name} model: {e}")
                # Create a dummy model for demo purposes
                models[name] = None
        else:
            st.warning(f"Model file {filepath} not found. Using demo mode.")
            models[name] = None
    
    return models

def create_demo_prediction(input_data, model_name):
    """
    Create demo predictions when actual models aren't available
    """
    # Simple rule-based demo prediction
    koi_score = input_data.get('koi_score', 0.5)
    model_snr = input_data.get('koi_model_snr', 100)
    
    if koi_score > 0.8 and model_snr > 500:
        pred_class = 2  # Confirmed Planet
        probabilities = [0.1, 0.2, 0.7]
    elif koi_score > 0.5 and model_snr > 200:
        pred_class = 1  # Planet Candidate
        probabilities = [0.2, 0.6, 0.2]
    else:
        pred_class = 0  # False Positive
        probabilities = [0.7, 0.2, 0.1]
    
    return pred_class, probabilities

def make_prediction(models, input_data, selected_models):
    """
    Make predictions using selected models
    """
    results = {}
    
    # Convert input to DataFrame
    input_df = pd.DataFrame([input_data])
    
    for model_name in selected_models:
        model = models.get(model_name)
        
        if model is not None:
            try:
                pred_class = model.predict(input_df)[0]
                pred_proba = model.predict_proba(input_df)[0]
                results[model_name] = {
                    'prediction': pred_class,
                    'probabilities': pred_proba,
                    'confidence': max(pred_proba)
                }
            except Exception as e:
                st.error(f"Error making prediction with {model_name}: {e}")
                pred_class, pred_proba = create_demo_prediction(input_data, model_name)
                results[model_name] = {
                    'prediction': pred_class,
                    'probabilities': pred_proba,
                    'confidence': max(pred_proba)
                }
        else:
            # Demo mode
            pred_class, pred_proba = create_demo_prediction(input_data, model_name)
            results[model_name] = {
                'prediction': pred_class,
                'probabilities': pred_proba,
                'confidence': max(pred_proba)
            }
    
    return results

def get_feature_input_widget(feature_name, col):
    """
    Create appropriate input widget for each feature
    """
    stats = FEATURE_STATS[feature_name]
    description = FEATURE_DESCRIPTIONS.get(feature_name, feature_name)
    
    with col:
        # Use the mean as default value
        default_val = float(stats['mean'])
        min_val = float(stats['min'])
        max_val = float(stats['max'])
        
        # Special handling for features with very large ranges
        if max_val > 10000:
            value = st.number_input(
                f"{feature_name}",
                min_value=min_val,
                max_value=max_val,
                value=default_val,
                help=description,
                format="%.2f"
            )
        else:
            value = st.number_input(
                f"{feature_name}",
                min_value=min_val,
                max_value=max_val,
                value=default_val,
                step=(max_val - min_val) / 100,
                help=description,
                format="%.6f"
            )
        
        # Show statistics
        st.caption(f"Range: [{min_val:.3f}, {max_val:.3f}]")
        st.caption(f"Mean: {stats['mean']:.3f} ± {stats['std']:.3f}")
        
        return value

def display_prediction_results(results):
    """
    Display prediction results in a formatted way
    """
    if not results:
        st.warning("No predictions available")
        return
    
    st.subheader("🔮 Prediction Results")
    
    # Create columns for each model
    cols = st.columns(len(results))
    
    for i, (model_name, result) in enumerate(results.items()):
        with cols[i]:
            st.markdown(f"**{model_name}**")
            
            pred_class = result['prediction']
            confidence = result['confidence']
            probabilities = result['probabilities']
            
            # Display main prediction
            class_name = CLASS_LABELS[pred_class]
            
            # Color coding based on prediction
            if pred_class == 2:  # Confirmed Planet
                st.success(f"🪐 {class_name}")
            elif pred_class == 1:  # Planet Candidate
                st.warning(f"🔍 {class_name}")
            else:  # False Positive
                st.error(f"❌ {class_name}")
            
            # Show confidence
            st.metric("Confidence", f"{confidence:.3f}")
            
            # Show probabilities
            st.caption("Class Probabilities:")
            for j, (class_id, prob) in enumerate(zip(CLASS_LABELS.keys(), probabilities)):
                st.caption(f"{CLASS_LABELS[class_id]}: {prob:.3f}")

def create_feature_statistics_table():
    """
    Create a table showing feature statistics
    """
    stats_data = []
    for feature, stats in FEATURE_STATS.items():
        stats_data.append({
            'Feature': feature,
            'Description': FEATURE_DESCRIPTIONS.get(feature, ''),
            'Mean': f"{stats['mean']:.4f}",
            'Std Dev': f"{stats['std']:.4f}",
            'Min': f"{stats['min']:.4f}",
            'Max': f"{stats['max']:.4f}"
        })
    
    return pd.DataFrame(stats_data)