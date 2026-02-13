import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st
from variables import FEATURE_STATS, CLASS_LABELS, COLOR_SCHEME, FEATURE_CATEGORIES, PLOT_CONFIG
import joblib
import os
import pandas as pd

def validate_input_range(feature, value):
    """Validate if input value is within acceptable range for a feature."""
    if feature not in FEATURE_STATS:
        return False, f"Feature {feature} not found in statistics"
    
    stats = FEATURE_STATS[feature]
    if value < stats['min'] or value > stats['max']:
        return False, f"Value {value} is outside valid range [{stats['min']}, {stats['max']}]"
    
    return True, "Valid"

def normalize_value(feature, value):
    """Normalize a feature value using z-score normalization."""
    if feature not in FEATURE_STATS:
        return None
    
    stats = FEATURE_STATS[feature]
    if stats['std'] == 0:
        return 0
    
    return (value - stats['mean']) / stats['std']

def generate_feature_distribution_plot(feature):
    """Generate a distribution plot for a specific feature."""
    if feature not in FEATURE_STATS:
        return None
    
    stats = FEATURE_STATS[feature]
    
    # Generate sample data based on statistics (assuming normal distribution)
    np.random.seed(42)
    sample_data = np.random.normal(stats['mean'], stats['std'], 1000)
    sample_data = np.clip(sample_data, stats['min'], stats['max'])
    
    fig = go.Figure()
    
    # Add histogram
    fig.add_trace(go.Histogram(
        x=sample_data,
        nbinsx=50,
        name='Distribution',
        marker_color=COLOR_SCHEME['primary'],
        opacity=0.7
    ))
    
    # Add mean line
    fig.add_vline(
        x=stats['mean'], 
        line_dash="dash", 
        line_color="red",
        annotation_text=f"Mean: {stats['mean']:.3f}"
    )
    
    fig.update_layout(
        title=f"Distribution of {feature}",
        xaxis_title=feature,
        yaxis_title="Frequency",
        showlegend=False
    )
    
    return fig

def create_comparison_plot(features, values):
    """Create a comparison plot showing normalized values for multiple features."""
    if not features or not values:
        return None
    
    normalized_values = []
    for feature, value in zip(features, values):
        norm_val = normalize_value(feature, value)
        if norm_val is not None:
            normalized_values.append(norm_val)
        else:
            normalized_values.append(0)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=features,
        y=normalized_values,
        marker_color=[COLOR_SCHEME['primary'] if val >= 0 else COLOR_SCHEME['secondary'] 
                     for val in normalized_values],
        text=[f'{val:.2f}' for val in normalized_values],
        textposition='auto'
    ))
    
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    
    fig.update_layout(
        title="Normalized Feature Values (Z-scores)",
        xaxis_title="Features",
        yaxis_title="Z-score",
        xaxis_tickangle=-45
    )
    
    return fig

def create_radar_chart(features, values):
    """Create a radar chart for multiple features."""
    if not features or not values or len(features) < 3:
        return None
    
    # Normalize values to 0-1 scale for radar chart
    normalized_values = []
    for feature, value in zip(features, values):
        stats = FEATURE_STATS.get(feature, {})
        if stats:
            min_val, max_val = stats['min'], stats['max']
            if max_val != min_val:
                norm_val = (value - min_val) / (max_val - min_val)
            else:
                norm_val = 0.5
        else:
            norm_val = 0.5
        normalized_values.append(norm_val)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=normalized_values + [normalized_values[0]],  # Close the polygon
        theta=features + [features[0]],
        fill='toself',
        name='Feature Values',
        marker_color=COLOR_SCHEME['primary']
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        title="Feature Radar Chart (Normalized 0-1)",
        showlegend=False
    )
    
    return fig

def create_correlation_heatmap(selected_features):
    """Create a correlation heatmap for selected features."""
    if len(selected_features) < 2:
        return None
    
    # Generate sample correlation data based on feature statistics
    np.random.seed(42)
    n_samples = 1000
    
    # Create sample data
    data = {}
    for feature in selected_features:
        stats = FEATURE_STATS[feature]
        sample = np.random.normal(stats['mean'], stats['std'], n_samples)
        sample = np.clip(sample, stats['min'], stats['max'])
        data[feature] = sample
    
    df = pd.DataFrame(data)
    correlation_matrix = df.corr()
    
    fig = px.imshow(
        correlation_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale='RdYlBu_r',
        title="Feature Correlation Matrix"
    )
    
    return fig

def create_feature_statistics_table(selected_features):
    """Create a statistics table for selected features."""
    stats_data = []
    
    for feature in selected_features:
        if feature in FEATURE_STATS:
            stats = FEATURE_STATS[feature]
            stats_data.append({
                'Feature': feature,
                'Mean': f"{stats['mean']:.4f}",
                'Std Dev': f"{stats['std']:.4f}",
                'Min': f"{stats['min']:.4f}",
                'Max': f"{stats['max']:.4f}",
                'Description': stats.get('description', 'No description available')
            })
    
    return pd.DataFrame(stats_data)

def create_box_plot(selected_features, simulated_classes=True):
    """Create box plots for selected features, optionally with simulated class data."""
    if not selected_features:
        return None
    
    # Generate simulated data for each class
    np.random.seed(42)
    n_samples_per_class = 200
    
    plot_data = []
    
    for feature in selected_features:
        stats = FEATURE_STATS[feature]
        
        if simulated_classes:
            for class_label in CLASS_LABELS:
                # Add some variation between classes
                if class_label == 'CONFIRMED':
                    data = np.random.normal(stats['mean'] * 1.1, stats['std'] * 0.9, n_samples_per_class)
                elif class_label == 'CANDIDATE':
                    data = np.random.normal(stats['mean'], stats['std'], n_samples_per_class)
                else:  # NOT_CANDIDATE
                    data = np.random.normal(stats['mean'] * 0.9, stats['std'] * 1.1, n_samples_per_class)
                
                data = np.clip(data, stats['min'], stats['max'])
                
                for value in data:
                    plot_data.append({
                        'Feature': feature,
                        'Value': value,
                        'Class': class_label
                    })
        else:
            data = np.random.normal(stats['mean'], stats['std'], n_samples_per_class * 3)
            data = np.clip(data, stats['min'], stats['max'])
            
            for value in data:
                plot_data.append({
                    'Feature': feature,
                    'Value': value,
                    'Class': 'All Data'
                })
    
    df = pd.DataFrame(plot_data)
    
    if simulated_classes:
        fig = px.box(
            df, 
            x='Feature', 
            y='Value', 
            color='Class',
            color_discrete_map=COLOR_SCHEME,
            title="Feature Distributions by Class (Simulated Data)"
        )
    else:
        fig = px.box(
            df, 
            x='Feature', 
            y='Value',
            title="Feature Distributions"
        )
    
    fig.update_xaxis(tickangle=-45)
    
    return fig

def calculate_feature_importance_score(feature, value):
    """Calculate a simple importance score based on how far the value is from the mean."""
    if feature not in FEATURE_STATS:
        return 0
    
    stats = FEATURE_STATS[feature]
    if stats['std'] == 0:
        return 0
    
    # Z-score based importance (higher absolute z-score = more important)
    z_score = abs((value - stats['mean']) / stats['std'])
    
    # Normalize to 0-100 scale (cap at 3 standard deviations)
    importance = min(z_score / 3.0 * 100, 100)
    
    return importance

def get_feature_recommendations(current_features):
    """Recommend additional features based on current selection."""
    recommendations = []
    
    # Find categories with selected features
    selected_categories = set()
    for feature in current_features:
        for category, features in FEATURE_CATEGORIES.items():
            if feature in features:
                selected_categories.add(category)
    
    # Recommend features from the same categories
    for category in selected_categories:
        for feature in FEATURE_CATEGORIES[category]:
            if feature not in current_features:
                recommendations.append((feature, f"Related to {category}"))
    
    # Recommend features from underrepresented categories
    for category, features in FEATURE_CATEGORIES.items():
        if category not in selected_categories:
            recommendations.append((features[0], f"From {category} category"))
    
    return recommendations[:5]  # Return top 5 recommendations

def load_pipeline(pipeline_name):
    """Load a trained pipeline from the trained directory."""
    try:
        pipeline_path = os.path.join('trained', f'{pipeline_name}.pkl')
        if os.path.exists(pipeline_path):
            pipeline = joblib.load(pipeline_path)
            return pipeline, f"Successfully loaded {pipeline_name}"
        else:
            return None, f"Pipeline file {pipeline_path} not found"
    except Exception as e:
        return None, f"Error loading pipeline: {str(e)}"

def get_available_pipelines():
    """Get list of available trained pipelines."""
    trained_dir = 'trained'
    available_pipelines = []
    
    if os.path.exists(trained_dir):
        for file in os.listdir(trained_dir):
            if file.endswith('.pkl'):
                pipeline_name = file.replace('.pkl', '')
                available_pipelines.append(pipeline_name)
    
    return available_pipelines

def make_prediction(pipeline, feature_values):
    """Make prediction using loaded pipeline."""
    try:
        # Convert feature values to DataFrame with proper column names
        feature_names = list(feature_values.keys())
        values = list(feature_values.values())
        
        # Create DataFrame with single row
        X = pd.DataFrame([values], columns=feature_names)
        
        # Make prediction
        prediction = pipeline.predict(X)[0]
        
        # Get prediction probabilities if available
        if hasattr(pipeline, 'predict_proba'):
            probabilities = pipeline.predict_proba(X)[0]
            prob_dict = {CLASS_LABELS[i]: prob for i, prob in enumerate(probabilities)}
        else:
            prob_dict = None
        
        return prediction, prob_dict, "Prediction successful"
    
    except Exception as e:
        return None, None, f"Error making prediction: {str(e)}"

def create_prediction_visualization(probabilities):
    """Create visualization for prediction probabilities."""
    if not probabilities:
        return None
    
    classes = list(probabilities.keys())
    probs = list(probabilities.values())
    
    fig = go.Figure()
    
    # Create bar chart with custom colors
    colors = [COLOR_SCHEME.get(cls, COLOR_SCHEME['primary']) for cls in classes]
    
    fig.add_trace(go.Bar(
        x=classes,
        y=probs,
        marker_color=colors,
        text=[f'{prob:.3f}' for prob in probs],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Prediction Probabilities",
        xaxis_title="Classification",
        yaxis_title="Probability",
        yaxis=dict(range=[0, 1])
    )
    
    return fig

def validate_feature_input(feature_dict):
    """Validate that all required features are present and within valid ranges."""
    missing_features = []
    invalid_ranges = []
    
    for feature, value in feature_dict.items():
        if feature not in FEATURE_STATS:
            missing_features.append(feature)
            continue
            
        stats = FEATURE_STATS[feature]
        if value < stats['min'] or value > stats['max']:
            invalid_ranges.append(f"{feature}: {value} not in [{stats['min']}, {stats['max']}]")
    
    is_valid = len(missing_features) == 0 and len(invalid_ranges) == 0
    error_message = ""
    
    if missing_features:
        error_message += f"Missing features: {', '.join(missing_features)}. "
    if invalid_ranges:
        error_message += f"Invalid ranges: {'; '.join(invalid_ranges)}"
    
    return is_valid, error_message

def create_feature_importance_plot(pipeline, feature_names):
    """Create feature importance plot if the pipeline supports it."""
    try:
        # Try to get feature importance from the classifier
        if hasattr(pipeline, 'named_steps') and 'clf' in pipeline.named_steps:
            classifier = pipeline.named_steps['clf']
            
            if hasattr(classifier, 'feature_importances_'):
                importances = classifier.feature_importances_
                
                # Get the feature names after preprocessing
                if hasattr(pipeline, 'named_steps') and 'feat_sel' in pipeline.named_steps:
                    # If feature selection was applied, we need to map back to original features
                    # This is a simplified approach - in practice, you'd need the actual selected features
                    n_features = len(importances)
                    display_names = feature_names[:n_features] if len(feature_names) >= n_features else feature_names
                else:
                    display_names = feature_names
                
                # Create importance plot
                fig = go.Figure()
                
                fig.add_trace(go.Bar(
                    x=display_names,
                    y=importances,
                    marker_color=COLOR_SCHEME['primary']
                ))
                
                fig.update_layout(
                    title="Feature Importance",
                    xaxis_title="Features",
                    yaxis_title="Importance",
                    xaxis_tickangle=-45
                )
                
                return fig
    
    except Exception as e:
        st.warning(f"Could not generate feature importance plot: {str(e)}")
    
    return None