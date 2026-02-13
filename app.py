import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from variables import (
    FEATURE_STATS, CLASS_LABELS, COLOR_SCHEME, 
    FEATURE_CATEGORIES, PAGE_CONFIG
)
from middleware import (
    validate_input_range, normalize_value, generate_feature_distribution_plot,
    create_comparison_plot, create_radar_chart, create_correlation_heatmap,
    create_feature_statistics_table, create_box_plot, calculate_feature_importance_score,
    get_feature_recommendations, load_pipeline, get_available_pipelines,
    make_prediction, create_prediction_visualization, validate_feature_input,
    create_feature_importance_plot
)

# Configure Streamlit page
st.set_page_config(**PAGE_CONFIG)

def main():
    """Main Streamlit application function."""
    
    # Header
    st.title("🪐 Exoplanet Feature Explorer")
    st.markdown("""
    Explore and analyze features of Kepler Objects of Interest (KOI) - potential exoplanet candidates.
    This tool helps you understand the statistical distributions and relationships between various
    astronomical and physical properties of these celestial objects.
    """)
    
    # Sidebar for navigation and controls
    st.sidebar.header("Navigation")
    analysis_type = st.sidebar.selectbox(
        "Choose Analysis Type",
        ["Feature Overview", "Interactive Analysis", "Comparative Analysis", "Statistical Summary", "Model Predictions"]
    )
    
    if analysis_type == "Feature Overview":
        show_feature_overview()
    elif analysis_type == "Interactive Analysis":
        show_interactive_analysis()
    elif analysis_type == "Comparative Analysis":
        show_comparative_analysis()
    elif analysis_type == "Statistical Summary":
        show_statistical_summary()
    elif analysis_type == "Model Predictions":
        show_model_predictions()

def show_feature_overview():
    """Display feature overview and individual feature analysis."""
    st.header("Feature Overview")
    
    # Feature categories
    st.subheader("Feature Categories")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Available Categories")
        for category, features in FEATURE_CATEGORIES.items():
            with st.expander(f"{category} ({len(features)} features)"):
                for feature in features:
                    description = FEATURE_STATS[feature].get('description', 'No description')
                    st.write(f"**{feature}**: {description}")
    
    with col2:
        st.markdown("### Feature Statistics")
        selected_category = st.selectbox(
            "Select a category to explore:",
            list(FEATURE_CATEGORIES.keys())
        )
        
        if selected_category:
            category_features = FEATURE_CATEGORIES[selected_category]
            selected_feature = st.selectbox(
                "Select a feature:",
                category_features
            )
            
            if selected_feature:
                show_single_feature_analysis(selected_feature)

def show_single_feature_analysis(feature):
    """Show detailed analysis for a single feature."""
    stats = FEATURE_STATS[feature]
    
    # Feature statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Mean", f"{stats['mean']:.4f}")
    with col2:
        st.metric("Std Dev", f"{stats['std']:.4f}")
    with col3:
        st.metric("Min", f"{stats['min']:.4f}")
    with col4:
        st.metric("Max", f"{stats['max']:.4f}")
    
    # Description
    if 'description' in stats:
        st.info(f"**Description**: {stats['description']}")
    
    # Distribution plot
    fig = generate_feature_distribution_plot(feature)
    if fig:
        st.plotly_chart(fig, use_container_width=True)
    
    # Interactive value analysis
    st.subheader("Analyze a Specific Value")
    user_value = st.number_input(
        f"Enter a value for {feature}:",
        min_value=float(stats['min']),
        max_value=float(stats['max']),
        value=float(stats['mean']),
        step=(stats['max'] - stats['min']) / 100
    )
    
    # Validate and analyze the value
    is_valid, message = validate_input_range(feature, user_value)
    if is_valid:
        normalized = normalize_value(feature, user_value)
        importance = calculate_feature_importance_score(feature, user_value)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Input Value", f"{user_value:.4f}")
        with col2:
            st.metric("Z-Score", f"{normalized:.4f}")
        with col3:
            st.metric("Importance Score", f"{importance:.1f}/100")
        
        # Visual indicator
        if abs(normalized) > 2:
            st.warning("This value is more than 2 standard deviations from the mean!")
        elif abs(normalized) > 1:
            st.info("This value is more than 1 standard deviation from the mean.")
        else:
            st.success("This value is within 1 standard deviation of the mean.")
    else:
        st.error(message)

def show_interactive_analysis():
    """Show interactive multi-feature analysis."""
    st.header("Interactive Multi-Feature Analysis")
    
    # Feature selection
    st.subheader("Select Features for Analysis")
    
    # Multi-select with categories
    all_features = list(FEATURE_STATS.keys())
    selected_features = st.multiselect(
        "Choose features to analyze:",
        all_features,
        default=all_features[:5]  # Default to first 5 features
    )
    
    if not selected_features:
        st.warning("Please select at least one feature to continue.")
        return
    
    # Input values for selected features
    st.subheader("Input Feature Values")
    
    feature_values = {}
    cols = st.columns(min(3, len(selected_features)))
    
    for i, feature in enumerate(selected_features):
        stats = FEATURE_STATS[feature]
        with cols[i % 3]:
            value = st.number_input(
                f"{feature}:",
                min_value=float(stats['min']),
                max_value=float(stats['max']),
                value=float(stats['mean']),
                step=(stats['max'] - stats['min']) / 100,
                key=f"input_{feature}"
            )
            feature_values[feature] = value
    
    # Analysis options
    st.subheader("Analysis Options")
    analysis_options = st.multiselect(
        "Choose analysis types:",
        ["Normalized Comparison", "Radar Chart", "Correlation Matrix", "Box Plots"],
        default=["Normalized Comparison"]
    )
    
    # Generate analyses
    if "Normalized Comparison" in analysis_options:
        st.subheader("Normalized Feature Comparison")
        comp_fig = create_comparison_plot(selected_features, list(feature_values.values()))
        if comp_fig:
            st.plotly_chart(comp_fig, use_container_width=True)
    
    if "Radar Chart" in analysis_options and len(selected_features) >= 3:
        st.subheader("Feature Radar Chart")
        radar_fig = create_radar_chart(selected_features, list(feature_values.values()))
        if radar_fig:
            st.plotly_chart(radar_fig, use_container_width=True)
    elif "Radar Chart" in analysis_options:
        st.warning("Radar chart requires at least 3 features.")
    
    if "Correlation Matrix" in analysis_options and len(selected_features) >= 2:
        st.subheader("Feature Correlation Matrix")
        corr_fig = create_correlation_heatmap(selected_features)
        if corr_fig:
            st.plotly_chart(corr_fig, use_container_width=True)
    elif "Correlation Matrix" in analysis_options:
        st.warning("Correlation matrix requires at least 2 features.")
    
    if "Box Plots" in analysis_options:
        st.subheader("Feature Distribution by Class")
        st.info("Showing simulated class distributions based on feature statistics")
        box_fig = create_box_plot(selected_features, simulated_classes=True)
        if box_fig:
            st.plotly_chart(box_fig, use_container_width=True)
    
    # Feature recommendations
    if len(selected_features) < len(all_features):
        st.subheader("Feature Recommendations")
        recommendations = get_feature_recommendations(selected_features)
        if recommendations:
            st.markdown("**You might also be interested in:**")
            for feature, reason in recommendations:
                st.markdown(f"- **{feature}**: {reason}")

def show_comparative_analysis():
    """Show comparative analysis between different scenarios."""
    st.header("Comparative Analysis")
    
    st.markdown("""
    Compare different sets of feature values to understand how they might relate to 
    different exoplanet classifications.
    """)
    
    # Select features for comparison
    all_features = list(FEATURE_STATS.keys())
    comparison_features = st.multiselect(
        "Select features for comparison:",
        all_features,
        default=all_features[:4]
    )
    
    if len(comparison_features) < 2:
        st.warning("Please select at least 2 features for comparison.")
        return
    
    # Create scenarios
    st.subheader("Define Scenarios")
    
    col1, col2 = st.columns(2)
    
    scenarios = {}
    
    with col1:
        st.markdown("**Scenario A**")
        scenarios['A'] = {}
        for feature in comparison_features:
            stats = FEATURE_STATS[feature]
            value = st.number_input(
                f"{feature} (A):",
                min_value=float(stats['min']),
                max_value=float(stats['max']),
                value=float(stats['mean'] * 0.8),
                key=f"scenario_A_{feature}"
            )
            scenarios['A'][feature] = value
    
    with col2:
        st.markdown("**Scenario B**")
        scenarios['B'] = {}
        for feature in comparison_features:
            stats = FEATURE_STATS[feature]
            value = st.number_input(
                f"{feature} (B):",
                min_value=float(stats['min']),
                max_value=float(stats['max']),
                value=float(stats['mean'] * 1.2),
                key=f"scenario_B_{feature}"
            )
            scenarios['B'][feature] = value
    
    # Comparison visualizations
    st.subheader("Scenario Comparison")
    
    # Side-by-side radar charts
    if len(comparison_features) >= 3:
        col1, col2 = st.columns(2)
        
        with col1:
            radar_a = create_radar_chart(comparison_features, list(scenarios['A'].values()))
            if radar_a:
                radar_a.update_layout(title="Scenario A - Radar Chart")
                st.plotly_chart(radar_a, use_container_width=True)
        
        with col2:
            radar_b = create_radar_chart(comparison_features, list(scenarios['B'].values()))
            if radar_b:
                radar_b.update_layout(title="Scenario B - Radar Chart")
                st.plotly_chart(radar_b, use_container_width=True)
    
    # Combined comparison chart
    comparison_data = []
    for scenario, values in scenarios.items():
        for feature, value in values.items():
            normalized = normalize_value(feature, value)
            comparison_data.append({
                'Scenario': f"Scenario {scenario}",
                'Feature': feature,
                'Value': value,
                'Normalized': normalized
            })
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # Normalized comparison
    fig = px.bar(
        df_comparison, 
        x='Feature', 
        y='Normalized', 
        color='Scenario',
        barmode='group',
        title="Normalized Feature Comparison Between Scenarios"
    )
    fig.update_xaxis(tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)
    
    # Difference analysis
    st.subheader("Scenario Differences")
    diff_data = []
    for feature in comparison_features:
        diff = scenarios['B'][feature] - scenarios['A'][feature]
        pct_diff = (diff / scenarios['A'][feature]) * 100 if scenarios['A'][feature] != 0 else 0
        diff_data.append({
            'Feature': feature,
            'Absolute Difference': diff,
            'Percentage Difference': pct_diff
        })
    
    df_diff = pd.DataFrame(diff_data)
    st.dataframe(df_diff, use_container_width=True)

def show_statistical_summary():
    """Show comprehensive statistical summary."""
    st.header("Statistical Summary")
    
    # Overall statistics
    st.subheader("Dataset Overview")
    
    total_features = len(FEATURE_STATS)
    st.metric("Total Features", total_features)
    
    # Feature statistics table
    st.subheader("Complete Feature Statistics")
    
    # Filter options
    category_filter = st.selectbox(
        "Filter by category:",
        ["All Categories"] + list(FEATURE_CATEGORIES.keys())
    )
    
    if category_filter == "All Categories":
        features_to_show = list(FEATURE_STATS.keys())
    else:
        features_to_show = FEATURE_CATEGORIES[category_filter]
    
    stats_df = create_feature_statistics_table(features_to_show)
    st.dataframe(stats_df, use_container_width=True)
    
    # Summary statistics
    st.subheader("Summary Statistics")
    
    # Calculate some interesting summary stats
    means = [FEATURE_STATS[f]['mean'] for f in features_to_show]
    stds = [FEATURE_STATS[f]['std'] for f in features_to_show]
    ranges = [FEATURE_STATS[f]['max'] - FEATURE_STATS[f]['min'] for f in features_to_show]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Avg Mean", f"{np.mean(means):.4f}")
        st.metric("Avg Std Dev", f"{np.mean(stds):.4f}")
    
    with col2:
        st.metric("Max Range", f"{max(ranges):.4f}")
        st.metric("Min Range", f"{min(ranges):.4f}")
    
    with col3:
        zero_std_features = sum(1 for std in stds if std == 0)
        st.metric("Constant Features", zero_std_features)
        st.metric("Variable Features", len(stds) - zero_std_features)
    
    # Feature range visualization
    st.subheader("Feature Ranges Visualization")
    
    range_data = []
    for feature in features_to_show:
        stats = FEATURE_STATS[feature]
        range_data.append({
            'Feature': feature,
            'Min': stats['min'],
            'Max': stats['max'],
            'Range': stats['max'] - stats['min']
        })
    
    df_ranges = pd.DataFrame(range_data)
    
    fig = px.bar(
        df_ranges,
        x='Feature',
        y='Range',
        title="Feature Value Ranges",
        hover_data=['Min', 'Max']
    )
    fig.update_xaxis(tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

def show_model_predictions():
    """Show model prediction interface."""
    st.header("🤖 Model Predictions")
    
    st.markdown("""
    Use trained machine learning pipelines to predict exoplanet classifications based on input features.
    The models can classify candidates as CONFIRMED, CANDIDATE, or NOT_CANDIDATE.
    """)
    
    # Check available pipelines
    available_pipelines = get_available_pipelines()
    
    if not available_pipelines:
        st.error("No trained pipelines found in the 'trained' directory. Please ensure .pkl files are present.")
        st.info("Expected pipeline files: xgb_pipeline.pkl, cat_pipeline.pkl, light_pipeline.pkl, voting_pipeline.pkl, base_pipeline.pkl")
        return
    
    # Pipeline selection
    st.subheader("Select Model Pipeline")
    
    from variables import PIPELINE_CONFIG
    
    # Filter available pipelines to show only those that exist
    available_model_options = {k: v for k, v in PIPELINE_CONFIG['available_models'].items() 
                              if k in available_pipelines}
    
    if not available_model_options:
        st.warning("No recognized pipeline files found. Available files: " + ", ".join(available_pipelines))
        selected_pipeline_name = st.selectbox("Select pipeline:", available_pipelines)
        selected_pipeline_display = selected_pipeline_name
    else:
        selected_pipeline_name = st.selectbox(
            "Choose a trained pipeline:",
            list(available_model_options.keys()),
            format_func=lambda x: available_model_options[x]
        )
        selected_pipeline_display = available_model_options[selected_pipeline_name]
    
    # Load selected pipeline
    with st.spinner(f"Loading {selected_pipeline_display}..."):
        pipeline, load_message = load_pipeline(selected_pipeline_name)
    
    if pipeline is None:
        st.error(load_message)
        return
    else:
        st.success(load_message)
    
    # Feature input section
    st.subheader("Input Feature Values")
    
    # Option to use preset scenarios or custom input
    input_method = st.radio(
        "Choose input method:",
        ["Custom Input", "Preset Scenarios"]
    )
    
    feature_values = {}
    
    if input_method == "Custom Input":
        # Create input fields for all features
        st.markdown("Enter values for the exoplanet features:")
        
        # Organize inputs in columns
        all_features = list(FEATURE_STATS.keys())
        n_cols = 3
        cols = st.columns(n_cols)
        
        for i, feature in enumerate(all_features):
            stats = FEATURE_STATS[feature]
            with cols[i % n_cols]:
                value = st.number_input(
                    f"{feature}:",
                    min_value=float(stats['min']),
                    max_value=float(stats['max']),
                    value=float(stats['mean']),
                    step=(stats['max'] - stats['min']) / 100,
                    key=f"pred_input_{feature}",
                    help=stats.get('description', 'No description available')
                )
                feature_values[feature] = value
    
    else:  # Preset Scenarios
        st.markdown("Choose from preset scenarios based on typical exoplanet characteristics:")
        
        scenario = st.selectbox(
            "Select scenario:",
            ["Earth-like Planet", "Hot Jupiter", "Super Earth", "Neptune-like", "Custom Scenario"]
        )
        
        # Define preset scenarios
        scenarios = {
            "Earth-like Planet": {
                'koi_period': 365.0,
                'koi_prad': 1.0,
                'koi_teq': 288.0,
                'koi_duration': 6.0,
                'koi_depth': 84.0,  # Earth-like transit depth
                'koi_impact': 0.5,
                'koi_steff': 5778.0,  # Sun-like star
                'koi_srad': 1.0,
                'koi_smass': 1.0
            },
            "Hot Jupiter": {
                'koi_period': 3.0,
                'koi_prad': 11.0,
                'koi_teq': 1500.0,
                'koi_duration': 3.0,
                'koi_depth': 10000.0,
                'koi_impact': 0.3,
                'koi_steff': 6000.0,
                'koi_srad': 1.2,
                'koi_smass': 1.1
            },
            "Super Earth": {
                'koi_period': 20.0,
                'koi_prad': 1.8,
                'koi_teq': 400.0,
                'koi_duration': 4.0,
                'koi_depth': 300.0,
                'koi_impact': 0.4,
                'koi_steff': 5500.0,
                'koi_srad': 0.9,
                'koi_smass': 0.8
            },
            "Neptune-like": {
                'koi_period': 50.0,
                'koi_prad': 4.0,
                'koi_teq': 200.0,
                'koi_duration': 8.0,
                'koi_depth': 2000.0,
                'koi_impact': 0.6,
                'koi_steff': 5200.0,
                'koi_srad': 0.8,
                'koi_smass': 0.7
            }
        }
        
        if scenario != "Custom Scenario":
            # Use preset values and fill in defaults for missing features
            preset_values = scenarios[scenario]
            
            for feature in FEATURE_STATS.keys():
                if feature in preset_values:
                    feature_values[feature] = preset_values[feature]
                else:
                    # Use mean value for features not in preset
                    feature_values[feature] = FEATURE_STATS[feature]['mean']
            
            # Show the preset values
            st.markdown(f"**{scenario} characteristics:**")
            preset_df = pd.DataFrame([
                {'Feature': k, 'Value': v, 'Description': FEATURE_STATS[k].get('description', '')}
                for k, v in preset_values.items()
            ])
            st.dataframe(preset_df, use_container_width=True)
        
        else:
            # Custom scenario - show input fields
            st.markdown("Create your own scenario:")
            all_features = list(FEATURE_STATS.keys())
            n_cols = 3
            cols = st.columns(n_cols)
            
            for i, feature in enumerate(all_features):
                stats = FEATURE_STATS[feature]
                with cols[i % n_cols]:
                    value = st.number_input(
                        f"{feature}:",
                        min_value=float(stats['min']),
                        max_value=float(stats['max']),
                        value=float(stats['mean']),
                        step=(stats['max'] - stats['min']) / 100,
                        key=f"custom_pred_input_{feature}",
                        help=stats.get('description', 'No description available')
                    )
                    feature_values[feature] = value
    
    # Prediction section
    st.subheader("Make Prediction")
    
    if st.button("🔮 Predict Classification", type="primary"):
        # Validate input
        is_valid, error_message = validate_feature_input(feature_values)
        
        if not is_valid:
            st.error(f"Input validation failed: {error_message}")
            return
        
        # Make prediction
        with st.spinner("Making prediction..."):
            prediction, probabilities, pred_message = make_prediction(pipeline, feature_values)
        
        if prediction is None:
            st.error(pred_message)
        else:
            st.success(pred_message)
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Prediction Result")
                
                # Map numeric prediction to class label if needed
                if isinstance(prediction, (int, np.integer)):
                    predicted_class = CLASS_LABELS[prediction]
                else:
                    predicted_class = prediction
                
                # Color-code the prediction
                color = COLOR_SCHEME.get(predicted_class, COLOR_SCHEME['primary'])
                st.markdown(f"### Predicted Class: <span style='color: {color}'>{predicted_class}</span>", 
                           unsafe_allow_html=True)
                
                # Show confidence if available
                if probabilities:
                    max_prob = max(probabilities.values())
                    st.metric("Confidence", f"{max_prob:.1%}")
            
            with col2:
                if probabilities:
                    st.subheader("Class Probabilities")
                    prob_fig = create_prediction_visualization(probabilities)
                    if prob_fig:
                        st.plotly_chart(prob_fig, use_container_width=True)
            
            # Feature importance (if available)
            st.subheader("Model Insights")
            
            importance_fig = create_feature_importance_plot(pipeline, list(feature_values.keys()))
            if importance_fig:
                st.plotly_chart(importance_fig, use_container_width=True)
            else:
                st.info("Feature importance not available for this pipeline type.")
            
            # Show input summary
            with st.expander("Input Summary"):
                input_df = pd.DataFrame([
                    {
                        'Feature': feature,
                        'Input Value': value,
                        'Normalized (Z-score)': normalize_value(feature, value),
                        'Description': FEATURE_STATS[feature].get('description', '')
                    }
                    for feature, value in feature_values.items()
                ])
                st.dataframe(input_df, use_container_width=True)
if __name__ == "__main__":
    main()