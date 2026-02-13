import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import VotingClassifier
import joblib
import os

# Global feature statistics
FEATURE_STATS = {
    'koi_score': {
        'type': 'number',
        'mean': 0.4584518332636275,
        'std': 0.44123148353121955,
        'min': 0.0,
        'max': 1.0,
        'description': 'KOI Score - Disposition score from 0 (planet candidate) to 1 (false positive)'
    },
    'koi_period': {
        'type': 'number',
        'mean': 62.26732860817468,
        'std': 126.6168568639902,
        'min': 0.293630085,
        'max': 1693.663623,
        'description': 'Orbital Period (days)'
    },
    'koi_eccen': {
        'type': 'number',
        'mean': 0.0,
        'std': 0.0,
        'min': 0.0,
        'max': 0.0,
        'description': 'Orbital Eccentricity'
    },
    'koi_impact': {
        'type': 'number',
        'mean': 0.6878297783354245,
        'std': 2.9382626684669937,
        'min': 0.0,
        'max': 100.806,
        'description': 'Impact Parameter'
    },
    'koi_duration': {
        'type': 'number',
        'mean': 5.639043539662624,
        'std': 6.533960015986627,
        'min': 0.052,
        'max': 138.54,
        'description': 'Transit Duration (hours)'
    },
    'koi_depth': {
        'type': 'number',
        'mean': 22944.69293182769,
        'std': 81329.60633180614,
        'min': 0.0,
        'max': 1540000.0,
        'description': 'Transit Depth (ppm)'
    },
    'koi_prad': {
        'type': 'number',
        'mean': 91.74992611180816,
        'std': 2887.187566596238,
        'min': 0.08,
        'max': 200346.0,
        'description': 'Planetary Radius (Earth radii)'
    },
    'koi_teq': {
        'type': 'number',
        'mean': 1076.5279520423812,
        'std': 846.8074503744664,
        'min': 92.0,
        'max': 14667.0,
        'description': 'Equilibrium Temperature (K)'
    },
    'koi_max_sngle_ev': {
        'type': 'number',
        'mean': 161.11716896188483,
        'std': 760.3584700731476,
        'min': 2.4174368,
        'max': 22982.162,
        'description': 'Maximum Single Event Statistic'
    },
    'koi_max_mult_ev': {
        'type': 'number',
        'mean': 933.8409393549839,
        'std': 4084.8307318472553,
        'min': 7.1052256,
        'max': 120049.68,
        'description': 'Maximum Multiple Event Statistic'
    },
    'koi_model_snr': {
        'type': 'number',
        'mean': 252.59742088387003,
        'std': 790.8093263109375,
        'min': 0.0,
        'max': 9054.7,
        'description': 'Model Signal-to-Noise Ratio'
    },
    'koi_count': {
        'type': 'number',
        'mean': 1.410149170500488,
        'std': 0.8793140119871554,
        'min': 1.0,
        'max': 7.0,
        'description': 'Number of Planet Candidates in System'
    },
    'koi_num_transits': {
        'type': 'number',
        'mean': 356.68297783354245,
        'std': 522.5582669635414,
        'min': 0.0,
        'max': 2664.0,
        'description': 'Number of Transits'
    },
    'koi_bin_oedp_sig': {
        'type': 'number',
        'mean': 0.41955990520005576,
        'std': 0.4616369604461472,
        'min': -1.0,
        'max': 1.0,
        'description': 'Binary Discrimination Test Statistic'
    },
    'koi_steff': {
        'type': 'number',
        'mean': 5712.019657047261,
        'std': 784.8739137880359,
        'min': 2661.0,
        'max': 15896.0,
        'description': 'Stellar Effective Temperature (K)'
    },
    'koi_slogg': {
        'type': 'number',
        'mean': 4.3171341140387565,
        'std': 0.42347118039809906,
        'min': 0.047,
        'max': 5.283,
        'description': 'Stellar Surface Gravity (log10(cm/s^2))'
    },
    'koi_srad': {
        'type': 'number',
        'mean': 1.7064635438449742,
        'std': 6.290912550056108,
        'min': 0.116,
        'max': 229.908,
        'description': 'Stellar Radius (Solar radii)'
    },
    'koi_smass': {
        'type': 'number',
        'mean': 1.0197575630837863,
        'std': 0.3346207981518798,
        'min': 0.0,
        'max': 3.735,
        'description': 'Stellar Mass (Solar masses)'
    },
    'koi_kepmag': {
        'type': 'number',
        'mean': 14.257916213578698,
        'std': 1.3929874806027713,
        'min': 6.966,
        'max': 20.003,
        'description': 'Kepler Magnitude'
    },
    'koi_fwm_stat_sig': {
        'type': 'number',
        'mean': 0.13631660393140946,
        'std': 0.24347494720257057,
        'min': 0.0,
        'max': 1.0,
        'description': 'Flux Weighted Centroid Statistic Significance'
    },
    'koi_fwm_prao': {
        'type': 'number',
        'mean': 0.00025513655374320384,
        'std': 0.06185536217988318,
        'min': -4.0,
        'max': 1.19,
        'description': 'Flux Weighted Centroid Right Ascension Offset'
    },
    'koi_fwm_pdeco': {
        'type': 'number',
        'mean': -0.0011149393280356894,
        'std': 0.10130647874202707,
        'min': -6.0,
        'max': 5.0,
        'description': 'Flux Weighted Centroid Declination Offset'
    },
    'koi_dicco_mra': {
        'type': 'number',
        'mean': -0.033339188624006685,
        'std': 2.272793239079727,
        'min': -25.1,
        'max': 29.0,
        'description': 'Difference Image Centroid Right Ascension Offset'
    },
    'koi_dicco_msky': {
        'type': 'number',
        'mean': 1.7552152516380872,
        'std': 2.7503355933661315,
        'min': 0.0,
        'max': 42.5,
        'description': 'Difference Image Centroid Sky Offset'
    },
    'koi_dikco_mra': {
        'type': 'number',
        'mean': -0.030579813188345174,
        'std': 2.238788335034144,
        'min': -27.8,
        'max': 30.0,
        'description': 'Difference Image KIC Centroid Right Ascension Offset'
    },
    'koi_dikco_msky': {
        'type': 'number',
        'mean': 1.7060469817370696,
        'std': 2.742066763587043,
        'min': 0.0,
        'max': 42.4,
        'description': 'Difference Image KIC Centroid Sky Offset'
    }
}

# Class labels for exoplanet candidates
CLASS_LABELS = ['CONFIRMED', 'CANDIDATE', 'NOT_CANDIDATE']

# Color scheme for visualizations
COLOR_SCHEME = {
    'CONFIRMED': '#2E8B57',      # Sea Green
    'CANDIDATE': '#4682B4',      # Steel Blue
    'NOT_CANDIDATE': '#DC143C',  # Crimson
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'accent': '#2ca02c'
}

# Feature categories for better organization
FEATURE_CATEGORIES = {
    'Orbital Properties': ['koi_period', 'koi_eccen', 'koi_impact', 'koi_duration', 'koi_depth'],
    'Planetary Properties': ['koi_prad', 'koi_teq'],
    'Detection Statistics': ['koi_max_sngle_ev', 'koi_max_mult_ev', 'koi_model_snr', 'koi_num_transits'],
    'System Properties': ['koi_count'],
    'Stellar Properties': ['koi_steff', 'koi_slogg', 'koi_srad', 'koi_smass', 'koi_kepmag'],
    'Validation Metrics': ['koi_score', 'koi_bin_oedp_sig'],
    'Centroid Analysis': ['koi_fwm_stat_sig', 'koi_fwm_prao', 'koi_fwm_pdeco', 'koi_dicco_mra', 'koi_dicco_msky', 'koi_dikco_mra', 'koi_dikco_msky']
}

# Plot configuration
PLOT_CONFIG = {
    'figure_size': (12, 8),
    'dpi': 100,
    'style': 'whitegrid',
    'context': 'notebook'
}

# Streamlit page configuration
PAGE_CONFIG = {
    'page_title': 'Exoplanet Feature Explorer',
    'page_icon': '🪐',
    'layout': 'wide',
    'initial_sidebar_state': 'expanded'
}

# Pipeline configuration
PIPELINE_CONFIG = {
    'model_directory': 'trained',
    'available_models': {
        'xgb_pipeline': 'XGBoost Pipeline',
        'cat_pipeline': 'CatBoost Pipeline', 
        'light_pipeline': 'LightGBM Pipeline',
        'voting_pipeline': 'Voting Classifier',
        'base_pipeline': 'Base Pipeline (Feature Engineering + Selection)'
    }
}

# Feature engineering function placeholder (would need actual implementation)
def feature_engineer(X):
    """
    Placeholder for feature engineering function.
    In actual implementation, this would contain the feature engineering logic.
    """
    return X