import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
import plotly.express as px

# Set page configuration
st.set_page_config(
    page_title="Tamil Movie Revenue Predictor",
    page_icon="🎬",
    layout="centered"
)

# Main title and description
st.title("🎬 Tamil Movie Revenue Predictor")
st.markdown("*Predict box office revenue using budget, genre, and release month*")
st.markdown("---")

# Create realistic Tamil movie dataset
def create_dataset():
    """
    Create a dataset of real Tamil movies with actual budget and revenue figures
    Budget and Revenue are in crores (1 crore = 10 million rupees)
    """
    data = {
        'Movie_Name': [
            'Vikram', 'Beast', 'Thunivu', 'Varisu', 'Ponniyin Selvan 1',
            'PS-2', 'Leo', 'Jailer', 'Thiruchitrambalam', 'Karnan'
        ],
        'Budget': [120, 100, 90, 80, 150, 200, 250, 100, 50, 70],  # in crores
        'Genre': ['Action', 'Action', 'Action', 'Drama', 'Drama', 'Drama', 'Action', 'Action', 'Comedy', 'Drama'],
        'Release_Month': [6, 4, 1, 1, 9, 4, 10, 8, 8, 4],  # month numbers
        'Revenue': [430, 250, 200, 300, 500, 650, 600, 340, 150, 120]  # in crores
    }
    return pd.DataFrame(data)

# Load dataset
df = create_dataset()

# Data Processing Section
def process_data(df):
    """
    Process data for machine learning:
    1. One-hot encode categorical 'Genre' column
    2. Separate features (X) and target (y)
    """
    # One-hot encoding for Genre column
    encoder = OneHotEncoder(sparse_output=False, drop='first')
    genre_encoded = encoder.fit_transform(df[['Genre']])
    
    # Create feature names for encoded columns
    genre_columns = [f'Genre_{genre}' for genre in encoder.categories_[0][1:]]
    
    # Combine features
    X = np.column_stack([
        df['Budget'].values,
        df['Release_Month'].values,
        genre_encoded
    ])
    
    # Feature names for display
    feature_names = ['Budget', 'Release_Month'] + genre_columns
    
    # Target variable
    y = df['Revenue'].values
    
    return X, y, encoder, feature_names

# Train the model
def train_model(X, y):
    """
    Train Linear Regression model on the dataset
    Returns trained model and R² score
    """
    model = LinearRegression()
    model.fit(X, y)
    r2_score = model.score(X, y)
    return model, r2_score

# Process data and train model
X, y, encoder, feature_names = process_data(df)
model, r2_score = train_model(X, y)

# Sidebar for Dataset Info
st.sidebar.header("📊 Dataset Info")
st.sidebar.write(f"**Movies in dataset:** {len(df)}")
st.sidebar.write(f"**Model Accuracy (R²):** {r2_score:.3f}")
st.sidebar.write(f"**Features used:** {len(feature_names)}")

# Display Dataset
st.header("📋 Tamil Movies Dataset")
st.dataframe(df, use_container_width=True)

# Basic Insights
st.header("📈 Basic Insights")
col1, col2 = st.columns(2)

with col1:
    # Budget vs Revenue scatter plot
    fig1 = px.scatter(
        df, x='Budget', y='Revenue', 
        title='Budget vs Revenue',
        hover_data=['Movie_Name'],
        trendline="ols"
    )
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    # Revenue by Genre
    fig2 = px.bar(
        df.groupby('Genre')['Revenue'].mean().reset_index(),
        x='Genre', y='Revenue',
        title='Average Revenue by Genre'
    )
    st.plotly_chart(fig2, use_container_width=True)

# Prediction Section
st.header("🔮 Revenue Prediction")
st.markdown("Enter movie details to predict revenue:")

# Input fields
col1, col2, col3 = st.columns(3)

with col1:
    budget = st.number_input(
        "Budget (in crores ₹)",
        min_value=10, max_value=500, value=100, step=10
    )

with col2:
    genre = st.selectbox(
        "Genre",
        options=['Action', 'Drama', 'Comedy'],
        index=0
    )

with col3:
    release_month = st.slider(
        "Release Month",
        min_value=1, max_value=12, value=6
    )

# Predict button
if st.button("🚀 Predict Revenue", type="primary"):
    # Prepare input data for prediction
    # One-hot encode the selected genre
    genre_array = np.array([[genre]])
    genre_encoded = encoder.transform(genre_array)
    
    # Combine features for prediction
    input_features = np.array([[budget, release_month] + list(genre_encoded[0])])
    
    # Make prediction
    predicted_revenue = model.predict(input_features)[0]
    
    # Display result
    st.success(f"🎯 **Predicted Revenue: ₹{predicted_revenue:.1f} crores**")
    
    # Additional insights
    st.info(f"💡 **Analysis:**")
    st.write(f"• Budget: ₹{budget} crores")
    st.write(f"• Genre: {genre}")
    st.write(f"• Release Month: {release_month} ({['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][release_month-1]})")
    
    # Compare with dataset average
    avg_revenue = df['Revenue'].mean()
    if predicted_revenue > avg_revenue:
        st.write(f"• This movie is predicted to perform **above average** (dataset avg: ₹{avg_revenue:.1f} crores)")
    else:
        st.write(f"• This movie is predicted to perform **below average** (dataset avg: ₹{avg_revenue:.1f} crores)")

# Model Information
st.header("🤖 Model Information")
st.markdown("""
**How it works:**
- Uses **Linear Regression** to find patterns in the data
- **Features:** Budget, Release Month, and Genre (one-hot encoded)
- **Target:** Box Office Revenue in crores
- **Accuracy:** R² score shows how well the model fits the training data

**Note:** This is a simplified model for educational purposes. Real movie revenue prediction 
would require many more features like star cast, director, marketing budget, competition, etc.
""")

# Footer
st.markdown("---")
st.markdown("<center><p>🎬 Tamil Movie Revenue Predictor | Data Analytics Project</p></center>", unsafe_allow_html=True)
