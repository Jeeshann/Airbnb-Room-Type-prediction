import streamlit as st

# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="NYC Airbnb Room Type Classification",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================================
# LOAD CSS
# ======================================================

import os

def local_css(file_name):
    css_path = os.path.join(os.path.dirname(__file__), file_name)

    with open(css_path, "r") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

local_css("styles.css")



# ======================================================
# SIDEBAR
# ======================================================

with st.sidebar:

    #st.image("assets/logo.png", width=200)

    st.title("NYC Airbnb")

    st.markdown("---")

    st.markdown("""
### 📌 Project

Predict Airbnb Room Type using
Machine Learning.

---

### 🎯 Target

Room Type

• Entire home/apt

• Private room

• Shared room

---

### 🤖 Algorithm

✔ Random Forest Classifier

✔ Pipeline

✔ RandomizedSearchCV

---

### 📚 Libraries

• Python

• Pandas

• NumPy

• Scikit-Learn

• Streamlit

• Plotly
""")

# ======================================================
# HERO
# ======================================================

st.markdown("""
<div class="hero">

<h1>
🏠 NYC Airbnb Room Type Classification
</h1>

<h4>
Predict the Room Type of an Airbnb Listing using Machine Learning
</h4>

</div>
""", unsafe_allow_html=True)

# ======================================================
# METRICS
# ======================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric("Problem", "Classification")
c2.metric("Classes", "3")
c3.metric("Model", "Random Forest")
c4.metric("Deployment", "Streamlit")

st.divider()

# ======================================================
# ABOUT
# ======================================================

st.header("📖 About Project")

st.write("""
This project predicts the type of Airbnb room
based on listing information such as location,
price, reviews, minimum nights, and availability.

The application helps classify whether a listing
is:

• Entire home/apt

• Private room

• Shared room

using a trained Machine Learning model.
""")

st.divider()

# ======================================================
# DATASET
# ======================================================

st.header("📊 Dataset Features")

features = [

"neighbourhood_group",

"neighbourhood",

"latitude",

"longitude",

"price",

"minimum_nights",

"number_of_reviews",

"reviews_per_month",

"calculated_host_listings_count",

"availability_365"

]

left, right = st.columns(2)

for i, feature in enumerate(features):

    if i < 5:
        left.success(feature)
    else:
        right.success(feature)

st.divider()

# ======================================================
# TARGET
# ======================================================

st.header("🎯 Target Classes")

a, b, c = st.columns(3)

with a:
    st.success("🏠 Entire home/apt")

with b:
    st.info("🛏 Private room")

with c:
    st.warning("👥 Shared room")

st.divider()

# ======================================================
# WORKFLOW
# ======================================================

st.header("⚙ Machine Learning Workflow")

workflow = [

"Data Collection",

"Data Cleaning",

"Exploratory Data Analysis",

"Feature Engineering",

"Encoding",

"Train Test Split",

"Pipeline",

"Random Forest",

"RandomizedSearchCV",

"Model Evaluation",

"Deployment"

]

for step in workflow:
    st.write("✅", step)

st.divider()

# ======================================================
# BUSINESS USE CASE
# ======================================================

st.header("💼 Business Value")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric("Prediction", "Instant")

    st.write("""
Classifies the room type
from listing information.
""")

with col2:

    st.metric("Real Estate", "Useful")

    st.write("""
Useful for property analysis
and recommendation systems.
""")

with col3:

    st.metric("Deployment", "Production")

    st.write("""
Ready for deployment
using Streamlit.
""")

st.divider()

# ======================================================
# PAGES
# ======================================================

st.header("📂 Application Pages")

st.info("""
🏠 Prediction

📊 Insights

🤖 Model

👨‍💻 About
""")

st.divider()

# ======================================================
# FOOTER
# ======================================================

st.markdown("""
---
<center>

Made with ❤️ using Python • Scikit-Learn • Streamlit

</center>
""", unsafe_allow_html=True)
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Room Type Prediction",
    page_icon="🏠",
    layout="wide"
)

# ==========================================
# LOAD CSS
# ==========================================

import os

def local_css(file_name):
    css_path = os.path.join(os.path.dirname(__file__), file_name)

    with open(css_path, "r") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

local_css("styles.css")



# ==========================================
# LOAD MODEL
# ==========================================

from pathlib import Path
import joblib

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "Model_nyc.pkl"
    return joblib.load(model_path)

model = load_model()

# ==========================================
# TITLE
# ==========================================

st.title("🏠 Airbnb Room Type Prediction")

st.write(
    "Enter the property details below to predict the room type."
)

# ==========================================
# INPUT FORM
# ==========================================

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        neighbourhood_group = st.selectbox(
            "Neighbourhood Group",
            [
                "Manhattan",
                "Brooklyn",
                "Queens",
                "Bronx",
                "Staten Island"
            ]
        )

        neighbourhood = st.text_input(
            "Neighbourhood",
            "Harlem"
        )

        latitude = st.number_input(
            "Latitude",
            value=40.7128,
            format="%.6f"
        )

        longitude = st.number_input(
            "Longitude",
            value=-74.0060,
            format="%.6f"
        )

        price = st.number_input(
            "Price ($)",
            min_value=0.0,
            value=150.0
        )

    with col2:

        minimum_nights = st.number_input(
            "Minimum Nights",
            min_value=1,
            value=2
        )

        number_of_reviews = st.number_input(
            "Number of Reviews",
            min_value=0,
            value=10
        )

        reviews_per_month = st.number_input(
            "Reviews Per Month",
            min_value=0.0,
            value=1.5
        )

        calculated_host_listings_count = st.number_input(
            "Host Listings Count",
            min_value=1,
            value=1
        )

        availability_365 = st.slider(
            "Availability (Days)",
            0,
            365,
            180
        )

    submitted = st.form_submit_button("🔍 Predict Room Type")

# ==========================================
# PREDICTION
# ==========================================

if submitted:

    input_df = pd.DataFrame({

        "neighbourhood_group":[neighbourhood_group],
        "neighbourhood":[neighbourhood],
        "latitude":[latitude],
        "longitude":[longitude],
        "price":[price],
        "minimum_nights":[minimum_nights],
        "number_of_reviews":[number_of_reviews],
        "reviews_per_month":[reviews_per_month],
        "calculated_host_listings_count":[calculated_host_listings_count],
        "availability_365":[availability_365]

    })

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0]

    classes = model.classes_

    confidence = probability.max() * 100

    st.divider()

    st.subheader("Prediction Result")

    if prediction == "Entire home/apt":

        st.success("🏠 Predicted Room Type: Entire Home/Apt")

    elif prediction == "Private room":

        st.info("🛏 Predicted Room Type: Private Room")

    else:

        st.warning("👥 Predicted Room Type: Shared Room")

    st.metric(
        "Confidence",
        f"{confidence:.2f}%"
    )

    # ==========================================
    # PROBABILITY CHART
    # ==========================================

    fig = go.Figure()

    fig.add_trace(

        go.Bar(

            x=classes,
            y=probability * 100,
            text=[f"{i:.2f}%" for i in probability * 100],
            textposition="outside"

        )

    )

    fig.update_layout(

        title="Prediction Probability",
        xaxis_title="Room Type",
        yaxis_title="Probability (%)",
        height=450

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ==========================================
    # INPUT SUMMARY
    # ==========================================

    st.subheader("Property Details")

    st.dataframe(
        input_df,
        use_container_width=True
    )

    # ==========================================
    # DOWNLOAD RESULT
    # ==========================================

    result = input_df.copy()

    result["Predicted Room Type"] = prediction

    result["Confidence"] = round(confidence,2)

    csv = result.to_csv(index=False).encode()

    st.download_button(

        "📥 Download Prediction",

        csv,

        "room_type_prediction.csv",

        "text/csv"

    )

    # ==========================================
    # RECOMMENDATION
    # ==========================================

    st.subheader("Recommendation")

    if prediction == "Entire home/apt":

        st.success("""
Suitable for families, groups,
and travelers seeking privacy.
""")

    elif prediction == "Private room":

        st.info("""
Suitable for solo travelers
and budget-conscious guests.
""")

    else:

        st.warning("""
Suitable for very short stays
and travelers with minimal budgets.
""")
import streamlit as st
import pandas as pd
import plotly.express as px

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Insights Dashboard",
    page_icon="📊",
    layout="wide"
)

# =====================================
# LOAD CSS
# ====================================



# =====================================
# LOAD DATA
# =====================================
import os

def local_css(file_name):
    css_path = os.path.join(os.path.dirname(__file__), file_name)

    with open(css_path, "r") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

local_css("styles.css")
from pathlib import Path

def load_data():
    data_path = Path(__file__).parent / "AB_NYC_2019.csv"
    return pd.read_csv(data_path)

df = load_data()

st.title("📊 Airbnb Insights Dashboard")

st.divider()

# =====================================
# SIDEBAR FILTER
# =====================================

st.sidebar.header("Filters")

group = st.sidebar.multiselect(
    "Neighbourhood Group",
    df["neighbourhood_group"].unique(),
    default=df["neighbourhood_group"].unique()
)

room = st.sidebar.multiselect(
    "Room Type",
    df["room_type"].unique(),
    default=df["room_type"].unique()
)

filtered = df[
    (df["neighbourhood_group"].isin(group)) &
    (df["room_type"].isin(room))
]

# =====================================
# KPI
# =====================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Listings",
    len(filtered)
)

c2.metric(
    "Average Price",
    f"${filtered['price'].mean():.0f}"
)

c3.metric(
    "Average Reviews",
    f"{filtered['number_of_reviews'].mean():.1f}"
)

c4.metric(
    "Average Availability",
    int(filtered["availability_365"].mean())
)

st.divider()

# =====================================
# ROOM TYPE
# =====================================

st.subheader("🏠 Room Type Distribution")

fig = px.pie(
    filtered,
    names="room_type",
    hole=.5
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================
# PRICE
# =====================================

st.subheader("💰 Price Distribution")

fig = px.histogram(
    filtered,
    x="price",
    nbins=60,
    color="room_type"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================
# ROOM TYPE VS PRICE
# =====================================

st.subheader("💵 Price by Room Type")

fig = px.box(
    filtered,
    x="room_type",
    y="price",
    color="room_type"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================
# NEIGHBOURHOOD
# =====================================

st.subheader("📍 Listings by Borough")

borough = (
    filtered["neighbourhood_group"]
    .value_counts()
    .reset_index()
)

borough.columns = [
    "Neighbourhood Group",
    "Count"
]

fig = px.bar(
    borough,
    x="Neighbourhood Group",
    y="Count",
    color="Neighbourhood Group"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================
# AVAILABILITY
# =====================================

st.subheader("📅 Availability")

fig = px.box(
    filtered,
    x="room_type",
    y="availability_365",
    color="room_type"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================
# REVIEWS
# =====================================

st.subheader("⭐ Reviews")

fig = px.scatter(
    filtered.sample(
        min(3000, len(filtered)),
        random_state=42
    ),
    x="number_of_reviews",
    y="price",
    color="room_type",
    hover_data=["neighbourhood"]
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================
# MAP
# =====================================

st.subheader("🗺 Airbnb Locations")

st.map(
    filtered[
        ["latitude", "longitude"]
    ]
)

# =====================================
# DATASET
# =====================================

st.subheader("📋 Dataset")

st.dataframe(
    filtered.head(20),
    use_container_width=True
)

# =====================================
# SUMMARY
# =====================================

st.subheader("📈 Summary Statistics")

st.dataframe(
    filtered.describe(),
    use_container_width=True
)

# =====================================
# BUSINESS INSIGHTS
# =====================================

st.subheader("💼 Business Insights")

st.success("""
✔ Entire home/apartment listings generally have higher prices.

✔ Private rooms are more affordable and common.

✔ Shared rooms are the least expensive.

✔ Manhattan and Brooklyn contain the majority of listings.

✔ Reviews and availability provide valuable information about listing popularity.
""")
import streamlit as st

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="About Developer",
    page_icon="👨‍💻",
    layout="wide"
)

# =====================================
# LOAD CSS
# =====================================

import os

def local_css(file_name):
    css_path = os.path.join(os.path.dirname(__file__), file_name)

    with open(css_path, "r") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

local_css("styles.css")

# =====================================
# TITLE
# =====================================

st.title("👨‍💻 About Developer")

st.divider()

# =====================================
# PROFILE
# =====================================

left, right = st.columns([1,2])

with left:

    try:
        st.image("assets/profile.png", width=220)

    except:

        st.info("Add profile.png inside assets folder.")

with right:

    st.header("Jeeshan Khan")

    st.write("""
Aspiring **Data Scientist** passionate about
Machine Learning, Data Analytics, Artificial Intelligence,
and solving real-world business problems.

I enjoy building end-to-end machine learning
applications using Python, Scikit-learn,
and Streamlit.
""")

st.divider()

# =====================================
# PROJECT
# =====================================

st.header("📌 Project Information")

st.success("Project : New York Airbnb Room Type Classification")

st.success("Problem Type : Multi-Class Classification")

st.success("Algorithm : Random Forest Classifier")

st.success("Hyperparameter Tuning : RandomizedSearchCV")

st.success("Deployment : Streamlit")

st.divider()

# =====================================
# SKILLS
# =====================================

st.header("🛠 Technical Skills")

skills = [

"Python",

"Pandas",

"NumPy",

"Matplotlib",

"Seaborn",

"Plotly",

"Scikit-Learn",

"Machine Learning",

"Random Forest",

"RandomizedSearchCV",

"Pipeline",

"Streamlit",

"Git",

"GitHub"

]

cols = st.columns(4)

for i, skill in enumerate(skills):

    cols[i%4].info(skill)

st.divider()

# =====================================
# PROJECT FEATURES
# =====================================

st.header("🚀 Project Features")

features = [

"Room Type Prediction",

"Interactive Dashboard",

"EDA",

"Random Forest Model",

"Hyperparameter Tuning",

"Professional UI",

"Feature Importance",

"Prediction Download",

"Responsive Layout",

"Deployment Ready"

]

for feature in features:

    st.success(feature)

st.divider()

# =====================================
# CONTACT
# =====================================

st.header("📬 Contact")

st.info("📧 Email : khanjeeshan134@gmail.com")

st.info("💻 GitHub : https://github.com/Jeeshann")

st.info("💼 LinkedIn : www.linkedin.com/in/jeeshan-khan-860487370")

st.divider()

# =====================================
# FUTURE IMPROVEMENTS
# =====================================

st.header("⭐ Future Improvements")

future = [

"XGBoost",

"CatBoost",

"LightGBM",

"SHAP Explainability",

"Docker",

"AWS Deployment",

"REST API",

"User Login",

"Prediction History",

"Database Integration"

]

for item in future:

    st.write("✅", item)

st.divider()

# =====================================
# RESUME
# =====================================


# =====================================
# THANK YOU
# =====================================

st.success("Thank you for visiting this project!")

st.markdown(
"""
---
<center>

Made with ❤️ using Python • Scikit-learn • Streamlit

</center>
""",
unsafe_allow_html=True
)