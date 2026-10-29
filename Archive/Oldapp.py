import streamlit as st
import joblib
import pandas as pd

from Archive.Olddatabase import (
    create_database,
    save_complaint,
    get_complaints
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ResolveAI",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# CREATE DATABASE
# --------------------------------------------------

create_database()

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    saved_data = joblib.load(
        "models/model1.pkl"
    )

    model = saved_data["model"]
    vectorizer = saved_data["vectorizer"]

    return model, vectorizer


model, vectorizer = load_model()

# --------------------------------------------------
# DEPARTMENT MAPPING
# --------------------------------------------------

DEPARTMENT_MAPPING = {

    "Credit Card":
        "Credit Card Dispute Department",

    "Bank Account":
        "Account Services Department",

    "Mortgage":
        "Mortgage Services Department",

    "Student Loan":
        "Education Loan Services Department",

    "Vehicle Loan":
        "Vehicle Finance Department",

    "Personal / Payday Loan":
        "Personal Loan Services Department",

    "Money Transfer":
        "Payments and Transfer Department",

    "Debt Collection":
        "Debt Resolution Department",

    "Credit Reporting":
        "Credit Reporting Support Department"
}

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("ResolveAI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Submit Complaint",
        "Admin Dashboard",
        "About"
    ]
)

# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.title("🤖 ResolveAI")

    st.subheader(
        "Intelligent Consumer Complaint "
        "Classification & Routing"
    )

    st.write(
        """
        ResolveAI uses Machine Learning and
        Natural Language Processing to understand
        consumer complaints and automatically
        classify them into appropriate categories.
        """
    )

    st.write(
        """
        Once the complaint is classified,
        ResolveAI recommends the department
        responsible for handling the issue.
        """
    )

    st.info(
        "Select 'Submit Complaint' from the "
        "sidebar to analyse a complaint."
    )

# --------------------------------------------------
# SUBMIT COMPLAINT
# --------------------------------------------------

elif page == "Submit Complaint":

    st.title("📝 Submit Consumer Complaint")

    st.write(
        "Describe the problem in your own words."
    )

    complaint = st.text_area(
        "Complaint Description",
        height=200,
        placeholder=(
            "Example: My credit card was charged "
            "twice for the same transaction..."
        )
    )

    if st.button(
        "🔍 Analyse & Route Complaint",
        type="primary"
    ):

        if len(complaint.strip()) < 20:

            st.warning(
                "Please provide a more detailed "
                "complaint."
            )

        else:

            # ----------------------------------
            # ML prediction
            # ----------------------------------

            # Step 1: Convert complaint text into TF-IDF features
            complaint_features = vectorizer.transform(
                [complaint]
            )

            # Step 2: Predict the category
            predicted_category = model.predict(
                complaint_features
            )[0]

            # ----------------------------------
            # Prediction probabilities
            # ----------------------------------

            probabilities = model.predict_proba(
                complaint_features
            )[0]

            classes = model.classes_

            max_probability = max(probabilities)

            confidence = max_probability * 100

            # ----------------------------------
            # Department
            # ----------------------------------

            department = DEPARTMENT_MAPPING.get(
                predicted_category,
                "General Customer Support"
            )

            # ----------------------------------
            # Display results
            # ----------------------------------

            st.success(
                "Complaint analysed successfully."
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Predicted Category",
                    predicted_category
                )

            with col2:

                st.metric(
                    "Confidence",
                    f"{confidence:.1f}%"
                )

            with col3:

                st.metric(
                    "Route To",
                    department
                )

            # ----------------------------------
            # Top 3 predictions
            # ----------------------------------

            results = pd.DataFrame({
                "Category": classes,
                "Probability": probabilities
            })

            results = results.sort_values(
                by="Probability",
                ascending=False
            ).head(3)

            results["Probability"] = (
                results["Probability"] * 100
            ).round(2)

            st.subheader(
                "Top Predicted Categories"
            )

            st.dataframe(
                results,
                hide_index=True,
                use_container_width=True
            )

            # ----------------------------------
            # Save complaint
            # ----------------------------------

            save_complaint(
                complaint,
                predicted_category,
                department,
                confidence
            )

            st.info(
                "Complaint has been registered "
                "and routed successfully."
            )

# --------------------------------------------------
# ADMIN DASHBOARD
# --------------------------------------------------

elif page == "Admin Dashboard":

    st.title("📊 Complaint Dashboard")

    rows = get_complaints()

    if len(rows) == 0:

        st.info(
            "No complaints have been submitted."
        )

    else:

        df = pd.DataFrame(
            rows,
            columns=[
                "ID",
                "Complaint",
                "Category",
                "Department",
                "Confidence",
                "Status",
                "Date"
            ]
        )

        # ----------------------------------
        # Dashboard metrics
        # ----------------------------------

        total_complaints = len(df)

        categories = df[
            "Category"
        ].nunique()

        avg_confidence = df[
            "Confidence"
        ].mean()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Complaints",
            total_complaints
        )

        col2.metric(
            "Complaint Categories",
            categories
        )

        col3.metric(
            "Average Confidence",
            f"{avg_confidence:.1f}%"
        )

        # ----------------------------------
        # Category chart
        # ----------------------------------

        st.subheader(
            "Complaints by Category"
        )

        category_counts = (
            df["Category"]
            .value_counts()
        )

        st.bar_chart(category_counts)

        # ----------------------------------
        # Complaint table
        # ----------------------------------

        st.subheader(
            "Recent Complaints"
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

# --------------------------------------------------
# ABOUT
# --------------------------------------------------

elif page == "About":

    st.title("About ResolveAI")

    st.write(
        """
        ResolveAI is a Machine Learning based
        consumer complaint classification and
        automated routing system.

        The system uses Natural Language Processing
        to convert complaint text into numerical
        features using TF-IDF.

        A trained classification model predicts
        the most appropriate complaint category.

        The predicted category is then mapped to
        the department responsible for handling
        the complaint.
        """
    )

    st.subheader("Technologies")

    st.write(
        """
        - Python
        - Pandas
        - Scikit-learn
        - TF-IDF
        - Logistic Regression
        - Streamlit
        - SQLite
        """
    )