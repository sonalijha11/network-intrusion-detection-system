import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

try:
    import joblib
except Exception as e:
    st.error(f"Joblib import failed: {e}")
    st.stop()

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
except Exception as e:
    st.error(f"TensorFlow import failed: {e}")
    st.stop()

# ---------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------

st.set_page_config(
    page_title="Network Intrusion Detection System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main{
    background:#f5f7fb;
}

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

h1,h2,h3{
    color:#0B1F3A;
}

div[data-testid="metric-container"]{
    background:white;
    border-radius:12px;
    padding:15px;
    box-shadow:0px 2px 8px rgba(0,0,0,0.08);
}

.stButton>button{
    width:100%;
    height:50px;
    background:#0B5ED7;
    color:white;
    border:none;
    border-radius:8px;
    font-size:18px;
    font-weight:600;
}

.stButton>button:hover{
    background:#0849a8;
    color:white;
}

.sidebar .sidebar-content{
    background:#0B1F3A;
}

hr{
    margin-top:25px;
    margin-bottom:25px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD TRAINED FILES
# ---------------------------------------------------

@st.cache_resource
def load_files():

    model = load_model("model/intrusion_model.keras")

    scaler = joblib.load("model/scaler.pkl")

    label_encoder = joblib.load("model/label_encoder.pkl")

    feature_encoders = joblib.load("model/feature_encoders.pkl")

    return model, scaler, label_encoder, feature_encoders


model, scaler, label_encoder, feature_encoders = load_files()

# ---------------------------------------------------
# PAGE TITLE
# ---------------------------------------------------

st.title("Network Intrusion Detection System")

st.write(
"""
This application uses an Artificial Neural Network trained on the NSL-KDD dataset
to classify network traffic into five categories:
Normal, DoS, Probe, R2L and U2R.
"""
)

st.success("Model Loaded Successfully")

st.divider()
# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Intrusion Detection",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("Algorithm : Artificial Neural Network")
st.sidebar.write("Dataset : NSL-KDD")
st.sidebar.write("Classes : 5")
st.sidebar.write("Input Features : 41")
st.sidebar.write("Framework : TensorFlow")

st.sidebar.divider()

st.sidebar.subheader("Project")

st.sidebar.write("Department : Electronics & Telecommunication")

st.sidebar.write("Project : Network Intrusion Detection System")

st.sidebar.write("Developer : Sonali Jha")

st.sidebar.divider()

# ============================================================
# ABOUT PROJECT PAGE
# ============================================================

if page == "About Project":

    st.header("Project Overview")

    st.write("""
This Network Intrusion Detection System uses an Artificial Neural Network (ANN)
trained on the NSL-KDD dataset to classify network traffic into five categories.
""")

    st.subheader("Attack Categories")

    attack_table = pd.DataFrame({

        "Class":[
            "Normal",
            "DoS",
            "Probe",
            "R2L",
            "U2R"
        ],

        "Description":[
            "Normal network traffic",
            "Denial of Service attack",
            "Network probing or scanning attack",
            "Remote to Local unauthorized access",
            "User to Root privilege escalation attack"
        ]

    })

    st.table(attack_table)

    st.subheader("Workflow")

    st.write("""

1. User enters network traffic features.

2. Categorical values are encoded.

3. Features are scaled.

4. ANN predicts the traffic class.

5. Prediction confidence is calculated.

6. Risk level and attack description are displayed.

""")

    st.subheader("Technology Stack")

    tech = pd.DataFrame({

        "Technology":[
            "Python",
            "TensorFlow",
            "Streamlit",
            "Scikit-learn",
            "Pandas",
            "NumPy",
            "Plotly"
        ],

        "Purpose":[
            "Programming Language",
            "Deep Learning Model",
            "Web Application",
            "Preprocessing",
            "Data Handling",
            "Numerical Computing",
            "Visualization"
        ]

    })

    st.dataframe(
        tech,
        use_container_width=True
    )

    st.info(
        "The application uses the same encoders and scaler generated during model training to ensure consistent predictions."
    )

# ============================================================
# INTRUSION DETECTION PAGE
# ============================================================

if page == "Intrusion Detection":
    st.header("Network Traffic Input")

    st.write(
        "Enter the important network traffic features below. "
        "The remaining features will use their default values."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        duration = st.number_input(
            "Connection Duration",
            min_value=0,
            value=0
        )

        protocol_type = st.selectbox(
            "Protocol Type",
            ["tcp", "udp", "icmp"]
        )

        service = st.selectbox(
            "Service",
            [
                "http",
                "private",
                "ftp_data",
                "smtp",
                "domain_u",
                "eco_i",
                "other"
            ]
        )

        flag = st.selectbox(
            "Connection Flag",
            [
                "SF",
                "S0",
                "REJ",
                "RSTR",
                "RSTO"
            ]
        )

        src_bytes = st.number_input(
            "Source Bytes",
            min_value=0,
            value=491
        )

        dst_bytes = st.number_input(
            "Destination Bytes",
            min_value=0,
            value=0
        )

    with col2:

        count = st.slider(
            "Connection Count",
            0,
            511,
            10
        )

        srv_count = st.slider(
            "Service Count",
            0,
            511,
            10
        )

        same_srv_rate = st.slider(
            "Same Service Rate",
            0.0,
            1.0,
            1.0
        )

        diff_srv_rate = st.slider(
            "Different Service Rate",
            0.0,
            1.0,
            0.0
        )

        dst_host_count = st.slider(
            "Destination Host Count",
            0,
            255,
            100
        )

        dst_host_srv_count = st.slider(
            "Destination Host Service Count",
            0,
            255,
            100
        )

    st.divider()

    predict_button = st.button(
        "Predict Intrusion",
        use_container_width=True
    )
    if predict_button:

        input_data = {
            "duration": duration,
            "protocol_type": protocol_type,
            "service": service,
            "flag": flag,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "land": 0,
            "wrong_fragment": 0,
            "urgent": 0,
            "hot": 0,
            "num_failed_logins": 0,
            "logged_in": 1,
            "num_compromised": 0,
            "root_shell": 0,
            "su_attempted": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": 0,
            "count": count,
            "srv_count": srv_count,
            "serror_rate": 0.0,
            "srv_serror_rate": 0.0,
            "rerror_rate": 0.0,
            "srv_rerror_rate": 0.0,
            "same_srv_rate": same_srv_rate,
            "diff_srv_rate": diff_srv_rate,
            "srv_diff_host_rate": 0.0,
            "dst_host_count": dst_host_count,
            "dst_host_srv_count": dst_host_srv_count,
            "dst_host_same_srv_rate": same_srv_rate,
            "dst_host_diff_srv_rate": diff_srv_rate,
            "dst_host_same_src_port_rate": 1.0,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0,
            "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0,
            "dst_host_srv_rerror_rate": 0.0
        }

        input_df = pd.DataFrame([input_data])

        categorical_columns = [
            "protocol_type",
            "service",
            "flag"
        ]

        for column in categorical_columns:

            encoder = feature_encoders[column]

            if input_df.loc[0, column] not in encoder.classes_:
                input_df.loc[0, column] = encoder.classes_[0]

            input_df[column] = encoder.transform(input_df[column])

        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled, verbose=0)

        predicted_index = np.argmax(prediction)

        predicted_class = label_encoder.inverse_transform([predicted_index])[0]

        confidence = float(np.max(prediction)) * 100

        st.divider()

        st.header("Prediction Result")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Predicted Class", predicted_class)

        with col2:
            st.metric("Confidence", f"{confidence:.2f}%")

        with col3:

            if predicted_class == "Normal":
                risk = "Low"

            elif predicted_class == "Probe":
                risk = "Medium"

            else:
                risk = "High"

            st.metric("Risk Level", risk)

        attack_info = {
            "Normal": "Normal network traffic. No intrusion detected.",

            "DoS": "Denial of Service attack. The attacker attempts to make a system unavailable by flooding it with excessive traffic.",

            "Probe": "Probe attack. The attacker scans the network to discover open ports, services and vulnerabilities.",

            "R2L": "Remote to Local attack. The attacker gains unauthorized access from a remote machine.",

            "U2R": "User to Root attack. The attacker escalates privileges from a normal user account to administrator access."
        }

        st.subheader("Attack Description")
        st.info(attack_info[predicted_class])

        probability_df = pd.DataFrame({

            "Attack Type": label_encoder.classes_,
            "Confidence": prediction[0] * 100

        })

        fig = px.bar(

            probability_df,

            x="Attack Type",

            y="Confidence",

            text="Confidence",

            color="Confidence",

            color_continuous_scale="Blues"

        )

        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")

        fig.update_layout(

            title="Prediction Confidence for All Classes",

            xaxis_title="Attack Type",

            yaxis_title="Confidence (%)",

            height=450,

            coloraxis_showscale=False

        )

        st.plotly_chart(fig, use_container_width=True)