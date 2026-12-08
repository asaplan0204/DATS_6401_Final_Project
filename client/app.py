import streamlit as st
import pandas as pd
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
import plotly.express as px
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
import joblib
import requests

st.set_page_config(
    layout="wide"
)


@st.cache_data
def load_data():
    return pd.read_csv("../data/HRDataset_coordinates.csv")

df = load_data()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Home Page", "Network", "Text", "Map", "ML"]
)

with tab1:
    st.header("intro")

    st.subheader("Dataset Head")
    st.dataframe(df.head(10))

    st.subheader("Dataset Tail")
    st.dataframe(df.tail(10))

with tab2:

    st.header("Organizational Network")

    departments = sorted(df["DeptID"].dropna().unique().tolist())

    selected_departments = st.multiselect(
        "Select Department IDs",
        options=departments,
        default=[1] if 1 in departments else []
    )

    filtered_df = df[
        df["DeptID"].isin(selected_departments)
    ]

    @st.cache_data
    def create_network(filtered_df):

        G = nx.DiGraph()

        for _, row in filtered_df.iterrows():

            G.add_node(
                str(row["EmpID"]),
                department=row["Department"],
                deptID=row["DeptID"],
                name=row["Employee_Name"],
                position=row["Position"]
            )

        for _, row in filtered_df.iterrows():

            if pd.notna(row["ManagerID"]):

                manager_id = str(int(row["ManagerID"]))
                manager_name = row["ManagerName"]

                if manager_id not in G:
                    G.add_node(
                        manager_id,
                        department=row["Department"],
                        deptID=row["DeptID"],
                        name=manager_name,
                        position=row["Position"]
                    )

                G.add_edge(
                    str(int(row["EmpID"])),
                    manager_id
                )

        return G
    G = create_network(filtered_df)

    categories = df["Department"].dropna().unique()

    palette = [
        "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33"
    ]

    color_map = {
        category: palette[i % len(palette)]
        for i, category in enumerate(categories)
    }

    for node in G.nodes:

        category = G.nodes[node].get("department")

        G.nodes[node]["color"] = color_map.get(
            category, "#999999"
        )

    net = Network(
        height="750px",
        width="100%",
        directed=True,
        bgcolor="#FFFFFF",
        font_color="black"
    )

    for node, attributes in G.nodes(data=True):

        net.add_node(
            str(node),
            label=str(attributes.get("name", node)),
            color=attributes["color"],
            title=(
                f"Position: {attributes.get('position', 'Unknown')}\n"
                f"Employee Name: {attributes.get('name', 'Unknown')}\n"
                f"EmpID: {node}\n"
                f"Department Name: {attributes.get('department', 'Unknown')}\n"
                f"DeptID: {attributes.get('deptID', 'Unknown')}\n"
            )
        )

    for source, target in G.edges():

        net.add_edge(
            str(source),
            str(target),
            arrows="to"
        )


    net.set_options("""
    var options = {
    "physics": {
        "enabled": true
    },
    "interaction": {
        "hover": true,
        "zoomView": true,
        "dragView": true
    }
    }
    """)
    
    html = net.generate_html()

    components.html(
        html,
        height=800,
        scrolling=True
    )
 

with tab3:
    st.header("Text")

    @st.cache_data
    def get_frequency(data, column, filter_column=None, filter_value=None):

        if filter_column is not None:
            data = data[data[filter_column] == filter_value]

        counts = data[column].value_counts().reset_index()

        counts.columns = ["Category", "Frequency"]

        return counts

    option = st.segmented_control(
        "Change Title Name",
        ["Demographics", "Employment", "Performance"],
        default="Demographics"
    )

    if option == "Demographics":
        
        gender_counts = get_frequency(df, "Sex")

        gender_counts["Category"] = (
            gender_counts["Category"]
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({
                "F": "Female",
                "M": "Male"
            })
        )
        fig_gender = px.bar(
            gender_counts,
            x="Frequency",
            y="Category",
            orientation="h",
            title="Employee Distribution by Gender",
            labels={
                "Frequency": "Number of Employees",
                "Category": "Gender"
            },
            text="Frequency"
        )

        fig_gender.update_layout(
            height=400,
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig_gender, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            # Married Honest Frequency
            marital_counts = get_frequency(df, "MaritalDesc")

            fig_marital = px.bar(
                marital_counts,
                x="Frequency",
                y="Category",
                orientation="h",
                title="Employee Distribution by Marital Status",
                labels={
                    "Frequency": "Number of Employees",
                    "Category": "Marital Status"
                },
                text="Frequency"
            )

            fig_marital.update_layout(
                height=400,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(fig_marital, use_container_width=True)

        with col2:
            # Race bar chart
            race_counts = get_frequency(df, "RaceDesc")

            fig_race = px.bar(
                race_counts,
                x="Frequency",
                y="Category",
                orientation="h",
                title="Employee Distribution by Race",
                labels={
                    "Frequency": "Number of Employees",
                    "Category": "Race"
                },
                text="Frequency"
            )

            fig_race.update_layout(
                height=400,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(
                fig_race,
                use_container_width=True
            )

    if option == "Employment":
        col1, col2 = st.columns(2)

        with col1:
            # recruitment source chart
            recruitment_counts = get_frequency(df, "RecruitmentSource")

            fig_recruitment = px.bar(
                recruitment_counts,
                x="Frequency",
                y="Category",
                orientation="h",
                title="Employee Distribution by Recruitment Source",
                labels={
                    "Frequency": "Number of Employees",
                    "Category": "Recruitment Source"
                },
                text="Frequency"
            )

            fig_recruitment.update_layout(
                height=400,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(fig_recruitment, use_container_width=True)

        with col2:
            # Employement status bar chart
            emp_counts = get_frequency(df, "EmploymentStatus")

            fig_emp = px.bar(
                emp_counts,
                x="Frequency",
                y="Category",
                orientation="h",
                title="Employee Distribution by Employement Status",
                labels={
                    "Frequency": "Number of Employees",
                    "Category": "Employement Status"
                },
                text="Frequency"
            )

            fig_emp.update_layout(
                height=400,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(
                fig_emp,
                use_container_width=True
            )

    if option == "Performance":
        # chart for active employees performance score
        performance_counts = get_frequency(
            df, "PerformanceScore", "EmploymentStatus", "Active"
        )

        fig_performance = px.bar(
            performance_counts,
            x="Frequency",
            y="Category",
            orientation="h",
            title="Performance Score Distribution Among Active Employees",
            labels={
                "Frequency": "Number of Employees",
                "Category": "Performance Score"
            },
            text="Frequency"
        )

        fig_performance.update_layout(
            height=400,
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig_performance, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            # chart for voluntarily terminated employees performance score
            vt_performance_counts = get_frequency(
                df, "PerformanceScore", "EmploymentStatus", "Voluntarily Terminated"
            )

            vt_fig_performance = px.bar(
                vt_performance_counts,
                x="Frequency",
                y="Category",
                orientation="h",
                title="Performance Score Distribution Among Voluntarily Terminated Employees",
                labels={
                    "Frequency": "Number of Employees",
                    "Category": "Performance Score"
                },
                text="Frequency"
            )

            vt_fig_performance.update_layout(
                height=400,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(vt_fig_performance, use_container_width=True)

        with col2:
            # chart for voluntarily terminated employees reason for terminated
            vt_reason_counts = get_frequency(
                df, "TermReason", "EmploymentStatus", "Voluntarily Terminated"
            )

            vt_fig_reason = px.bar(
                vt_reason_counts,
                x="Frequency",
                y="Category",
                orientation="h",
                title="Termination Reason Distribution Among Voluntarily Terminated Employees",
                labels={
                    "Frequency": "Number of Employees",
                    "Category": "Termination Reason"
                },
                text="Frequency"
            )

            vt_fig_reason.update_layout(
                height=400,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(vt_fig_reason, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            # chart for terminated for cause employees performance score
            tc_performance_counts = get_frequency(
                df, "PerformanceScore", "EmploymentStatus", "Terminated for Cause"
            )

            tc_fig_performance = px.bar(
                tc_performance_counts,
                x="Frequency",
                y="Category",
                orientation="h",
                title="Performance Score Distribution Among Terminated for Cause Employees",
                labels={
                    "Frequency": "Number of Employees",
                    "Category": "Performance Score"
                },
                text="Frequency"
            )

            tc_fig_performance.update_layout(
                height=400,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(tc_fig_performance, use_container_width=True)

        with col2:
            # chart for terminated for cause employees reason for termination
            tc_reason_counts = get_frequency(
                df, "TermReason", "EmploymentStatus", "Terminated for Cause"
            )

            tc_fig_reason = px.bar(
                tc_reason_counts,
                x="Frequency",
                y="Category",
                orientation="h",
                title="Termination Reason Distribution Among Terminated for Cause Employees",
                labels={
                    "Frequency": "Number of Employees",
                    "Category": "Termination Reason"
                },
                text="Frequency"
            )

            tc_fig_reason.update_layout(
                height=400,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(tc_fig_reason, use_container_width=True)


with tab4:
    
    map_df = df.dropna(subset=["latitude", "longitude"])
    col1, col2, col3 = st.columns([1, 10, 1])

    

    @st.cache_data
    def create_employee_map(map_df):

        m = folium.Map(
            location=[39.8283, -98.5795],
            zoom_start=4,
            tiles="OpenStreetMap"
        )

        marker_cluster = MarkerCluster().add_to(m)

        dept_colors = {
            1: "#e41a1c",
            2: "#377eb8",
            3: "#4daf4a",
            4: "#984ea3",
            5: "#ff7f00",
            6: "#ffff33"
        }

        for _, row in map_df.iterrows():

            popup_text = f"""
            <b>Employee Name:</b> {row['Employee_Name']}<br>
            <b>Department Name:</b> {row['Department']}<br>
            <b>Department ID:</b> {row['DeptID']}<br>
            <b>Position:</b> {row['Position']}<br>
            <b>State:</b> {row['State']}<br>
            <b>ZIP:</b> {row['Zip']}
            """

            dept_id = int(row["DeptID"])
            color = dept_colors.get(dept_id, "gray")

            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=6,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=1,
                popup=folium.Popup(popup_text, max_width=300),
                tooltip=row["Employee_Name"]
            ).add_to(marker_cluster)

        return m
    
    m = create_employee_map(map_df)

    with col2:
        st.title("Employee Geographic Distribution")
        st_folium(
            m,
            width=1200,
            height=650,
            returned_objects=[]
        )

with tab5:
    st.header("ML")
    option = st.segmented_control(
        "Change Title Name",
        ["Model Performance", "Live Prediction"],
        default="Model Performance"
    )

    if option == "Model Performance":
        @st.cache_data
        def load_model_metrics():
            return pd.read_csv("../server/trained_model_results.csv")
        
        model_metrics = load_model_metrics()

        st.subheader("Random Forest Model Performance")

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric(
                label="Accuracy",
                value=f"{model_metrics.loc[model_metrics['Metric'] == 'Accuracy', 'Test Score'].iloc[0]:.2%}"
            )

        with col2:
            st.metric(
                label="Precision",
                value=f"{model_metrics.loc[model_metrics['Metric'] == 'Precision', 'Test Score'].iloc[0]:.2%}"
            )

        with col3:
            st.metric(
                label="Recall",
                value=f"{model_metrics.loc[model_metrics['Metric'] == 'Recall', 'Test Score'].iloc[0]:.2%}"
            )

        with col4:
            st.metric(
                label="F1-Score",
                value=f"{model_metrics.loc[model_metrics['Metric'] == 'F1-Score', 'Test Score'].iloc[0]:.2%}"
            )

        with col5:
            st.metric(
                label="ROC-AUC",
                value=f"{model_metrics.loc[model_metrics['Metric'] == 'ROC-AUC', 'Test Score'].iloc[0]:.2%}"
            )

        model_metrics = load_model_metrics()


        # Cache trained model and preprocessing objects
        @st.cache_resource
        def load_model():
            model = joblib.load("../server/employment_random_forest.pkl")

            preprocessing_objects = joblib.load(
                "../server/employment_preprocessing_objects.pkl"
            )

            return model, preprocessing_objects


        rf_model, preprocessing_objects = load_model()

        @st.cache_data
        def load_html(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        # Feature Importance
        importance_html = load_html("../server/employment_feature_importance.html")

        components.html(
            importance_html,
            height=650,
            scrolling=True
        )

        col1, col2 = st.columns(2)
        
        with col1:
            roc_html = load_html("../server/employment_roc_curve.html")

            components.html(
                roc_html,
                height=550,
                scrolling=False
            )

        with col2:
        # Confusion Matrix
            cm_html = load_html("../server/employment_confusion_matrix.html")

            components.html(
                cm_html,
                height=550,
                scrolling=False
            )


    if option == "Live Prediction":
        # API_URL = "http://127.0.0.1:8000/predict"
        API_URL = "https://hr-employment-api-gvmh.onrender.com/predict"

        st.header("Employee Employment Prediction")

        with st.form("employee_prediction_form"):

            st.subheader("Employee Information")

            st.markdown("### Demographics")

            sex = st.selectbox(
                "Sex",
                ["F", "M"]
            )

            marital_desc = st.selectbox(
                "Marital Status",
                ["Married", "Single", "Divorced", "Separated", "Widowed"]
            )

            race_desc = st.selectbox(
                "Race",
                ["White", "Black or African American",
                "Asian", "Hispanic", "American Indian or Alaska Native",
                "Two or more races"]
            )

            st.markdown("### Employment Information")

            salary = st.number_input(
                "Salary",
                min_value=0,
                value=60000
            )

            department = st.selectbox(
                "Department",
                [
                    "Production",
                    "IT/IS",
                    "Sales",
                    "Software Engineering",
                    "Admin Offices",
                    "Executive Office"
                ]
            )

            position = st.text_input(
                "Position",
                value="Production Technician I"
            )

            st.markdown("### Performance Information")

            performance = st.selectbox(
                "Performance Score",
                [
                    "Exceeds",
                    "Fully Meets",
                    "Needs Improvement",
                    "PIP"
                ]
            )

            days_late = st.number_input(
                "Days Late in Last 30 Days",
                min_value=0,
                value=0
            )

            absences = st.number_input(
                "Absences",
                min_value=0,
                value=5
            )

            submitted = st.form_submit_button(
                "Predict Employment Outcome"
            )


        if submitted:

            employee_data = {
                "Sex": sex,
                "MaritalDesc": marital_desc,
                "RaceDesc": race_desc,
                "Salary": salary,
                "Department": department,
                "Position": position,
                "PerformanceScore": performance,
                "DaysLateLast30": days_late,
                "Absences": absences
            }

            try:

                response = requests.post(
                    API_URL,
                    json={"features": employee_data},
                    timeout=60
                )

                if response.status_code == 200:

                    result = response.json()

                    prediction = result["prediction"]

                    status_mapping = {
                        "0": "Active Employee",
                        "1": "Voluntarily Terminated Employee"
                    }

                    prediction = status_mapping.get(
                        str(prediction),
                        str(prediction)
                    )

                    probabilities = result["probabilities"]

                    st.subheader("Prediction Results")

                    st.write(
                        f"Predicted Employment Status: **{prediction}**"
                    )

                    st.subheader("Prediction Probabilities")

                    for label, probability in probabilities.items():

                        status = status_mapping.get(
                            str(label),
                            str(label)
                        )

                        st.write(f"{status}: {probability:.2%}")

                        st.progress(probability)

                else:

                    st.error(
                        f"API Error ({response.status_code}): "
                        f"{response.text}"
                    )

            except requests.exceptions.ConnectionError:

                st.error("Could not connect to the deployed FastAPI server.")

            except requests.exceptions.Timeout:

                st.error("The prediction request timed out.")

            except Exception as e:

                st.error(f"Unexpected error: {e}")

            # try:

            #     response = requests.post(
            #         API_URL,
            #         json={"features": employee_data},
            #         timeout=30
            #     )

            #     if response.status_code == 200:

            #         result = response.json()

            #         prediction = result["prediction"]
            #         status_mapping = {
            #             "0": "Active Employee",
            #             "1": "Voluntarily Terminated Employee"
            #         }

            #         prediction = status_mapping.get(
            #             str(prediction),
            #             str(prediction)
            #         )


            #         probabilities = result["probabilities"]

            #         status_mapping = {
            #             "0": "Active Employee",
            #             "1": "Voluntarily Terminated Employee"
            #         }

            #         st.subheader("Prediction Results")

            #         st.write(
            #             f"Predicted Employment Status: **{prediction}**"
            #         )

            #         st.subheader("Prediction Probabilities")

            #         for label, probability in probabilities.items():

            #             status = status_mapping.get(str(label), str(label))

            #             st.write(
            #                 f"{status}: {probability:.2%}"
            #             )

            #             st.progress(probability)
            #     else:

            #         st.error(response.json()["detail"])

            # except requests.exceptions.ConnectionError:

            #     st.error(
            #         "Could not connect to the FastAPI server. "
            #         "Make sure the server is running."
            #     )

            # except requests.exceptions.Timeout:

            #     st.error(
            #         "The prediction request timed out."
            #     )



