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

st.markdown(
    "<h1 style='text-align: center;'>Decoding The Workforce</h1>",
    unsafe_allow_html=True
)

@st.cache_data
def load_data():
    return pd.read_csv("../data/HRDataset_coordinates.csv")

df = load_data()

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["Home Page", "Hierarchical Structure", "Employment Overview", "Employment Geographic Distribution", "Predictive Analystics", "Deciphered Insights", "About the App"]
)

with tab1:
    st.header("Question:")
    st.write("Looking directly at the raw data what trends or patterns can you decipher about the workforce?")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("First 10 records:")
        st.dataframe(df.head(10))

    with col2:
        st.subheader("Last 10 records:")
        st.dataframe(df.tail(10))

    if st.button("Click to display solution:"):
        st.write("The reality is that identifying trends and patterns of raw data can be and usually is very difficult.  " \
        "A solution to deciphering raw data for the insights it has to offer is visualizing the data.  This web application "
        "is going to take a deep dive into a workforce, and examine its hierarchical structure, employment overview, employment " \
        "distribution, and a random forest classifier.")

with tab2:

    st.header("Workforce Hierarchical Structure")
    st.markdown("""
    Explore the hierarchical structure of the workforce through this interactive directed network graph visualization.  Each node represents 
    an individual employee for the workforce. Each directed edge represents a reporting relationship, where the node at the incoming end represents 
    the manager and the node at the outgoing end represents the employee reporting to that manager. If a node is clicked on it will display the employee’s 
    position, name, employee ID, department name, and department ID.  The visualization can be filtered by department ID, and the colors of the nodes represent 
    which department the node is a part of.
    """)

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

    st.markdown("""
    Color legend:
    <div style="display: flex; gap: 15px; flex-wrap: wrap;">
    <span style="color: #984ea3;">●</span> Department 1 |
    <span style="color: #ffff33;">●</span> Department 2 |
    <span style="color: #377eb8;">●</span> Department 3 |
    <span style="color: #4daf4a;">●</span> Department 4 |
    <span style="color: #e41a1c;">●</span> Department 5 |
    <span style="color: #ff7f00;">●</span> Department 6 |
  
    </div>
    """,unsafe_allow_html=True)
    components.html(
        html,
        height=800,
        scrolling=True
    )
 

with tab3:
    st.header("Employment Overview")
    st.markdown("""
    Explore the employment overview through interactive bar charts.  Each bar chart represents a different avenue of insights that can 
    be gained from observing them.  Demographics about the employees can be observed.  Employment status and recruitment can be observed. Employment performance 
    can be observed.  
    """)

    @st.cache_data
    def get_frequency(data, column, filter_column=None, filter_value=None):

        if filter_column is not None:
            data = data[data[filter_column] == filter_value]

        counts = data[column].value_counts().reset_index()

        counts.columns = ["Category", "Frequency"]

        return counts

    option = st.segmented_control(
        "Explore",
        ["Demographics", "Employee Status and Recruitment", "Performance"],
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

    if option == "Employee Status and Recruitment":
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
        st.markdown("""
            Explore the distribution of employees through this interactive map visualization.  Each individual point on the map represents an employee. When a 
            point is clicked on it will display the employee’s name, department name, department ID, position, state, and zip code.  Each point on the map is a 
            color that represents the department that the point is in.  
        """)
        st_folium(
            m,
            width=1200,
            height=650,
            returned_objects=[]
        )

with tab5:
    st.header("Random Forest Classifier")
    st.markdown("""
        This model is investigating employment status, whether an employee is active or if the employee was voluntarily terminated.  The features 
        used are employee sex, marital status, race, salary, department, position, performance score, late days in the last 30 days, 
        and absences. The model being used for predictive analytics is a random forest classifier that uses 50 trees per iteration.  The model is 
        trained with 80 percent of the data, and is tested using the other 20 percent of the data.  Under model performance, the feature importance, 
        confusion matrix, and roc curve can be examined.  While under live prediction, users can test the model and make live predictions.  
    """)
    option = st.segmented_control(
        "Explore",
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
        API_URL = "http://127.0.0.1:8000/predict"
        # API_URL = "https://hr-employment-api-gvmh.onrender.com/predict"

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
                    timeout=30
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

                    status_mapping = {
                        "0": "Active Employee",
                        "1": "Voluntarily Terminated Employee"
                    }

                    st.subheader("Prediction Results")

                    st.write(
                        f"Predicted Employment Status: **{prediction}**"
                    )

                    st.subheader("Prediction Probabilities")

                    for label, probability in probabilities.items():

                        status = status_mapping.get(str(label), str(label))

                        st.write(
                            f"{status}: {probability:.2%}"
                        )

                        st.progress(probability)
                else:

                    st.error(response.json()["detail"])

            except requests.exceptions.ConnectionError:

                st.error(
                    "Could not connect to the FastAPI server. "
                    "Make sure the server is running."
                )

            except requests.exceptions.Timeout:

                st.error(
                    "The prediction request timed out."
                )


with tab6:
    st.header("Employee Hierarchical Structure Insights:")
    st.markdown("""
        When looking at the directed network graph, many insights of the workforce hierarchy are present.  It can be seen that some departments 
        such as department 2 have very few employees whereas department 6 has many employees.  It can also be seen that the amount of employees 
        that a manager manages is not consistent across each manager.  Some managers have many employees and some have very few.  The network 
        indicates that some employees are managed by managers from different departments.  If department 3 and 4 are selected it can be observed 
        that employees of one department are managed by employees of a different department.
    """)

    st.header("Demographics Insights:")
    st.markdown("""
        The charts indicate that this workforce has seen more female employees than male employees.  It also has seen a majority of single and 
        married employees than divorced, separated, or widowed employees.  Majority of the employees in the workforce are either white, african 
        american, or asian with very few mixed race, american indian, or hispanic employees.  This tells us the popular demographics of the employees 
        within the workforce.  It also can indicate which demographics the workforce should look to expand and diversify.
    """)

    st.header("Employee Status and Recruitment Insights:")
    st.markdown("""
        It can be seen that indeed, linkiden, and google search are the top 3 recruitment sources.  Knowing which recruitment sources are more 
        favorable allows the workforce to invest more into the sources that are working rather than investing in less favorable sources.   The majority 
        of employee records in the dataset are active while a third is voluntarily terminated and a small percentage is terminated for cause.  This shows 
        that the workforce has a positive employee retention. 
    """)

    st.header("Employee Performance Insights:")
    st.markdown("""
        The majority of the active employees performance scores are fully meets or exceeds, indicating the majority of active employees are doing their 
        jobs with great performance.  Looking at voluntarily terminated employees, the majority of them had good performance scores.  Looking at the reasons 
        they left shows that the majority found better opportunities while some were just unhappy.  Looking at the terminated for cause, it was almost an even 
        amount of good and bad performance scores.  With the majority reasons of termination being attendance and performance.  These charts give good insights 
        into how active employees are doing, and why terminated employees were terminated.  
    """)

    st.header("Employee Geographic Distribution Insights:")
    st.markdown("""
        The map gives insights into how employees are distributed across the United States of America.  It shows that the majority of employees live in the 
        New England area, such as Massachusetts or Connecticut.  However, it also shows that there are employees spread throughout the United States.  Some 
        employees live on the west coast, while some live in the south and midwest.  This map suggests that the workforce allows remote, hybrid, and in person work.  
        Of course the people that live in the New England area probably do in person or hybrid work since they are grouped very close to each other.  However, I 
        cannot imagine someone living in Oregon commuting across the country everyday or some days every week for a job that resides on the east coast.
    """)

    st.header("Model Performance Ingishts:")
    st.markdown("""
        The feature importance chart tells us that the two most important features for predicting if an employee is active or voluntarily terminated are salary and 
        absences.  Indicating that salary and absences are super influential in predicting an employee's employment status.  However, the models performance metrics, 
        roc curve, and confusion matrix indicate that this is not a super reliable model.  The model does more than half the time classify correctly, but it is not 
        safe to say that the model is performing to a high standard.  This could be due to the limited amount of data inside the dataset, and the fact that there is 
        an imbalance among active and voluntarily terminated employees.  There are about 207 active employees and only 88 voluntarily terminated employees.  If you 
        look at the confusion matrix the imbalance can be seen with the largest number being true positive for active employees, and the smallest number being true 
        negative for voluntarily terminated employees.  This shows that the active value for employment status is dominating the voluntarily terminated value because 
        of the imbalance in values.
    """)

    st.header("Live Prediction Insights:")
    st.markdown("""
        Even though the model is not super reliable there is still the option to make live predictions.  The live prediction also shows the prediction probabilities 
        of being active versus voluntarily terminated.  
    """)

with tab7:
    st.header("About the App:")
    st.markdown("""
        Some things to consider about this app is that it is a great working example of what can come with real employee-level-HR data.  The data that is used in 
        this app is synthetic data, this is due to many of the features in the data would never be publicly available for a company or workforce.  Things like salary, 
        gender, marital status, or even cause of termination are features that are not publicly available to do a project on.  Thus, the synthetic data does provide just 
        enough reality to make a good working example of what a web application like this could become with real workforce data.  It is also worth noting that the random 
        forest classifier model could actually perform better with real world data and more balanced data than what was used.  So don’t just assume the model is useless 
        due to unreliable performance metrics, because it could be very useful with the right dataset.
    """)

    st.header("Modalities Used:")
    st.markdown("""
        I used a network visualization in order to view the hierarchical structure of the workforce.  The network also allows the users to see the department 
        each employee is in and who they report to.  I used untraditional text visualizations to learn insights on the employment overview in the workforce.  I say 
        untraditional due to the fact that the honest frequency charts are not looking at unigrams versus unigrams or bigrams versus bigrams.  However, they are 
        still honest frequency charts of texts just in an unconventional way of looking at any number of ngram texts versus any number of ngram texts.  I used map 
        visualizations to look at the geographic distributions of employees within the workforce.  Which gives insights on remote, hybrid, and in person work within 
        the workforce.
    """)