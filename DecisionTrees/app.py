import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np



st.set_page_config(
    page_title="Decision Tree Hyperparameter Explorer",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_data():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, iris.target_names, iris.feature_names

X_train, X_test, y_train, y_test, target_names, feature_names = load_data()

st.title(" Decision Tree Hyperparameter Explorer")
st.markdown("Use the sidebar to adjust the Decision Tree's hyperparameters and see the immediate impact on the decision boundary and complexity.")


with st.sidebar:
    st.header("Hyperparameter Tuning")

   
    criterion = st.radio(
        'Impurity',
        options=['gini', 'entropy'],
        index=0,
        help="The function to measure the quality of a split. 'gini' (Gini impurity) is faster, 'entropy' (Information Gain) can be slightly better."
    )
    
   
    splitter = st.radio(
        'Splitter',
        options=['best', 'random'],
        index=0,
        help="The strategy used to choose the split at each node. 'best' considers all features, 'random' considers a random subset."
    )

    # 3. Max Depth
    max_depth = st.slider(
        'Max Depth',
        min_value=1,
        max_value=10,
        value=3,
        step=1,
        help="The maximum depth of the tree. Limits overfitting."
    )

    # 4. Max Leaf Nodes
    max_leaf_nodes = st.slider(
        'Max Leaf Nodes',
        min_value=2,
        max_value=25,
        value=10,
        step=1,
        help="Grow a tree with max_leaf_nodes in best-first fashion. None means unlimited."
    )
    if max_leaf_nodes == 25:
        max_leaf_nodes_param = None
    else:
        max_leaf_nodes_param = max_leaf_nodes

    
    min_samples_split = st.slider(
        'Min Samples Split',
        min_value=2,
        max_value=100,
        value=2,
        step=1,
        help="The minimum number of samples required to split an internal node. Higher values prevent overfitting."
    )

    
    min_samples_leaf = st.slider(
        'Min Samples Leaf',
        min_value=1,
        max_value=10,
        value=1,
        step=1,
        help="The minimum number of samples required to be at a leaf node. Higher values prevent overfitting."
    )

    
    min_impurity_decrease = st.slider(
        'Min Impurity Decrease',
        min_value=0.0,
        max_value=0.5,
        value=0.0,
        step=0.01,
        help="A node will be split if this split results in a decrease of the impurity greater than or equal to this value."
    )


    st.header("Model Notes")
    st.markdown(
        """
        - **Dataset:** Iris ( 3 classes )
        - **Split:** 70% Train_Data / 30% Test_Data 
        - **Sampling:** Stratified
        - **Random State:** 42 (for reproducibility)
        """
    )


# --- Model Training and Evaluation Functions ---

@st.cache_resource
def train_and_evaluate(criterion, max_depth, min_samples_split, min_samples_leaf, max_leaf_nodes, min_impurity_decrease, splitter):
    """Trains a Decision Tree with given params and returns the model, accuracy, and confusion matrix."""
    ''' Ensure min_samples_split is not less than twice min_samples_leaf for valid trees'''
    
    min_samples_split_safe = max(min_samples_split, 2 * min_samples_leaf)

    dtc = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split_safe,
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        min_impurity_decrease=min_impurity_decrease,
        splitter=splitter, 
        random_state=42
    )
    dtc.fit(X_train, y_train)
    y_pred = dtc.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    return dtc, accuracy, cm



def plot_decision_boundary(model, X_train, y_train, feature_indices, top_2_features, title, accuracy):
    """Plots the decision boundary for a classifier using the two most important features."""
    
    # 1. Select only the top 2 features for visualization
    X_vis = X_train.iloc[:, feature_indices].values
    y_vis = y_train

    # 2. Define the mesh grid extent and step size
    h = .02 # Step size in the mesh
    x_min, x_max = X_vis[:, 0].min() - 0.5, X_vis[:, 0].max() + 0.5
    y_min, y_max = X_vis[:, 1].min() - 0.5, X_vis[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # 3. Prepare the full-dimensional grid for prediction
    X_full_mean = X_train.mean().values
    all_indices = list(range(len(feature_names)))
    other_indices = [i for i in all_indices if i not in feature_indices]

    # Create the prediction input grid (N features)
    X_grid = np.zeros((xx.ravel().shape[0], len(feature_names)))
    X_grid[:, feature_indices[0]] = xx.ravel()
    X_grid[:, feature_indices[1]] = yy.ravel()
    
    # Fill in the mean values for the remaining (non-plotted) features
    for idx in other_indices:
        X_grid[:, idx] = X_full_mean[idx]
        
    # 4. Predict the class for each point in the grid
    Z = model.predict(X_grid)

    # 5. Plotting
    Z = Z.reshape(xx.shape)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap_light = plt.cm.RdYlBu
    cmap_bold = plt.cm.RdYlBu
    
    # Plot the decision boundary/surface
    ax.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.8)

    # Plot the training points (colored by their true class)
    scatter = ax.scatter(X_vis[:, 0], X_vis[:, 1], c=y_vis, cmap=cmap_bold,
                       edgecolor='k', s=40, marker='o')

    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(top_2_features[0], fontsize=12)
    ax.set_ylabel(top_2_features[1], fontsize=12)
    
    ax.set_title(f'{title} (Test Accuracy: {accuracy:.4f})', fontsize=14)

    # Add legend
    legend1 = ax.legend(*scatter.legend_elements(),
                        loc="lower right", title="Classes")
    ax.add_artist(legend1)

    plt.close(fig) # Prevent Matplotlib from showing figure outside Streamlit
    return fig


# --- Train Custom Model ---
dtc_custom, acc_custom, cm_custom = train_and_evaluate(
    criterion, max_depth, min_samples_split, min_samples_leaf, max_leaf_nodes_param, min_impurity_decrease, splitter
)

# --- Train Full/Default Model for Comparison ---
dtc_full, acc_full, cm_full = train_and_evaluate(
    criterion='gini', max_depth=None, min_samples_split=2, min_samples_leaf=1, max_leaf_nodes=None, min_impurity_decrease=0.0, splitter='best'
)

# --- Feature Selection for Decision Boundary Plotting ---
# Get top 2 features based on custom model importance
importances_series = pd.Series(dtc_custom.feature_importances_, index=feature_names)
top_2_features = importances_series.sort_values(ascending=False).index[:2].tolist()
feature_indices = [feature_names.index(f) for f in top_2_features]

# --- Comparison Grid (Match Grid) ---

st.header("📊 Model Performance Comparison")

comparison_data = {
    'Model': ['Current Hyperparameters', 'Default (Full Tree)'],
    'Criterion': [criterion, 'gini (Default)'],
    'Splitter': [splitter, 'best (Default)'], # ADDED splitter here
    'Max Depth': [max_depth, 'No Limit (max)'],
    'Max Leaf Nodes': [max_leaf_nodes_param, 'No Limit (None)'],
    'Min Samples Split': [min_samples_split, 2],
    'Min Samples Leaf': [min_samples_leaf, 1],
    'Min Impurity Decrease': [min_impurity_decrease, 0.0],
    'Test Accuracy': [f'{acc_custom:.4f}', f'{acc_full:.4f}'],
    'Status': [
        f'{("High Bias/Underfit" if acc_custom < 0.90 else "Generalizing Well")}',
        f'{("High Variance/Overfit" if acc_full == 1.0 else "Generalizing Well")}' # Simple heuristic for full tree
    ]
}

df_comparison = pd.DataFrame(comparison_data)

# Custom styling for the dataframe
def highlight_max_acc(s):
    # s is a Series of strings (e.g., '0.9778'). Convert to float for max comparison.
    numeric_accuracies = s.astype(float)
    is_max = numeric_accuracies == numeric_accuracies.max()
    return ['background-color: #d1e7dd' if v else '' for v in is_max]

st.dataframe(
    # Apply styling only to the Test Accuracy column (subset=['Test Accuracy'])
    df_comparison.style.apply(
        highlight_max_acc, subset=['Test Accuracy'], axis=0
    ),
    use_container_width=True,
    hide_index=True
)

st.caption(f"A 'Full Tree' has no limit on its depth or leaf nodes. Decision boundaries are plotted using the two most important features: **{top_2_features[0]}** and **{top_2_features[1]}**.")




st.header(" Decision Boundaries (Mesh Grid)")
st.subheader(f"Using {top_2_features[0]} and {top_2_features[1]}")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Current Hyperparameters Boundary")
    
    # Plotting Decision Boundary for Custom Model
    fig_boundary_custom = plot_decision_boundary(
        dtc_custom, X_train, y_train, feature_indices, top_2_features, 
        "Current Model Decision Surface", acc_custom
    )
    st.pyplot(fig_boundary_custom, use_container_width=True)

with col2:
    st.subheader("Default (Full Tree) Boundary")

    # Plotting Decision Boundary for Full Model
    fig_boundary_full = plot_decision_boundary(
        dtc_full, X_train, y_train, feature_indices, top_2_features, 
        "Default (Full Tree) Decision Surface", acc_full
    )
    st.pyplot(fig_boundary_full, use_container_width=True)
    
# --- Feature Importance and Tree Visualization ---

st.header("Tree Structure and Feature Importance")

col3, col4 = st.columns(2)

with col3:
    st.subheader("Feature Importance (Current Model)")
    # Extract feature importances
    # importances_series is already calculated above, use it directly
    
    fig_feat, ax_feat = plt.subplots()
    importances_series.plot(kind='barh', ax=ax_feat, color='skyblue')
    ax_feat.set_title("Feature Importances")
    ax_feat.set_xlabel("Importance Score")
    st.pyplot(fig_feat, use_container_width=True)

with col4:
    st.subheader("Current Decision Tree Visualization")
    fig_tree = plt.figure(figsize=(15, max(5, max_depth * 2)))
    
    # Plot the tree
    plot_tree(
        dtc_custom,
        feature_names=feature_names,
        class_names=target_names,
        filled=True,
        rounded=True,
        max_depth=max_depth # Limit plotting depth to the user's setting
    )
    plt.title(f"Decision Tree (Max Depth: {max_depth})")
    st.pyplot(fig_tree, use_container_width=True)


st.markdown(
    """
    ---
    ### How to analyze the Decision Boundary:
    1.  **Complexity:** The 'Default (Full Tree)' boundary (right plot) is usually more complex, featuring many small, sharp, orthogonal partitions, indicating high variance and potential overfitting.
    2.  **Regularization:** The 'Current Hyperparameters' boundary (left plot) should be smoother and simpler (especially with a low `Max Depth`), showing better generalization (lower variance) but potentially higher bias.
    3.  **Accuracy vs. Boundary:** Observe if a simpler boundary (left) achieves similar or better test accuracy than the complex boundary (right). This suggests successful regularization.
    """
)
