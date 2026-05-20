import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Iris Classification", layout="wide", page_icon="🌿")

# ── style custom ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* fond général */
    .stApp { background-color: #f5f7f2; }

    /* sidebar */
    [data-testid="stSidebar"] {
        background-color: #1e3a2f;
    }
    [data-testid="stSidebar"] * { color: #d4e8d0 !important; }

    /* titres */
    h1 { color: #1e3a2f !important; font-family: Georgia, serif; }
    h2, h3 { color: #2d5a3d !important; font-family: Georgia, serif; }

    /* cartes métriques */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border-left: 4px solid #2d5a3d;
        padding: 12px 16px;
        border-radius: 6px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }

    /* bouton */
    .stButton > button {
        background-color: #2d5a3d;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.5rem 2rem;
        font-size: 15px;
    }
    .stButton > button:hover {
        background-color: #1e3a2f;
        color: white;
    }

    /* expander */
    [data-testid="stExpander"] {
        background-color: #ffffff;
        border-radius: 6px;
        border: 1px solid #c8ddc0;
    }

    /* success */
    [data-testid="stAlert"] {
        background-color: #e8f5e2;
        border-left: 4px solid #2d5a3d;
        color: #1e3a2f;
    }
</style>
""", unsafe_allow_html=True)

# ── constantes ────────────────────────────────────────────────────────────────
FEATURES = ['sepal_length (cm)', 'sepal_width (cm)', 'petal_length (cm)', 'petal_width (cm)']
LABELS   = ['setosa', 'versicolor', 'virginica']
COLORS   = ['#5b8a5f', '#3a7ca5', '#c0714a']

# ── données ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(f=None):
    if f:
        return pd.read_csv(f)
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=FEATURES)
    df['espece'] = [LABELS[t] for t in iris.target]
    df['target'] = iris.target
    return df

# ── modèles ───────────────────────────────────────────────────────────────────
@st.cache_resource
def entrainer(df):
    X = df[FEATURES]
    y = df['target']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    modeles = {
        'Random Forest':         RandomForestClassifier(n_estimators=100, random_state=42),
        'Regression Logistique': LogisticRegression(max_iter=1000, random_state=42),
        'SVM':                   SVC(kernel='rbf', probability=True, random_state=42),
    }
    res = {}
    for nom, m in modeles.items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        cv   = cross_val_score(m, X, y, cv=5)
        res[nom] = {
            'modele': m, 'accuracy': accuracy_score(y_te, pred),
            'cv_mean': cv.mean(), 'cv_std': cv.std(),
            'y_test': y_te, 'y_pred': pred,
        }
    return res

# ── sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🌿 Iris ML")
st.sidebar.markdown("---")
fichier = st.sidebar.file_uploader("Charger un CSV", type=["csv"])
df  = load_data(fichier)
res = entrainer(df)
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["Données", "Modèles", "Prédiction"])
st.sidebar.markdown("---")
st.sidebar.markdown("*Projet Machine Learning*")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE DONNÉES
# ══════════════════════════════════════════════════════════════════════════════
if page == "Données":

    st.title("Exploration du dataset")
    st.markdown("Vue d'ensemble du jeu de données Iris utilisé pour l'entraînement.")
    st.markdown("")

    c1, c2, c3 = st.columns(3)
    c1.metric("Observations", len(df))
    c2.metric("Features", 4)
    c3.metric("Classes", 3)

    st.markdown("---")

    # tableau masqué
    with st.expander("📋 Voir les données brutes"):
        st.dataframe(df, use_container_width=True)

    with st.expander("📊 Statistiques descriptives"):
        st.dataframe(df[FEATURES].describe().round(3), use_container_width=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Répartition des espèces")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor('#f5f7f2')
        ax.set_facecolor('#f5f7f2')
        counts = df['espece'].value_counts()
        bars = ax.bar(counts.index, counts.values, color=COLORS, width=0.5, edgecolor='white', linewidth=1.5)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    str(val), ha='center', fontweight='bold', color='#1e3a2f')
        ax.set_ylabel("Nombre", color='#2d5a3d')
        ax.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("Corrélations")
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#f5f7f2')
        ax.set_facecolor('#f5f7f2')
        sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f",
                    cmap='YlGn', ax=ax, linewidths=0.5,
                    annot_kws={'size': 9})
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("Distribution par espèce")
    feat = st.selectbox("Feature à visualiser", FEATURES)
    fig, ax = plt.subplots(figsize=(9, 3))
    fig.patch.set_facecolor('#f5f7f2')
    ax.set_facecolor('#f5f7f2')
    for label, color in zip(LABELS, COLORS):
        ax.hist(df[df['espece'] == label][feat], bins=20,
                alpha=0.65, label=label, color=color, edgecolor='white')
    ax.set_xlabel(feat, color='#2d5a3d')
    ax.set_ylabel("Fréquence", color='#2d5a3d')
    ax.spines[['top','right']].set_visible(False)
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE MODÈLES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Modèles":

    st.title("Comparaison des modèles")
    st.markdown("Trois algorithmes entraînés et évalués sur le même split 80/20.")
    st.markdown("---")

    # tableau performances masqué
    meilleur = max(res, key=lambda k: res[k]['cv_mean'])
    st.success(f"Meilleur modèle : **{meilleur}** — CV Mean = {res[meilleur]['cv_mean']:.4f}")

    with st.expander("📋 Voir le tableau des performances"):
        rows = [{"Modèle": nom, "Accuracy": round(r['accuracy'],4),
                 "CV Mean": round(r['cv_mean'],4), "CV Std": round(r['cv_std'],4)}
                for nom, r in res.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("Matrices de confusion")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.patch.set_facecolor('#f5f7f2')
    for ax, (nom, r) in zip(axes, res.items()):
        ax.set_facecolor('#f5f7f2')
        cm = confusion_matrix(r['y_test'], r['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlGn', ax=ax,
                    xticklabels=LABELS, yticklabels=LABELS, linewidths=0.5)
        ax.set_title(f"{nom}\nAcc = {r['accuracy']:.3f}", color='#1e3a2f', fontweight='bold')
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")

    with st.expander("📋 Rapport de classification détaillé"):
        choix = st.selectbox("Choisir un modèle", list(res.keys()))
        r = res[choix]
        report = classification_report(r['y_test'], r['y_pred'], target_names=LABELS, output_dict=True)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

    st.subheader("Importance des variables — Random Forest")
    rf = res['Random Forest']['modele']
    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor('#f5f7f2')
    ax.set_facecolor('#f5f7f2')
    colors_bar = ['#2d5a3d' if v == max(rf.feature_importances_) else '#8ab89a'
                  for v in rf.feature_importances_]
    ax.barh(FEATURES, rf.feature_importances_, color=colors_bar, edgecolor='white')
    ax.set_xlabel("Importance", color='#2d5a3d')
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE PRÉDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Prédiction":

    st.title("Prédiction interactive")
    st.markdown("Entrez les mesures d'une fleur pour obtenir une classification.")
    st.markdown("---")

    modele_choisi = st.selectbox("Modèle à utiliser", list(res.keys()))
    m = res[modele_choisi]['modele']

    st.markdown("")
    col1, col2 = st.columns(2)
    with col1:
        sl = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
        sw = st.slider("Sepal width (cm)",  1.5, 5.0, 3.0, 0.1)
    with col2:
        pl = st.slider("Petal length (cm)", 1.0, 7.0, 4.0, 0.1)
        pw = st.slider("Petal width (cm)",  0.1, 2.5, 1.2, 0.1)

    st.markdown("")
    if st.button("Lancer la prédiction"):
        x     = np.array([[sl, sw, pl, pw]])
        pred  = m.predict(x)[0]
        proba = m.predict_proba(x)[0]
        espece = LABELS[pred]
        color  = COLORS[pred]

        st.markdown(f"""
        <div style='background-color:#ffffff; border-left:5px solid {color};
                    padding:16px 24px; border-radius:8px; margin:16px 0;
                    box-shadow: 0 2px 6px rgba(0,0,0,0.08)'>
            <span style='font-size:13px; color:#666'>Espèce prédite</span><br>
            <span style='font-size:28px; font-weight:bold; color:{color};
                         font-family:Georgia'>{espece.upper()}</span>
        </div>
        """, unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(6, 3))
        fig.patch.set_facecolor('#f5f7f2')
        ax.set_facecolor('#f5f7f2')
        bar_colors = [COLORS[i] if i == pred else '#d0ddd0' for i in range(3)]
        bars = ax.bar(LABELS, proba, color=bar_colors, edgecolor='white', width=0.5)
        for bar, val in zip(bars, proba):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', fontweight='bold', color='#1e3a2f')
        ax.set_ylim(0, 1.2)
        ax.set_ylabel("Probabilité")
        ax.set_title("Probabilités par classe", color='#1e3a2f')
        ax.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

        with st.expander("📋 Détail des mesures saisies"):
            recap = pd.DataFrame({"Feature": FEATURES, "Valeur": [sl, sw, pl, pw]})
            st.dataframe(recap, hide_index=True, use_container_width=True)
