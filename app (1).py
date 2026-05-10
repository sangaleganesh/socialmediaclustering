import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples

import io, os, warnings
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Social Media User Clustering",
    page_icon="📊",
    layout="wide"
)

# ── Professional Light Theme CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* ── Background ── */
    .stApp {
        background: #F5F7FA;
    }

    /* ── Hero Banner ── */
    .hero-banner {
        background: linear-gradient(135deg, #1B4F72 0%, #2E86C1 60%, #1A5276 100%);
        border-radius: 20px;
        padding: 52px 40px;
        text-align: center;
        margin-bottom: 32px;
        box-shadow: 0 8px 32px rgba(43, 108, 176, 0.18);
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -60px; right: -60px;
        width: 220px; height: 220px;
        background: rgba(255,255,255,0.06);
        border-radius: 50%;
    }
    .hero-banner::after {
        content: '';
        position: absolute;
        bottom: -40px; left: -40px;
        width: 160px; height: 160px;
        background: rgba(255,255,255,0.04);
        border-radius: 50%;
    }
    .hero-title {
        font-family: 'DM Serif Display', serif;
        font-size: 2.8rem;
        font-weight: 400;
        color: #FFFFFF;
        margin: 0 0 10px 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: rgba(255,255,255,0.78);
        margin: 0 0 24px 0;
        font-weight: 300;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.3);
        color: #FFFFFF;
        padding: 5px 16px;
        border-radius: 30px;
        font-size: 0.82rem;
        margin: 4px;
        font-weight: 500;
        backdrop-filter: blur(4px);
    }

    /* ── Section Header ── */
    .section-header {
        background: #FFFFFF;
        border-left: 5px solid #2E86C1;
        border-radius: 0 12px 12px 0;
        padding: 14px 22px;
        margin: 28px 0 18px 0;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    }
    .section-header h3 {
        color: #1B2A3B;
        margin: 0;
        font-size: 1.15rem;
        font-weight: 600;
    }
    .section-header p {
        color: #6B7C93;
        margin: 3px 0 0 0;
        font-size: 0.85rem;
    }

    /* ── Info Cards ── */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E3EBF6;
        border-radius: 16px;
        padding: 28px 22px;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.05);
        transition: box-shadow 0.2s;
    }
    .info-card:hover { box-shadow: 0 6px 24px rgba(46,134,193,0.13); }
    .info-card .icon { font-size: 2.2rem; margin-bottom: 12px; }
    .info-card h4 { color: #1B2A3B; margin: 0 0 8px 0; font-size: 1rem; font-weight: 600; }
    .info-card p  { color: #6B7C93; margin: 0; font-size: 0.88rem; line-height: 1.6; }

    /* ── Metrics ── */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E3EBF6;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetric"] label {
        color: #6B7C93 !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #1B2A3B !important;
        font-weight: 700 !important;
    }

    /* ── Download Button ── */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #1B4F72, #2E86C1) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 10px 28px !important;
        width: 100%;
        box-shadow: 0 4px 14px rgba(46,134,193,0.3) !important;
    }

    /* ── Dataframe ── */
    .stDataFrame {
        border-radius: 12px !important;
        overflow: hidden;
        border: 1px solid #E3EBF6 !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    /* ── File Uploader ── */
    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 2px dashed #AEC6E8;
        border-radius: 14px;
        padding: 20px;
    }

    /* ── Footer ── */
    .footer {
        background: linear-gradient(135deg, #1B4F72 0%, #2E86C1 100%);
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        margin-top: 44px;
        box-shadow: 0 4px 24px rgba(46,134,193,0.18);
    }
    .footer .dev-name {
        color: #FFFFFF;
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 0.3px;
    }
    .footer .dev-sub {
        color: rgba(255,255,255,0.72);
        font-size: 0.84rem;
        margin-top: 5px;
    }

    /* ── Success / Info boxes ── */
    .stSuccess {
        background: #EAF6EE !important;
        border-left: 4px solid #27AE60 !important;
        border-radius: 8px !important;
        color: #1B5E34 !important;
    }
    .stInfo {
        background: #EBF5FB !important;
        border-left: 4px solid #2E86C1 !important;
        border-radius: 8px !important;
    }

    /* ── Divider ── */
    hr { border-color: #E3EBF6 !important; }
</style>
""", unsafe_allow_html=True)

# ── Plot Theme (Professional Light) ───────────────────────────────────────────
PALETTE = [
    "#2E86C1",  # Deep Sky Blue
    "#E74C3C",  # Crimson Red
    "#27AE60",  # Emerald Green
    "#F39C12",  # Amber
    "#8E44AD",  # Purple
    "#16A085",  # Teal
    "#D35400",  # Burnt Orange
    "#2980B9",  # Steel Blue
]

BG     = "#FFFFFF"
CARD   = "#F5F7FA"
ACCENT = "#2E86C1"
TEXT   = "#1B2A3B"
SUBTEXT = "#6B7C93"
GRID   = "#DDE6F0"
BORDER = "#C8DCF0"

plt.rcParams.update({
    "figure.facecolor":   BG,
    "axes.facecolor":     CARD,
    "axes.edgecolor":     BORDER,
    "axes.labelcolor":    TEXT,
    "xtick.color":        SUBTEXT,
    "ytick.color":        SUBTEXT,
    "text.color":         TEXT,
    "grid.color":         GRID,
    "grid.alpha":         0.7,
    "axes.grid":          True,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "font.family":        "DejaVu Sans",
    "font.size":          11,
    "axes.titlepad":      14,
    "savefig.dpi":        180,
    "savefig.bbox":       "tight",
    "savefig.facecolor":  BG,
})

os.makedirs("clustering_outputs", exist_ok=True)

# ── Assign User Type ───────────────────────────────────────────────────────────
def assign_user_type(row, cluster_profiles):
    followers      = row['followers']
    avg_likes      = row['avg_likes']
    avg_comments   = row['avg_comments']
    avg_engagement = row['avg_engagement']
    post_count     = row['post_count']

    if post_count <= 2 and avg_engagement < cluster_profiles['avg_engagement'].quantile(0.25):
        return "😴 Inactive User"
    if post_count >= cluster_profiles['post_count'].quantile(0.75):
        return "📅 Daily User"
    if followers >= 15000:
        return "🌟 Mega Influencer" if avg_engagement >= cluster_profiles['avg_engagement'].median() else "📢 Celebrity / Brand"
    elif followers >= 8000:
        return "🔥 Power User" if avg_likes >= cluster_profiles['avg_likes'].median() else "📈 Growing Creator"
    elif followers >= 5000:
        return "💬 Community Builder" if avg_comments >= cluster_profiles['avg_comments'].median() else "⭐ Rising Star"
    else:
        return "💡 Niche Creator" if avg_likes >= cluster_profiles['avg_likes'].median() else "📱 Casual User"

# ══════════════════════════════════════════════════════════════════════════════
#  HERO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">📊 Social Media User Clustering</div>
    <div class="hero-subtitle">Intelligent user segmentation using K-Means clustering &amp; PCA dimensionality reduction</div>
    <span class="hero-badge">🤖 K-Means++</span>
    <span class="hero-badge">📉 PCA Analysis</span>
    <span class="hero-badge">📊 Silhouette Scoring</span>
    <span class="hero-badge">👥 10 User Types</span>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TASK 1 — UPLOAD
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header"><h3>📁 Task 1 — Upload &amp; Load Dataset</h3><p>Upload your Instagram Analytics CSV file to begin analysis</p></div>', unsafe_allow_html=True)

uploaded = st.file_uploader("Upload Instagram Analytics CSV file", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(io.BytesIO(uploaded.read()))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Posts",       f"{len(df):,}")
    c2.metric("Unique Accounts",   f"{df['account_id'].nunique():,}")
    c3.metric("Total Features",    f"{df.shape[1]}")
    c4.metric("Missing Values",    f"{df.isnull().sum().sum()}")

    st.markdown("**Dataset Preview**")
    st.dataframe(df.head(), use_container_width=True)

    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Data Types & Missing Values**")
        st.dataframe(pd.DataFrame({
            'Data Type': df.dtypes, 'Missing': df.isnull().sum(),
            'Missing %': (df.isnull().mean()*100).round(2), 'Unique': df.nunique()
        }), use_container_width=True)
    with cb:
        st.markdown("**Descriptive Statistics**")
        st.dataframe(df.describe().T.round(3), use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  TASK 2 — FEATURE ENGINEERING
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<div class="section-header"><h3>🧹 Task 2 — Data Cleaning, Feature Engineering &amp; Scaling</h3><p>User-level aggregation, StandardScaler normalization, and PCA decomposition</p></div>', unsafe_allow_html=True)

    st.markdown("**Step 2.1 — User-level Aggregation**")
    user_df = df.groupby('account_id').agg(
        followers        = ('follower_count',           'first'),
        avg_likes        = ('likes',                    'mean'),
        avg_comments     = ('comments',                 'mean'),
        avg_shares       = ('shares',                   'mean'),
        avg_saves        = ('saves',                    'mean'),
        post_count       = ('post_id',                  'count'),
        avg_engagement   = ('engagement_rate',          'mean'),
        followers_gained = ('followers_gained',         'mean'),
        avg_reach        = ('reach',                    'mean'),
        avg_impressions  = ('impressions',              'mean'),
        viral_rate       = ('performance_bucket_label', lambda x: (x == 'viral').mean()),
    ).reset_index()

    st.success(f"✅ User profiles created: **{user_df.shape[0]} unique accounts** | **{len(user_df.columns)-1} features**")
    st.dataframe(user_df.round(2), use_container_width=True)

    st.markdown("**Step 2.2 — Standard Scaling**")
    cluster_features = ['followers','avg_likes','avg_comments','avg_shares',
                        'avg_saves','post_count','avg_engagement','avg_reach','viral_rate']
    X        = user_df[cluster_features].values
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cs1, cs2, cs3 = st.columns(3)
    cs1.metric("Raw Shape",    f"{X.shape[0]} × {X.shape[1]}")
    cs2.metric("Scaled Mean",  f"{X_scaled.mean():.6f}")
    cs3.metric("Scaled Std",   f"{X_scaled.std():.6f}")

    st.markdown("**Step 2.3 — PCA Decomposition**")
    pca2     = PCA(n_components=2, random_state=42); X_pca2 = pca2.fit_transform(X_scaled)
    pca3     = PCA(n_components=3, random_state=42); X_pca3 = pca3.fit_transform(X_scaled)
    pca_full = PCA(random_state=42).fit(X_scaled)

    cp1, cp2 = st.columns(2)
    cp1.metric("PCA 2D Variance", f"{pca2.explained_variance_ratio_.sum():.2%}")
    cp2.metric("PCA 3D Variance", f"{pca3.explained_variance_ratio_.sum():.2%}")
    st.success("✅ Preprocessing complete — Data is ready for clustering")

    # ══════════════════════════════════════════════════════════════════════════
    #  TASK 3 — K-MEANS
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<div class="section-header"><h3>🤖 Task 3 — K-Means Clustering</h3><p>Grid search over k=2..10 using K-Means++ (n_init=20, max_iter=500)</p></div>', unsafe_allow_html=True)

    K_RANGE = range(2, 11)
    inertias, sil_scores, km_models, grid_rows = [], [], {}, []

    for k in K_RANGE:
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, max_iter=500, random_state=42)
        km.fit(X_scaled)
        sc = silhouette_score(X_scaled, km.labels_)
        inertias.append(km.inertia_)
        sil_scores.append(sc)
        km_models[k] = km
        grid_rows.append({"k": k, "Inertia": round(km.inertia_, 2), "Silhouette Score": round(sc, 4)})

    st.markdown("**K-Means Grid Search Results**")
    st.dataframe(pd.DataFrame(grid_rows), use_container_width=True)

    best_k  = list(K_RANGE)[np.argmax(sil_scores)]
    kmeans  = km_models[best_k]
    labels  = kmeans.labels_
    user_df["cluster"] = labels
    st.success(f"✅ Optimal k = **{best_k}** (Silhouette Score = `{max(sil_scores):.4f}`)")

    user_df['user_type'] = user_df.apply(lambda row: assign_user_type(row, user_df), axis=1)

    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("**Cluster Summary (Mean per Cluster)**")
        st.dataframe(user_df.groupby("cluster")[['followers','avg_likes','avg_comments','avg_shares','avg_engagement','viral_rate']].mean().round(2), use_container_width=True)
    with cc2:
        st.markdown("**Cluster Size Distribution**")
        sizes = user_df["cluster"].value_counts().sort_index().reset_index()
        sizes.columns = ["Cluster", "Count"]
        sizes["Percentage"] = (sizes["Count"] / len(user_df) * 100).round(1).astype(str) + "%"
        st.dataframe(sizes, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  TASK 4 — EVALUATION
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<div class="section-header"><h3>📏 Task 4 — Evaluation: Elbow Method &amp; Silhouette Analysis</h3><p>Quantitative assessment of clustering quality</p></div>', unsafe_allow_html=True)

    overall_sil = silhouette_score(X_scaled, labels)
    sil_samples = silhouette_samples(X_scaled, labels)
    st.metric("Overall Silhouette Score", f"{overall_sil:.4f}")

    sil_rows = [{"Cluster": c, "Size": len(sil_samples[labels==c]),
                 "Silhouette Mean": round(sil_samples[labels==c].mean(), 4),
                 "Silhouette Std":  round(sil_samples[labels==c].std(),  4)} for c in range(best_k)]
    st.dataframe(pd.DataFrame(sil_rows), use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  TASK 5 — VISUALISATIONS
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<div class="section-header"><h3>📊 Task 5 — Research-Grade Visualisations</h3><p>8 publication-quality figures for comprehensive cluster analysis</p></div>', unsafe_allow_html=True)

    colors = [PALETTE[i % len(PALETTE)] for i in range(best_k)]

    # ── Figure 1 ──
    st.subheader("Figure 1 — Optimal Cluster Selection")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Fig 1 — Elbow Method & Silhouette Analysis", fontsize=13,
                 fontweight="bold", color=TEXT, y=1.02)

    ax = axes[0]
    ax.plot(list(K_RANGE), inertias, "o-", color=ACCENT, lw=2.5, ms=9,
            markerfacecolor="white", markeredgewidth=2.5, markeredgecolor=ACCENT)
    ax.axvline(best_k, color="#E74C3C", lw=2, ls="--", label=f"Optimal k={best_k}")
    ax.fill_between(list(K_RANGE), inertias, alpha=0.08, color=ACCENT)
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Inertia (Within-cluster SSE)", fontsize=11)
    ax.set_title("(a) Elbow Method", fontsize=12, fontweight="bold", color=TEXT)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=10)
    ax.set_xticks(list(K_RANGE))

    ax = axes[1]
    ax.plot(list(K_RANGE), sil_scores, "s-", color="#27AE60", lw=2.5, ms=9,
            markerfacecolor="white", markeredgewidth=2.5, markeredgecolor="#27AE60")
    ax.axvline(best_k, color="#E74C3C", lw=2, ls="--",
               label=f"Best k={best_k} ({max(sil_scores):.3f})")
    ax.fill_between(list(K_RANGE), sil_scores, alpha=0.08, color="#27AE60")
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Silhouette Score", fontsize=11)
    ax.set_title("(b) Silhouette Score vs k", fontsize=12, fontweight="bold", color=TEXT)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=10)
    ax.set_xticks(list(K_RANGE))
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Figure 2 ──
    st.subheader("Figure 2 — Per-Sample Silhouette Plot")
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    y_lower = 10
    for c in range(best_k):
        vals    = np.sort(sil_samples[labels == c])
        size    = vals.shape[0]
        y_upper = y_lower + size
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         facecolor=colors[c], alpha=0.85, edgecolor="none")
        ax.text(-0.06, y_lower + size/2, f"C{c}", color=colors[c],
                fontsize=10, va="center", fontweight="bold")
        y_lower = y_upper + 12
    ax.axvline(overall_sil, color=TEXT, lw=2.0, ls="--",
               label=f"Avg Silhouette = {overall_sil:.3f}")
    ax.set_xlabel("Silhouette Coefficient", fontsize=11)
    ax.set_ylabel("Cluster Samples", fontsize=11)
    ax.set_title(f"Fig 2 — Per-Sample Silhouette Plot (k={best_k})",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=10)
    ax.set_yticks([])
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Figure 3 ──
    st.subheader("Figure 3 — K-Means Clusters in PCA Space")
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    for c in range(best_k):
        mask = labels == c
        ax.scatter(X_pca2[mask,0], X_pca2[mask,1],
                   c=colors[c], s=120, alpha=0.85, edgecolors="white",
                   linewidths=0.8, label=f"Cluster {c} (n={mask.sum()})", zorder=3)
    centroids_pca = pca2.transform(kmeans.cluster_centers_)
    ax.scatter(centroids_pca[:,0], centroids_pca[:,1],
               c=TEXT, s=280, marker="*", zorder=5, label="Centroids",
               edgecolors=ACCENT, linewidths=1.5)
    for i, acc_id in enumerate(user_df['account_id']):
        ax.annotate(f"#{acc_id}", (X_pca2[i,0], X_pca2[i,1]),
                    textcoords="offset points", xytext=(6,4),
                    fontsize=8, color=SUBTEXT, alpha=0.75)
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]:.1%} variance)", fontsize=11)
    ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]:.1%} variance)", fontsize=11)
    ax.set_title("Fig 3 — K-Means Clusters in PCA Space (2D Projection)",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BORDER, markerscale=1.2, fontsize=10)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Figure 4 & 5 ──
    type_colors  = {ut: PALETTE[i % len(PALETTE)] for i, ut in enumerate(user_df['user_type'].unique())}
    unique_types = user_df['user_type'].unique()

    st.subheader("Figure 4 — Followers vs Average Likes (by User Type)")
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor(BG); ax.set_facecolor(CARD)
    for ut in unique_types:
        mask   = user_df['user_type'] == ut
        subset = user_df[mask]
        ax.scatter(subset['followers'], subset['avg_likes'],
                   c=type_colors[ut], s=200, alpha=0.9,
                   edgecolors='white', linewidths=0.8, label=ut, zorder=3)
        for _, row in subset.iterrows():
            ax.annotate(f"#{int(row['account_id'])}",
                        (row['followers'], row['avg_likes']),
                        textcoords="offset points", xytext=(7,5),
                        fontsize=8, color=SUBTEXT, alpha=0.8)
    ax.axhline(user_df['avg_likes'].mean(),    color=SUBTEXT, lw=1, ls='--', alpha=0.5, label="Global Mean")
    ax.axvline(user_df['followers'].mean(),    color=SUBTEXT, lw=1, ls='--', alpha=0.5)
    ax.set_xlabel("Followers Count", fontsize=11)
    ax.set_ylabel("Average Likes per Post", fontsize=11)
    ax.set_title("Fig 4 — Followers vs Average Likes (User Type Coloured)",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.subheader("Figure 5 — Average Comments vs Engagement Rate (by User Type)")
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor(BG); ax.set_facecolor(CARD)
    for ut in unique_types:
        mask   = user_df['user_type'] == ut
        subset = user_df[mask]
        ax.scatter(subset['avg_comments'], subset['avg_engagement'],
                   c=type_colors[ut], s=200, alpha=0.9,
                   edgecolors='white', linewidths=0.8, label=ut, zorder=3)
        for _, row in subset.iterrows():
            ax.annotate(f"#{int(row['account_id'])}",
                        (row['avg_comments'], row['avg_engagement']),
                        textcoords="offset points", xytext=(5,4),
                        fontsize=8, color=SUBTEXT, alpha=0.8)
    ax.set_xlabel("Average Comments per Post", fontsize=11)
    ax.set_ylabel("Average Engagement Rate", fontsize=11)
    ax.set_title("Fig 5 — Comments vs Engagement Rate (User Type Coloured)",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Figure 6 ──
    st.subheader("Figure 6 — User Type Distribution")
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(CARD)
    type_counts = user_df['user_type'].value_counts()
    bar_colors  = [type_colors.get(t, ACCENT) for t in type_counts.index]
    bars = ax.bar(type_counts.index, type_counts.values,
                  color=bar_colors, edgecolor="white", linewidth=1.2,
                  width=0.6, zorder=3)
    for bar, val in zip(bars, type_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                str(val), ha='center', va='bottom',
                color=TEXT, fontsize=11, fontweight='bold')
    ax.set_xlabel("User Type", fontsize=11)
    ax.set_ylabel("Number of Users", fontsize=11)
    ax.set_title("Fig 6 — User Type Distribution",
                 fontsize=13, fontweight="bold", color=TEXT)
    plt.xticks(rotation=28, ha='right', fontsize=10)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Figure 7 ──
    st.subheader("Figure 7 — Normalised Feature Heatmap per Cluster")
    heat_feats = ['followers','avg_likes','avg_comments','avg_shares','avg_engagement','viral_rate']
    hm   = user_df.groupby("cluster")[heat_feats].mean()
    hm_n = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor(BG)
    sns.heatmap(hm_n, ax=ax, cmap="Blues", annot=True, fmt=".2f",
                linewidths=0.8, linecolor="#FFFFFF",
                xticklabels=['Followers','Likes','Comments','Shares','Engagement','Viral %'],
                yticklabels=[f"Cluster {c}" for c in range(best_k)],
                cbar_kws={"shrink": 0.8})
    ax.set_title("Fig 7 — Normalised Feature Heatmap per Cluster",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.tick_params(colors=TEXT, labelsize=10)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Figure 8 ──
    st.subheader("Figure 8 — PCA Scree Plot")
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = len(pca_full.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(CARD)
    ax.bar(range(1, n_comp+1), pca_full.explained_variance_ratio_,
           color=ACCENT, alpha=0.72, label="Individual Variance", zorder=2)
    ax.plot(range(1, n_comp+1), cumvar, "o--", color="#E74C3C",
            lw=2.2, ms=6, label="Cumulative Variance", zorder=3)
    ax.axhline(0.90, color="#27AE60", lw=1.8, ls=":", label="90% Threshold", zorder=1)
    n90 = np.argmax(cumvar >= 0.90) + 1
    ax.axvline(n90, color="#27AE60", lw=1.2, ls="--", alpha=0.6)
    ax.text(n90 + 0.2, 0.5, f"{n90} PCs\n→ 90% var", color="#27AE60", fontsize=9)
    ax.set_xlabel("Principal Component", fontsize=11)
    ax.set_ylabel("Explained Variance Ratio", fontsize=11)
    ax.set_title("Fig 8 — PCA Scree Plot (Feature Dimensionality Analysis)",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=10)
    ax.set_xlim(0.5, n_comp + 0.5)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ══════════════════════════════════════════════════════════════════════════
    #  USER TYPE RESULTS
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<div class="section-header"><h3>👥 User Classification Results</h3><p>User types assigned based on Followers · Likes · Comments · Activity</p></div>', unsafe_allow_html=True)

    st.markdown("**Summary by User Type**")
    st.dataframe(user_df.groupby('user_type').agg(
        Count          = ('account_id',    'count'),
        Avg_Followers  = ('followers',     'mean'),
        Avg_Likes      = ('avg_likes',     'mean'),
        Avg_Comments   = ('avg_comments',  'mean'),
        Avg_Shares     = ('avg_shares',    'mean'),
        Avg_Engagement = ('avg_engagement','mean')
    ).round(1).sort_values('Avg_Followers', ascending=False), use_container_width=True)

    st.markdown("**Individual User Classification**")
    display_df = user_df[['account_id','user_type','cluster','followers',
                           'avg_likes','avg_comments','avg_shares','avg_engagement']].copy()
    display_df.columns = ['Account ID','User Type','Cluster','Followers',
                          'Avg Likes','Avg Comments','Avg Shares','Avg Engagement']
    display_df = display_df.sort_values('Followers', ascending=False).round(2)
    st.dataframe(display_df, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    #  FINAL SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<div class="section-header"><h3>📋 Final Results Summary</h3><p>Complete overview of the clustering analysis</p></div>', unsafe_allow_html=True)

    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Total Posts",      f"{len(df):,}")
    r2.metric("Unique Accounts",  f"{user_df.shape[0]}")
    r3.metric("Optimal Clusters", f"k = {best_k}")
    r4.metric("Silhouette Score", f"{overall_sil:.4f}")
    r5.metric("PCA 2D Variance",  f"{pca2.explained_variance_ratio_.sum():.2%}")

    st.markdown("**User Type Breakdown**")
    breakdown = [
        {
            "User Type":      ut,
            "Count":          count,
            "% of Users":     f"{count/len(user_df)*100:.1f}%",
            "Avg Followers":  f"{user_df[user_df['user_type']==ut]['followers'].mean():,.0f}",
            "Avg Likes":      f"{user_df[user_df['user_type']==ut]['avg_likes'].mean():.1f}",
            "Avg Comments":   f"{user_df[user_df['user_type']==ut]['avg_comments'].mean():.1f}",
            "Avg Engagement": f"{user_df[user_df['user_type']==ut]['avg_engagement'].mean():.4f}",
        }
        for ut, count in user_df['user_type'].value_counts().items()
    ]
    st.dataframe(pd.DataFrame(breakdown), use_container_width=True)

    # ── Download ──
    st.markdown("---")
    st.subheader("💾 Download Results")
    st.download_button(
        "⬇️ Download user_types.csv",
        display_df.to_csv(index=False).encode('utf-8'),
        "user_types.csv",
        "text/csv"
    )

# ── Welcome Screen ─────────────────────────────────────────────────────────────
else:
    st.info("👆 Upload your Instagram Analytics CSV file above to begin the analysis.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="info-card"><div class="icon">🤖</div><h4>K-Means Clustering</h4><p>Automatically groups users based on engagement patterns using K-Means++ with optimal k selection via Silhouette scoring.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="info-card"><div class="icon">👥</div><h4>10 User Types</h4><p>Classifies users into Mega Influencer, Daily User, Inactive User, Power User, Rising Star, and more.</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="info-card"><div class="icon">📊</div><h4>8 Research Figures</h4><p>Publication-grade visualisations — Elbow, Silhouette, PCA Scatter, Heatmap, Scree Plot and more.</p></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Required CSV Columns:**")
    st.dataframe(pd.DataFrame({
        "Column Name":   ["account_id","post_id","follower_count","likes","comments","shares",
                          "saves","engagement_rate","followers_gained","reach","impressions",
                          "performance_bucket_label"],
        "Description":   ["Unique user identifier","Post identifier","Total followers",
                          "Likes per post","Comments per post","Shares per post",
                          "Saves per post","Engagement rate (0–1)","Followers gained per post",
                          "Post reach","Post impressions","Performance label (e.g. 'viral')"]
    }), use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div class="footer">
    <div style="font-size:1.8rem; margin-bottom:8px;">📊</div>
    <div class="dev-name">Developed by @Ganesh Sangle</div>
    <div class="dev-sub">Social Media User Clustering · K-Means++ · PCA · Silhouette Analysis</div>
    <div style="margin-top:12px; color:rgba(255,255,255,0.45); font-size:0.78rem;">
        Built with Streamlit · scikit-learn · matplotlib · seaborn
    </div>
</div>
""", unsafe_allow_html=True)
