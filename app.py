"""Gradio demo: predict Si etch depth (89 points) from the mean value of 31 process channels.
Model: PCA-assisted SVR (Jaeyun design: PCA keeps 95% variance, RBF-SVR per component, C=10, gamma=0.01),
trained on the 66 training wafers (lots 2-8). Run:  pip install gradio scikit-learn numpy matplotlib ; python app.py"""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, gradio as gr
from sklearn.decomposition import PCA
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

D = np.load("etch_model_data.npz"); Xtr, Ytr, names, pts = D["X_train"], D["Y_train"], list(D["channels"]), D["pts"]
sel = VarianceThreshold().fit(Xtr); sc = StandardScaler().fit(sel.transform(Xtr))
pca = PCA(n_components=0.95).fit(Ytr); Z = pca.transform(Ytr)
svrs = [SVR(C=10, gamma=0.01).fit(sc.transform(sel.transform(Xtr)), Z[:, k]) for k in range(Z.shape[1])]
lo, hi, mid = Xtr.min(0), Xtr.max(0), Xtr.mean(0)

def predict(*vals):
    x = np.array(vals, float)[None, :]
    a = sc.transform(sel.transform(x)); prof = pca.inverse_transform(np.column_stack([m.predict(a) for m in svrs]))[0]
    fig, ax = plt.subplots(figsize=(4.6, 4)); s = ax.scatter(pts[:, 0], pts[:, 1], c=prof, cmap="viridis", s=60)
    ax.add_patch(plt.Circle((0, 0), 100, fill=False, color="gray")); ax.set_aspect("equal"); ax.set(xlabel="X (mm)", ylabel="Y (mm)")
    fig.colorbar(s, label="predicted Si etch depth (µm)"); fig.tight_layout()
    cv = 100 * prof.std(ddof=1) / prof.mean()
    return fig, f"Mean depth {prof.mean():.2f} µm | min {prof.min():.2f} | max {prof.max():.2f} | CV {cv:.2f}%"

with gr.Blocks(title="Bosch etch depth predictor") as demo:
    gr.Markdown("### Bosch plasma etch: predicted Si etch depth from process-channel means\nDefaults are the training-wafer averages; sliders span the training range. Predictions outside that range are unreliable.")
    boxes = [gr.Slider(float(l), float(h), value=float(m), label=n) if h > l else gr.Number(float(m), label=n + " (constant in training)")
             for n, l, h, m in zip(names, lo, hi, mid)]
    btn = gr.Button("Predict"); plot = gr.Plot(); txt = gr.Textbox(label="Summary")
    btn.click(predict, boxes, [plot, txt])
if __name__ == "__main__":
    demo.launch()
