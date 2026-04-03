from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

app = Flask(__name__)

# ─── Load & Train Model ───────────────────────────────────────────────
df = pd.read_csv(r"D:\AIML_PROJECTS\skin_predictor\Imputed.csv")

le_sex  = LabelEncoder()
le_anat = LabelEncoder()
le_tbp  = LabelEncoder()

df["sex_enc"]    = le_sex.fit_transform(df["sex"].astype(str))
df["anatom_enc"] = le_anat.fit_transform(df["anatom_site_general"].astype(str))
df["tbp_enc"]    = le_tbp.fit_transform(df["tbp_tile_type"].astype(str))

x = df[["sex_enc", "anatom_enc", "clin_size_long_diam_mm", "tbp_enc"]]
y = df["age_approx"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

# ─── Dropdown options ─────────────────────────────────────────────────
sex_options  = sorted(df["sex"].dropna().unique().tolist())
anat_options = sorted(df["anatom_site_general"].dropna().unique().tolist())
tbp_options  = sorted(df["tbp_tile_type"].dropna().unique().tolist())

# ─── Routes ──────────────────────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            sex    = request.form["sex"]
            anatom = request.form["anatom"]
            size   = float(request.form["size"])
            tbp    = request.form["tbp"]

            sex_enc  = le_sex.transform([sex])[0]
            anat_enc = le_anat.transform([anatom])[0]
            tbp_enc  = le_tbp.transform([tbp])[0]

            inp = np.array([[sex_enc, anat_enc, size, tbp_enc]])
            prediction = round(model.predict(inp)[0], 1)

        except Exception as e:
            error = f"Error: {str(e)}"

    return render_template("index.html",
                           sex_options=sex_options,
                           anat_options=anat_options,
                           tbp_options=tbp_options,
                           prediction=prediction,
                           error=error)

if __name__ == "__main__":
    app.run(debug=True)