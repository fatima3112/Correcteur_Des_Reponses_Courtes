"""Projet 3 : convertit collecte_donnees_projet3.xlsx -> donnees.jsonl + découpage 140/20/80.
Usage : python preparer_donnees.py [fichier.xlsx]
Dépendances : pandas, openpyxl, scikit-learn
"""
import sys, json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score

SEED = 42
CATS = ["correcte", "incomplète", "partiellement fausse", "incorrecte", "hors sujet"]
fichier = sys.argv[1] if len(sys.argv) > 1 else "donnees_projet3_final.xlsx"

df = pd.read_excel(fichier, sheet_name="Données", dtype=object)
df = df.where(df.notna(), None)
vide = lambda v: v is None or pd.isna(v) or (isinstance(v, str) and v.strip() == "")
nett = lambda v: None if vide(v) else str(v).strip()

# 1. Lignes remplies seulement
df = df[~df["texte"].apply(vide)].copy()
print(f"{len(df)} lignes remplies")

# 2. Vérifications
erreurs = []
for _, r in df.iterrows():
    i = r["id"]
    if r["categorie"] not in CATS: erreurs.append((i, "catégorie invalide"))
    if vide(r["question"]) or vide(r["reference"]): erreurs.append((i, "question/référence vide"))
    if vide(r["note_sur_4"]) or int(r["note_sur_4"]) not in range(5): erreurs.append((i, "note_sur_4 manquante ou hors 0-4"))
    if vide(r["difficile"]) or vide(r["langue"]): erreurs.append((i, "difficile/langue manquant"))
    if r["categorie"] == "correcte" and not vide(r["erreur_principale"]): erreurs.append((i, "correcte avec erreur_principale"))
    if r["categorie"] in ("partiellement fausse", "incorrecte") and vide(r["erreur_principale"]): erreurs.append((i, "erreur_principale manquante"))
    if r["categorie"] == "incomplète" and vide(r["notion_manquante"]): erreurs.append((i, "notion_manquante manquante"))
if erreurs:
    print("\n⚠ À CORRIGER :")
    for i, m in erreurs[:50]: print(f"  id {i} : {m}")
    print(f"  ({len(erreurs)} problèmes)")

# 3. Comptes
print("\nPar catégorie :\n", df["categorie"].value_counts().to_string())
print("\nDifficiles :", (df["difficile"] == "oui").sum(), f"({(df['difficile']=='oui').mean():.0%})")
print("Langues :\n", df["langue"].value_counts().to_string())

# 4. Kappa de Cohen (double annotation)
try:  # feuille dédiée, remplie par le 2e annotateur
    da = pd.read_excel(fichier, sheet_name="Double_annotation", dtype=object)
    m = dict(zip(da["id"], da["categorie_annotateur2"]))
    df["categorie_annotateur2"] = df["id"].map(m)
except ValueError:
    pass
d2 = df[~df["categorie_annotateur2"].apply(vide)]
if len(d2) >= 2:
    k = cohen_kappa_score(d2["categorie"], d2["categorie_annotateur2"])
    print(f"\nKappa de Cohen sur {len(d2)} textes : {k:.2f} (objectif >= 0.70)")
    print(pd.crosstab(d2["categorie"], d2["categorie_annotateur2"]))

# 5. Écriture de donnees.jsonl
def ligne(r):
    return {"id": int(r["id"]), "question": nett(r["question"]), "reference": nett(r["reference"]),
            "texte": nett(r["texte"]), "categorie": r["categorie"],
            "json": {"notion_juste": nett(r["notion_juste"]), "notion_manquante": nett(r["notion_manquante"]),
                     "erreur_principale": nett(r["erreur_principale"]), "note_sur_4": int(r["note_sur_4"])},
            "difficile": r["difficile"] == "oui", "langue": nett(r["langue"]),
            "notion": nett(r["notion"])}
data = [ligne(r) for _, r in df.iterrows()]
def ecrire(nom, L):
    with open(nom, "w", encoding="utf-8") as f:
        for x in L: f.write(json.dumps(x, ensure_ascii=False) + "\n")
ecrire("donnees.jsonl", data)

# 6. Découpage (graine fixée, à faire UNE SEULE FOIS)
# On découpe PAR QUESTION (les 5 réponses d'une même question restent ensemble) :
# ainsi le test ne contient que des questions jamais vues à l'entraînement,
# et chaque jeu garde exactement la même proportion de catégories.
import random
if len(data) == 240:
    groupes = {}
    for x in data: groupes.setdefault((x["notion"], x["question"]), []).append(x)
    cles = sorted(groupes); random.Random(SEED).shuffle(cles)
    if len(cles) == 48 and all(len(g) == 5 for g in groupes.values()):
        parts = {"test.jsonl": cles[:16], "val.jsonl": cles[16:20], "train.jsonl": cles[20:]}
        for nom, ks in parts.items():
            L = [x for k in ks for x in groupes[k]]
            ecrire(nom, L)
            print(f"{nom}: {len(L)} textes, {len(ks)} questions, difficiles={sum(x['difficile'] for x in L)}")
    else:
        print("Chaque question doit avoir exactement 5 réponses (une par catégorie) : vérifiez les colonnes question/notion.")
else:
    print("\nDécoupage non fait : il faut 240 textes complets.")
