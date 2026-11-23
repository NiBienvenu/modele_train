#!/usr/bin/env python
"""
faire_notebooks_cinq.py : écrit les 3 notebooks du MODÈLE CINQ rapide (134 M, discussion seulement).

    python3 faire_notebooks_cinq.py      (appelé aussi par preparer_donnees_cinq.py)

~2 h d'entraînement + ~1 h de tests (3 modèles testés). Une copie va dans datasets/dataset_cinq/notebooks/.
Ne pas modifier les .ipynb à la main.
"""

import json
from pathlib import Path

ICI = Path(__file__).parent


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


INTRO = """
# Modèle CINQ (rapide) : français + kirundi ({plateforme})

Toujours **134 M de paramètres**, même tokenizer. On **ne refait pas la lecture** : on part de la lecture du quatre.
On refait seulement la **discussion**, en corrigeant ce que le run quatre a montré.

| # | Correction par rapport au modèle quatre |
|---|---|
| 1 | **Plus de choix par la loss d'évaluation** : le quatre a gardé la fin de l'époque 1 et jeté 5 époques (constitution 82 % -> 13 %) |
| 2 | On teste `meilleure` ET `finale`, et on garde celle qui a le **meilleur score aux tests** (`chat/choisie`) |
| 3 | Pas de lecture (le quatre : 47 min pour 2.573 -> 2.561) |
| 4 | 4 époques au lieu de 6 |
| 5 | Plus de répétitions pour les réponses exactes : cours x8, vocabulaire x6, anciennes_qr x2, constitutions x4 |
| 6 | Essai du modèle (étape 4) avec anti-boucle (`no_repeat_ngram_size=4`) ; les tests restent sans pénalité pour comparer juste |

| Étape | Ce qui se passe |
|---|---|
| 0 | Préparer : dossiers, contrôle des fichiers |
| 1 | **Discussion** (~2 h) |
| 2 | Tests : quatre, cinq `meilleure`, cinq `finale` (~1 h), choix du gagnant, comparaison quatre / cinq |
| 3 | Essayer le modèle, puis le `.zip` |
{avant}
"""

KAGGLE = [
    md(INTRO.format(plateforme="Kaggle", avant="""
**Avant de lancer (Inputs)** : **Add Input** 2 fois :
1. Datasets > **modele-train** (**nouvelle version** avec `dataset_cinq/`). À sa racine : `dataset/`, `dataset_un/`, `dataset_deux/`, `dataset_trois/`, `dataset_quatre/` et `dataset_cinq/`.
2. Notebooks > **quatre_kaggle** (sa sortie contient `modele_quatre/lecture/finale`, le point de départ, et `chat/finale` pour comparer).

**Settings** : Accelerator = **GPU T4 x2**, Internet = **On**. Puis **Save Version > Save & Run All**.
Si la session coupe : Add Input > Notebooks > **cinq_kaggle** (cette version), puis Save & Run All : il reprend.
""")),
    md("## Étape 0 : préparer Kaggle"),
    code("""
import glob, os, shutil, time
DEBUT = time.time()
HEURES_SESSION = 11.25
!nvidia-smi --query-gpu=name,memory.total --format=csv

TOUS = []
for racine, dossiers, fichiers in os.walk("/kaggle/input", followlinks=True):
    niveau = racine[len("/kaggle/input"):].count("/")
    if niveau <= 5:
        print("  " * niveau + os.path.basename(racine) + "/", f"({len(fichiers)} fichiers)" if fichiers else "")
    TOUS += [os.path.join(racine, f) for f in fichiers]

def trouver(fin, quoi, sauf=None):
    t = sorted(x for x in TOUS if x.endswith("/" + fin) and not (sauf and sauf in x))
    if not t:
        raise FileNotFoundError(f"\\n\\nIntrouvable : {quoi} (fichier .../{fin}).\\n"
                                f"Clique 'Add Input' et ajoute-le, puis relance. Liste des Inputs ci-dessus.")
    return t[0]

DATASET = os.path.dirname(os.path.dirname(trouver("dialogues/salutations_rn.jsonl", "ancien dataset")))
DATASET_UN = os.path.dirname(os.path.dirname(trouver("insiguro/insiguro.txt", "dataset_un")))
DATASET_DEUX = os.path.dirname(os.path.dirname(trouver("ikibonezamvugo/indimburo_yikirundi.txt", "dataset_deux")))
DATASET_TROIS = os.path.dirname(os.path.dirname(trouver("lecture_rn/dusome4.txt", "dataset_trois")))
DATASET_QUATRE = os.path.dirname(os.path.dirname(trouver("traduction/bible_quatre.jsonl", "dataset_quatre")))
DATASET_CINQ = os.path.dirname(trouver("dataset_cinq/attendu.json", "dataset_cinq (nouvelle version de modele-train)"))
QUATRE = os.path.dirname(os.path.dirname(os.path.dirname(trouver(
    "modele_quatre/lecture/finale/config.json",
    "le modèle quatre (Add Input > Your Work > Notebooks > quatre_kaggle)", sauf="modele_cinq"))))
TRAVAIL = "/kaggle/working/modele_cinq"
CODE = "/kaggle/working/code_cinq"
shutil.copytree(f"{DATASET_CINQ}/code", CODE, dirs_exist_ok=True)

if not os.path.exists(TRAVAIL):
    anciens = sorted(glob.glob("/kaggle/input/**/modele_cinq/chat", recursive=True))
    if anciens:
        print("Reprise depuis", os.path.dirname(anciens[0]))
        shutil.copytree(os.path.dirname(anciens[0]), TRAVAIL)
# oasst / aya / piaf : sautés par train.py s'ils sont absents
_pub = sorted(glob.glob("/kaggle/input/**/publics/dialogues/oasst_fr.jsonl", recursive=True))
PUBLICS = os.path.dirname(os.path.dirname(_pub[0])) if _pub else f"{TRAVAIL}/publics"
"""),
]

COLAB = [
    md(INTRO.format(plateforme="Google Colab", avant="""
**Avant de lancer** : dans **Mon Drive** (à la racine) il faut `dataset/`, `dataset_un/`, `dataset_deux/`,
`dataset_trois/`, `dataset_quatre/`, `dataset_cinq/`, et `modele_quatre/lecture/finale/` + `modele_quatre/chat/finale/`.
Menu **Exécution > Modifier le type d'exécution > GPU T4**, puis **Exécuter tout**. Si Colab coupe : relance tout.
""")),
    md("## Étape 0 : préparer Colab"),
    code("""
import glob, os, shutil, time
DEBUT = time.time()
HEURES_SESSION = 0
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
D = "/content/drive/MyDrive"
DATASET, DATASET_UN, DATASET_DEUX = f"{D}/dataset", f"{D}/dataset_un", f"{D}/dataset_deux"
DATASET_TROIS, DATASET_QUATRE, DATASET_CINQ = f"{D}/dataset_trois", f"{D}/dataset_quatre", f"{D}/dataset_cinq"
QUATRE = f"{D}/modele_quatre"
TRAVAIL = f"{D}/modele_cinq"
for d in [f"{DATASET_CINQ}/attendu.json", f"{QUATRE}/lecture/finale/config.json"]:
    if not os.path.exists(d):
        raise SystemExit(f"Manque dans Mon Drive : {d}")
CODE = "/content/code_cinq"
shutil.copytree(f"{DATASET_CINQ}/code", CODE, dirs_exist_ok=True)
!pip install -q -r {CODE}/requirements.txt
PUBLICS = f"{D}/publics"
"""),
]

MACHINE = [
    md(INTRO.format(plateforme="sur cette machine", avant="""
**Avant de lancer** : ouvre ce notebook depuis `modele_train/`, environnement PyTorch + CUDA (`README_LOCAL.md`).
Il faut `datasets/dataset*` (dont `dataset_cinq`, fait par preparer_donnees_cinq.py) et
`modeles/modele_quatre/lecture/finale` (+ `chat/finale`).
""")),
    md("## Étape 0 : préparer la machine"),
    code("""
import glob, os, re, shutil, time, torch
DEBUT = time.time()
HEURES_SESSION = 0
ICI = os.path.abspath(".")
DATASET, DATASET_UN, DATASET_DEUX = f"{ICI}/datasets/dataset", f"{ICI}/datasets/dataset_un", f"{ICI}/datasets/dataset_deux"
DATASET_TROIS, DATASET_QUATRE = f"{ICI}/datasets/dataset_trois", f"{ICI}/datasets/dataset_quatre"
DATASET_CINQ = f"{ICI}/datasets/dataset_cinq"
QUATRE = f"{ICI}/modeles/modele_quatre"
TRAVAIL = f"{ICI}/modeles/modele_cinq"
for d in [f"{DATASET_CINQ}/attendu.json", f"{QUATRE}/lecture/finale/config.json"]:
    if not os.path.exists(d):
        raise SystemExit(f"Manque : {d}")
CODE = f"{TRAVAIL}/code"
shutil.copytree(f"{DATASET_CINQ}/code", CODE, dirs_exist_ok=True)
if not torch.cuda.is_available():
    raise SystemExit("PyTorch ne voit pas de GPU NVIDIA (README_LOCAL.md).")
go = torch.cuda.get_device_properties(0).total_memory / 1e9
if go < 10:
    chemin = f"{CODE}/configs/cinq_chat.yaml"
    texte = open(chemin, encoding="utf-8").read()
    texte = re.sub(r"(?m)^taille_lot: .*", "taille_lot: 1", texte)
    texte = re.sub(r"(?m)^accumulation: .*", "accumulation: 32", texte)
    open(chemin, "w", encoding="utf-8").write(texte + "\\ngradient_checkpointing: true\\n")
    print("Config adaptée à une petite carte (plus lent).")
PUBLICS = f"{ICI}/modeles/publics"
"""),
]

COMMUN = [
    code("""
# 0.b  Variables lues par train.py, heure de fin, état
import json, torch
os.makedirs(f"{TRAVAIL}/journaux", exist_ok=True)
J = f"{TRAVAIL}/journaux"
os.environ.update(DATASET=DATASET, DATASET_UN=DATASET_UN, DATASET_DEUX=DATASET_DEUX, DATASET_TROIS=DATASET_TROIS,
                  DATASET_QUATRE=DATASET_QUATRE, QUATRE=QUATRE, TRAVAIL=TRAVAIL, PUBLICS=PUBLICS)
if HEURES_SESSION:
    os.environ["FIN_SESSION"] = str(DEBUT + HEURES_SESSION * 3600)
NB_GPU = max(1, torch.cuda.device_count())
LANCER = f"torchrun --nproc_per_node {NB_GPU} train.py" if NB_GPU > 1 else "python -u train.py"
print(f"{NB_GPU} GPU -> {LANCER}")
os.chdir(CODE)
PAUSE = False
fait = os.path.exists
for nom, val in [("QUATRE", QUATRE), ("PUBLICS", PUBLICS), ("TRAVAIL", TRAVAIL)]:
    print(f"{nom:8s}=", val)
print("Discussion :", "FINI" if fait(f"{TRAVAIL}/chat/finale") else
      "en cours (reprise)" if fait(f"{TRAVAIL}/chat/derniere") else "pas commencé")

# 0.c  Contrôle : chaque fichier a le nombre de lignes prévu, sinon arrêt tout de suite
RACINES = {"dataset": DATASET, "dataset_un": DATASET_UN, "dataset_deux": DATASET_DEUX,
           "dataset_trois": DATASET_TROIS, "dataset_quatre": DATASET_QUATRE}
erreurs = []
for f, n in json.load(open(f"{DATASET_CINQ}/attendu.json", encoding="utf-8")).items():
    racine, reste = f.split("/", 1)
    chemin = f"{RACINES[racine]}/{reste}"
    vu = sum(1 for l in open(chemin, encoding="utf-8") if l.strip()) if fait(chemin) else 0
    print(f"{'OK ' if vu == n else 'ERR'} {vu:7d} / {n:7d}  {f}")
    if vu != n:
        erreurs.append(f)
if erreurs:
    raise SystemExit("Dataset pas à jour : " + ", ".join(erreurs) + ". Refais une version du dataset modele-train.")
"""),
    md("## Étape 0.d : dialogues publics (oasst, piaf, aya ; ~2 min, sans Wikipédia)"),
    code("""
os.chdir(CODE)
if not fait(f"{PUBLICS}/dialogues/oasst_fr.jsonl"):
    !python -u collecte/telecharger_publics.py --sortie {PUBLICS} --sans-wikipedia 2>&1 | grep -v "examples/s" | tee {J}/publics.txt
!ls -l {PUBLICS}/dialogues
"""),
    md("## Étape 1 : discussion (4 époques, ~2 h). `finale` = fin de l'entraînement, `meilleure` = plus petite loss d'éval"),
    code("""
os.chdir(CODE)
if not fait(f"{TRAVAIL}/chat/finale/config.json"):
    !{LANCER} --config configs/cinq_chat.yaml 2>&1 | grep --line-buffered -vE 'it/s\\]|examples/s' | tee -a {J}/chat.txt
if fait(f"{TRAVAIL}/chat/finale/config.json"):
    print("OK : discussion terminée")
elif fait(f"{TRAVAIL}/chat/PAUSE"):
    PAUSE = True
    print("PAUSE : pas fini (temps de session). La version suivante reprend.")
else:
    raise SystemExit(f"ÉCHEC : regarde {J}/chat.txt")
"""),
    md("""
## Étape 2 : tests et choix du modèle
Mêmes questions que le quatre (~3 800, sans pénalité). On teste le quatre, puis cinq `meilleure` et cinq `finale`.
Le gagnant (meilleur chrF moyen par catégorie) est copié dans `chat/choisie`.
`+` = mieux, `-` = moins bien, `=` = pareil.
"""),
    code("""
os.chdir(CODE)
CHOISIE = f"{TRAVAIL}/chat/choisie"
if PAUSE:
    print("Tests sautés : l'entraînement n'est pas fini.")
else:
    tests = "tests/dialogues_test.jsonl tests/flores.jsonl tests/tests_quatre.jsonl"
    candidats = [("quatre", f"{QUATRE}/chat/finale"), ("cinq_meilleure", f"{TRAVAIL}/chat/meilleure"),
                 ("cinq_finale", f"{TRAVAIL}/chat/finale")]
    for nom, modele in candidats:
        if fait(f"{modele}/config.json") and not fait(f"{J}/resultats_{nom}.jsonl"):
            print("=====", nom, modele)
            !python -u evaluer.py --modele {modele} --tests {tests} --max 0 --max-tokens 200 --montrer 3 \\
                --sortie {J}/resultats_{nom}.jsonl 2>&1 | tee {J}/notes_{nom}.txt
    cinq = [(n, m) for n, m in candidats[1:] if fait(f"{J}/resultats_{n}.jsonl")]
    res = " ".join(f"{J}/resultats_{n}.jsonl" for n, _ in cinq)
    mods = " ".join(m for _, m in cinq)
    !python choisir_modele.py --resultats {res} --modeles {mods} --sortie {CHOISIE} | tee {J}/choix.txt
    gagnant = "cinq_finale" if open(f"{CHOISIE}/choisi_depuis.txt").read().strip().endswith("finale") else "cinq_meilleure"
    if fait(f"{J}/resultats_quatre.jsonl"):
        print("\\n##### COMPARAISON quatre / cinq (" + gagnant + ")")
        !python comparer_resultats.py {J}/resultats_quatre.jsonl {J}/resultats_{gagnant}.jsonl --noms quatre cinq | tee {J}/comparaison.txt
"""),
    md("## Étape 3 : essayer le modèle (avec anti-boucle)"),
    code("""
from transformers import AutoModelForCausalLM, AutoTokenizer
appareil = "cuda" if torch.cuda.is_available() else "cpu"
dossier = CHOISIE if fait(f"{CHOISIE}/config.json") else f"{TRAVAIL}/chat/finale"
tok = AutoTokenizer.from_pretrained(dossier)
model = AutoModelForCausalLM.from_pretrained(dossier).to(appareil).eval()

def demander(question):
    ids = tok(f"<|user|> {question} <|assistant|>", return_tensors="pt", return_token_type_ids=False).to(appareil)
    out = model.generate(**ids, max_new_tokens=150, do_sample=True, temperature=0.3, top_p=0.9,
                         repetition_penalty=1.15, no_repeat_ngram_size=4,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

print(dossier)
for q in ["Bonjour", "Bwakeye.", "N'amaki?", "Où se trouve le Burundi ?", "Quels sont les pays voisins du Burundi ?",
          "Traduis en français : Umwana n'umukobwa.", "Traduis en kirundi : Les enfants vont à l'école.",
          "Que veut dire « Guhodoka » en kirundi ?", "Ingingo ya 5 y'Ibwirizwa shingiro rya 2018 ivuga iki?",
          "Que signifie « karangura » en grammaire kirundi ?",
          "Mbwira ingingo ya 26 y'Ibwirizwa shingiro rya 2018 uko yanditse."]:
    print(q, "->", demander(q))
"""),
    md("## Étape 4 : le `.zip` pour le backend\nÀ mettre dans `litgpt/models/local/`, puis `python scripts/convert_local_model.py <dossier>`."),
]

FIN = {
    "kaggle": code("""
if PAUSE:
    print("PAS FINI. Add Input > Notebooks > cinq_kaggle (cette version), puis Save & Run All.")
else:
    !cd "{dossier}" && zip -qr /kaggle/working/modele_cinq_fr_rn.zip . -x "etat_entrainement.pt"
    !ls -lh /kaggle/working/modele_cinq_fr_rn.zip
print(f"Durée de cette session : {(time.time() - DEBUT) / 3600:.1f} h")
"""),
    "colab": code("""
if not PAUSE:
    !cd "{dossier}" && zip -qr /content/modele_cinq_fr_rn.zip . -x "etat_entrainement.pt" && cp /content/modele_cinq_fr_rn.zip {TRAVAIL}/
    from google.colab import files
    files.download("/content/modele_cinq_fr_rn.zip")
"""),
    "machine": code("""
if not PAUSE:
    !cd "{dossier}" && zip -qr {TRAVAIL}/modele_cinq_fr_rn.zip . -x "etat_entrainement.pt" && ls -lh {TRAVAIL}/modele_cinq_fr_rn.zip
"""),
}


def ecrire(nom, debut, plateforme):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}
    if plateforme == "colab":
        meta["accelerator"] = "GPU"
        meta["colab"] = {"gpuType": "T4", "provenance": []}
    nb = {"cells": debut + COMMUN + [FIN[plateforme]], "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    for dossier in (ICI, ICI / "datasets/dataset_cinq/notebooks"):
        dossier.mkdir(parents=True, exist_ok=True)
        (dossier / nom).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Écrit :", nom)


if __name__ == "__main__":
    ecrire("cinq_kaggle.ipynb", KAGGLE, "kaggle")
    ecrire("cinq_colab.ipynb", COLAB, "colab")
    ecrire("cinq_machine.ipynb", MACHINE, "machine")
