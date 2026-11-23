"""Construit datasets/dataset_cinq/ (modèle CINQ rapide, toujours 134 M de paramètres).

    python3 preparer_donnees_cinq.py

Pas de nouvelles données : le cinq refait seulement la discussion avec de meilleurs réglages.
dataset_cinq contient :
  attendu.json        nombre de lignes de chaque fichier lu, vérifié par le notebook au départ
  code/               train.py, evaluer.py, choisir_modele.py, config cinq_chat.yaml, tous les tests
  notebooks/          cinq_kaggle, cinq_colab, cinq_machine
La Bible reste dans dataset_quatre (bible_quatre.jsonl, 24 000 passages).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ICI = Path(__file__).parent
OUT = ICI / "datasets/dataset_cinq"
DS = ICI / "datasets"

A_VERIFIER = [
    "dataset/dialogues/salutations_rn.jsonl", "dataset/dialogues/petite_conversation.jsonl",
    "dataset/dialogues/traductions_cours.jsonl", "dataset/dialogues/vocabulaire.jsonl",
    "dataset/dialogues/anciennes_qr.jsonl",
    "dataset_deux/traduction/flores_dev.jsonl", "dataset_deux/traduction/fr_rn.jsonl",
    "dataset_deux/constitutions/memoire_2005.jsonl", "dataset_deux/constitutions/memoire_2018.jsonl",
    "dataset_trois/insiguro/dusome4_insiguro.jsonl", "dataset_quatre/traduction/bible_quatre.jsonl",
]


def main():
    if not (DS / "dataset_quatre/code/tests/tests_quatre.jsonl").exists():
        raise SystemExit("Lance d'abord preparer_donnees_quatre.py (il faut dataset_quatre).")
    if OUT.exists():
        shutil.rmtree(OUT)
    code = OUT / "code"
    for f in ["train.py", "evaluer.py", "comparer_resultats.py", "choisir_modele.py", "requirements.txt",
              "collecte/telecharger_publics.py", "configs/cinq_chat.yaml", "tests/dialogues_test.jsonl"]:
        (code / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ICI / f, code / f)
    # Mêmes tests que le quatre, pour comparer juste
    for f in ["flores.jsonl", "tests_quatre.jsonl"]:
        shutil.copy2(DS / "dataset_quatre/code/tests" / f, code / "tests" / f)

    attendu = {f: sum(1 for l in (DS / f).open(encoding="utf-8") if l.strip()) for f in A_VERIFIER}
    (OUT / "attendu.json").write_text(json.dumps(attendu, indent=1, ensure_ascii=False), encoding="utf-8")
    for f, n in attendu.items():
        print(f"  {n:7d}  {f}")
    subprocess.run([sys.executable, str(ICI / "faire_notebooks_cinq.py")], check=True)


if __name__ == "__main__":
    main()
