#!/usr/bin/env python
"""Choisit le meilleur modèle d'après les TESTS (et pas d'après la loss d'évaluation).

    python choisir_modele.py --resultats a.jsonl b.jsonl --modeles dossier_a dossier_b --sortie dossier_choisi

Run quatre : la plus petite loss d'évaluation était à la fin de l'époque 1. Ce modèle-là
n'avait pas encore retenu la constitution ni la grammaire (82 % -> 13 % exact).
Ici : score = moyenne des chrF de chaque catégorie (chaque catégorie compte pareil, sinon
les 832 tests Bible écraseraient les 10 salutations). Seules les questions communes comptent.
Le gagnant est copié dans --sortie.
"""
import argparse
import collections
import json
import shutil

from comparer_resultats import lire


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resultats", nargs="+", required=True)
    p.add_argument("--modeles", nargs="+", required=True)
    p.add_argument("--sortie", required=True)
    a = p.parse_args()
    assert len(a.resultats) == len(a.modeles)
    tous = [lire(f) for f in a.resultats]
    communs = set.intersection(*(set(r) for r in tous))
    scores = []
    for res, modele in zip(tous, a.modeles):
        par_cat = collections.defaultdict(list)
        for k in communs:
            par_cat[k[0]].append(res[k]["chrf"])
        score = sum(sum(v) / len(v) for v in par_cat.values()) / len(par_cat)
        exact = 100 * sum(res[k]["exact"] for k in communs) / len(communs)
        scores.append(score)
        print(f"{score:6.1f} chrF moyen | {exact:5.1f} % exact | {modele}")
    gagnant = a.modeles[max(range(len(scores)), key=scores.__getitem__)]
    shutil.copytree(gagnant, a.sortie, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("etat_entrainement.pt"))
    open(f"{a.sortie}/choisi_depuis.txt", "w", encoding="utf-8").write(gagnant + "\n")
    print(f"Choisi : {gagnant} -> {a.sortie}  ({len(communs)} questions communes)")


if __name__ == "__main__":
    main()
