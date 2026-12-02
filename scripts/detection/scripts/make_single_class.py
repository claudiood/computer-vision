"""Cria uma cópia das anotações com UMA classe só (ex.: só buraco).

Lê os .txt YOLO de uma pasta de rótulos de 3 classes, mantém apenas as caixas da
classe escolhida (renumerada para 0) e grava numa pasta nova. A pasta original não
é alterada.

Imagens sem nenhuma caixa da classe escolhida NÃO ganham .txt na cópia: com
`unlabeled_policy: background` elas entram no dataset como fundo (imagem sem
buraco), que é o certo, já que o modelo também precisa aprender que rachadura e
remendo não são buraco. (Um .txt vazio seria tratado como "rótulo vazio" e a
imagem ficaria de fora.)

Uso (a partir de scripts/detection/):
  python scripts/make_single_class.py --src ../../dataset/detection/labels \
      --dst ../../dataset/detection_buracos/labels --keep buraco
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

DEFAULT_CLASSES = ["rachadura", "remendo", "buraco"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="pasta de rótulos de origem (3 classes)")
    ap.add_argument("--dst", required=True, help="pasta de saída (será criada; não pode já ter .txt)")
    ap.add_argument("--keep", default="buraco", help="classe a manter")
    ap.add_argument("--classes", nargs="+", default=None,
                    help="ordem das classes na origem (padrão: labels.txt da origem, ou rachadura remendo buraco)")
    ap.add_argument("--overwrite", action="store_true", help="apaga os .txt existentes em --dst antes")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    names_file = src / "labels.txt"
    classes = args.classes or ([l.strip() for l in names_file.read_text(encoding="utf-8").splitlines() if l.strip()]
                               if names_file.exists() else DEFAULT_CLASSES)
    if args.keep not in classes:
        sys.exit(f"Classe '{args.keep}' não está em {classes}")
    keep_id = classes.index(args.keep)

    dst.mkdir(parents=True, exist_ok=True)
    existing = list(dst.glob("*.txt"))
    if existing and not args.overwrite:
        sys.exit(f"{dst} já tem {len(existing)} .txt. Use --overwrite para refazer.")
    for f in existing:
        f.unlink()

    removed = collections.Counter()
    n_files = n_kept_files = n_boxes = 0
    for f in sorted(src.glob("*.txt")):
        if f.name == "labels.txt":
            continue
        n_files += 1
        kept = []
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            c = int(float(parts[0]))
            if c == keep_id:
                kept.append(" ".join(["0", *parts[1:]]))
            else:
                removed[classes[c] if 0 <= c < len(classes) else str(c)] += 1
        if kept:
            (dst / f.name).write_text("\n".join(kept) + "\n", encoding="utf-8")
            n_kept_files += 1
            n_boxes += len(kept)

    (dst / "labels.txt").write_text(args.keep + "\n", encoding="utf-8")
    print(f"{n_files} arquivos lidos de {src}")
    print(f"{n_kept_files} arquivos com '{args.keep}' gravados em {dst} ({n_boxes} caixas, classe 0)")
    print(f"{n_files - n_kept_files} imagens anotadas sem '{args.keep}' viram fundo (sem .txt)")
    print("Caixas removidas:", dict(removed))


if __name__ == "__main__":
    main()
