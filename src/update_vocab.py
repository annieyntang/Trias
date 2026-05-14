import json
import pandas as pd
from pathlib import Path


# =========================
# Config
# =========================
SPECIES_CSV = Path("/projects/u6fc/annieyntang/CDS-LM/data_processing/data/eukaryotes/species_info_filtered_strict.csv")
TEMPLATE_VOCAB = Path("my_model_4sp/vocab.json")
OUT_VOCAB = Path("my_model_1110sp/vocab.json")

OLD_SPECIES = {
    "Homo sapiens",
    "Mus musculus",
    "Nicotiana attenuata",
    "Spodoptera frugiperda",
}


def load_species_names(species_csv: Path):
    df = pd.read_csv(species_csv)

    if "species" not in df.columns:
        raise ValueError(f"'species' column not found in {species_csv}")

    species_names = (
        df["species"]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .tolist()
    )
    return species_names


def rebuild_vocab(template_vocab_path: Path, new_species_names):
    with open(template_vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    # remove old 4-species entries
    filtered_items = [(tok, idx) for tok, idx in vocab.items() if tok not in OLD_SPECIES]

    # preserve original order by old id
    filtered_items = sorted(filtered_items, key=lambda x: x[1])

    # rebuild contiguous ids
    new_vocab = {}
    for new_id, (tok, _) in enumerate(filtered_items):
        new_vocab[tok] = new_id

    # append new species names
    next_id = len(new_vocab)
    for sp in new_species_names:
        if sp not in new_vocab:
            new_vocab[sp] = next_id
            next_id += 1

    return new_vocab


def main():
    species_names = load_species_names(SPECIES_CSV)
    print(f"Loaded {len(species_names):,} species names")

    new_vocab = rebuild_vocab(TEMPLATE_VOCAB, species_names)

    OUT_VOCAB.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_VOCAB, "w", encoding="utf-8") as f:
        json.dump(new_vocab, f, ensure_ascii=False, indent=2)

    print(f"Saved new vocab to: {OUT_VOCAB}")
    print(f"Final vocab size: {len(new_vocab):,}")

    print("\nFirst 10 species entries:")
    for sp in species_names[:10]:
        print(sp, "->", new_vocab[sp])


if __name__ == "__main__":
    main()