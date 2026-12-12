"""Write the reference molecules to data/molecules/*.json and reactions to data/reactions/."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistry_studio.science import molecular_data  # noqa: E402
from chemistry_studio.science.reactions import balance  # noqa: E402

REACTIONS = {
    "water_formation": "H2 + O2 -> H2O",
    "methane_combustion": "CH4 + O2 -> CO2 + H2O",
}


def main() -> None:
    for name in molecular_data.available_molecules():
        molecular_data.get_molecule(name).save(os.path.join(ROOT, "data", "molecules", f"{name}.json"))
    for name, eq in REACTIONS.items():
        rxn = balance(eq)
        path = os.path.join(ROOT, "data", "reactions", f"{name}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"name": name, "balanced": str(rxn), "balanced_by": "chemistry_studio.science.reactions.balance"},
                      fh, indent=2)
            fh.write("\n")
    print("exported")


if __name__ == "__main__":
    main()
