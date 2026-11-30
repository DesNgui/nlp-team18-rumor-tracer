import os

import pytest
from openpyxl import Workbook

from rt_baselines.chains import build_inputs, inputs_from_file
from rt_baselines.cli import main
from rt_baselines.schema import load_items

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "fixtures", "chains_template.csv")


def test_template_becomes_inputs():
    rows = inputs_from_file(TEMPLATE)
    assert [(r["chain_id"], r["hop"]) for r in rows] == [("chain_A_001", 1), ("chain_A_001", 2), ("chain_A_001", 3),
                                                          ("chain_B_001", 1), ("chain_B_001", 2)]
    a3 = rows[2]
    assert a3["parent_text"] == "The treatment helped most patients."
    assert a3["root_text"].startswith("The study found 60%")
    assert a3["chain_type"] == "human_ai" and rows[3]["chain_type"] == "ai_ai"


def test_root_from_seeds_and_type_aliases():
    rows = [{"seed_id": "C003", "chain_id": "x", "chain_type": "Chain B", "hop": "1", "text": "Retold."}]
    out = build_inputs(rows, {"C003": "Root passage."})
    assert out[0]["root_text"] == "Root passage." and out[0]["parent_text"] == "Root passage."
    assert out[0]["chain_type"] == "ai_ai"


@pytest.mark.parametrize("rows, msg", [
    ([{"seed_id": "s", "chain_id": "x", "chain_type": "A", "hop": 0, "text": "R."},
      {"seed_id": "s", "chain_id": "x", "chain_type": "A", "hop": 2, "text": "C."}], "no hop 1"),
    ([{"seed_id": "s", "chain_id": "x", "chain_type": "C", "hop": 0, "text": "R."}], "not understood"),
    ([{"seed_id": "s", "chain_id": "x", "chain_type": "A", "hop": 1, "text": "C."}], "no hop 0"),
])
def test_bad_chains_are_explained(rows, msg):
    with pytest.raises(ValueError, match=msg):
        build_inputs(rows)


def test_xlsx_and_cli(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.append(["Seed_ID", "Chain_ID", "Chain_Type", "Hop", "Text"])
    ws.append(["C003", "chain_A_C003", "human_ai", 1, "The UK and Taiwan met for trade talks."])
    path = tmp_path / "chains.xlsx"
    wb.save(path)
    out = tmp_path / "inputs.jsonl"
    main(["make-inputs", "--chains", str(path), "--out", str(out)])   # root comes from the GOV.UK seeds file
    items = load_items(str(out))
    assert items[0].root_text.startswith("The Trade Talks were co-chaired")
