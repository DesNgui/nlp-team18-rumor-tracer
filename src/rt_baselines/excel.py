"""The score workbook Koko asked for: every framework's scores, per claim, for the first 10 Chain A + 10 Chain B chains.

Sheets
  summary    one row per model x context: mean score and share flagged per label (+ F1 and CI when gold exists)
  compare    both-vs-single differences with 95% CIs (only when gold exists)
  scores     one row per claim x model x context, the four label scores side by side (+ gold columns if given)
  omissions  one row per reference claim x model x context: how likely it was dropped
  messages   the chain texts, hop by hop, so you can read what was scored
  about      model settings, label and context definitions, threshold rule
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date

from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .evaluate import compare_contexts, evaluate
from .schema import LABEL_KEY, LABELS, Item

HEADER_FILL = PatternFill("solid", fgColor="1F3A5F")
HEADER_FONT = Font(bold=True, color="FFFFFF")
CHAIN_ORDER = {"human_ai": 0, "ai_ai": 1, "synthetic": 2}
CHAIN_NAME = {"human_ai": "A (Human→AI)", "ai_ai": "B (AI→AI)", "synthetic": "synthetic"}


def select_chains(items: list[Item], first: int = 10) -> set[str]:
    """chain_ids of the first `first` chains of each chain type (0 = all)."""
    by_type = defaultdict(list)
    for cid, ctype in sorted({(it.chain_id, it.chain_type) for it in items}):
        by_type[ctype].append(cid)
    keep = set()
    for ctype, cids in by_type.items():
        keep.update(cids if first <= 0 else cids[:first])
    return keep


def _sheet(wb, title, header, rows, widths=None, wrap_cols=(), score_cols=()):
    ws = wb.create_sheet(title)
    ws.append(header)
    for cell in ws[1]:
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for r in rows:
        ws.append(r)
    ws.freeze_panes = "A2"
    if rows:
        ws.auto_filter.ref = ws.dimensions
    for k, name in enumerate(header, 1):
        letter = get_column_letter(k)
        ws.column_dimensions[letter].width = (widths or {}).get(name, max(10, min(18, len(str(name)) + 2)))
        if name in wrap_cols:
            for cell in ws[letter][1:]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        if name in score_cols and rows:
            rng = f"{letter}2:{letter}{len(rows) + 1}"
            ws.conditional_formatting.add(rng, ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF",
                                                              end_type="num", end_value=1, end_color="F8696B"))
            for cell in ws[letter][1:]:
                cell.number_format = "0.00"
    return ws


def write_workbook(path: str, items: list[Item], records: list[dict], claim_gold: dict | None = None,
                   omission_gold: dict | None = None, first: int = 10, model_info: list[dict] | None = None,
                   n_boot: int = 10000, data_note: str = "") -> dict:
    keep = select_chains(items, first)
    items = [it for it in items if it.chain_id in keep]
    records = [r for r in records if r["chain_id"] in keep]
    by_key = {(it.chain_id, it.hop): it for it in items}
    wb = Workbook()
    wb.remove(wb.active)

    # summary ------------------------------------------------------------
    metrics = {(m["model"], m["context"]): m for m in evaluate(records, claim_gold, omission_gold, n_boot)} if claim_gold else {}
    groups = defaultdict(list)
    for r in records:
        groups[(r["model"], r.get("model_version", ""), r["context"])].append(r)
    head = ["model", "version", "context", "claims scored"]
    head += [f"mean {l}" for l in LABELS] + [f"% flagged {l}" for l in LABELS]
    if claim_gold:
        head += [f"F1 {l}" for l in LABELS] + ["macro-F1", "CI 2.5%", "CI 97.5%", "F1 omitted"]
    rows = []
    ctx_order = {"parent": 0, "root": 1, "both": 2}
    for (model, version, ctx), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], ctx_order.get(kv[0][2], 9))):
        vals = defaultdict(list)
        flags = defaultdict(list)
        for r in rs:
            th = r.get("decision_thresholds") or {}
            for c in r["claims"]:
                for l in LABELS:
                    ref, kind = LABEL_KEY[l]
                    s = (c.get(ref) or {}).get(kind)
                    if s is not None:
                        vals[l].append(s)
                        flags[l].append(s >= th.get(l, 0.5))
        n = sum(len(r["claims"]) for r in rs)
        row = [model, version, ctx, n]
        row += [round(sum(vals[l]) / len(vals[l]), 3) if vals[l] else None for l in LABELS]
        row += [round(100 * sum(flags[l]) / len(flags[l]), 1) if flags[l] else None for l in LABELS]
        if claim_gold:
            m = metrics.get((model, ctx), {})
            row += [m.get(l, {}).get("f1") for l in LABELS] + [m.get("macro_f1")]
            ci = m.get("macro_f1_ci95") or [None, None]
            row += ci + [m.get("omitted", {}).get("f1")]
        rows.append(row)
    _sheet(wb, "summary", head, rows, widths={"model": 16, "context": 9})

    # compare ------------------------------------------------------------
    comparison = compare_contexts(records, claim_gold, n_boot) if claim_gold else []
    if claim_gold:
        crow = []
        for c in comparison:
            for single in ("parent", "root"):
                d = c.get(f"both_minus_{single}")
                if d:
                    ci = d["ci95"] or [None, None]
                    crow.append([c["model"], f"{single} labels", f"both − {single} only", d["diff"], ci[0], ci[1],
                                 d["p_one_sided"], "yes" if ci[0] is not None and ci[0] > 0 else "no"])
        _sheet(wb, "compare", ["model", "labels", "difference", "macro-F1 diff", "CI 2.5%", "CI 97.5%",
                               "p (both not better)", "CI above 0?"], crow, widths={"model": 16, "difference": 18})

    # scores ---------------------------------------------------------------
    head = ["chain", "chain_id", "seed_id", "hop", "claim_id", "child_claim", "model", "context"] + list(LABELS)
    if claim_gold:
        head += [f"gold {l}" for l in LABELS]
    head += ["parent_match", "root_match"]
    rows = []
    for r in sorted(records, key=lambda r: (CHAIN_ORDER.get(r.get("chain_type"), 9), r["chain_id"], r["hop"],
                                            r["model"], ctx_order.get(r["context"], 9))):
        for c in r["claims"]:
            row = [CHAIN_NAME.get(r.get("chain_type"), r.get("chain_type")), r["chain_id"], r.get("seed_id"), r["hop"],
                   c["claim_id"], c["child_claim"], r["model"], r["context"]]
            row += [(c.get(LABEL_KEY[l][0]) or {}).get(LABEL_KEY[l][1]) for l in LABELS]
            if claim_gold:
                g = claim_gold.get((r["chain_id"], int(r["hop"]), c["claim_id"]))
                row += [g[l] if g else None for l in LABELS]
            row += [c.get("parent_match"), c.get("root_match")]
            rows.append(row)
    _sheet(wb, "scores", head, rows, widths={"child_claim": 60, "parent_match": 45, "root_match": 45, "claim_id": 22,
                                             "chain_id": 16},
           wrap_cols=("child_claim", "parent_match", "root_match"), score_cols=LABELS)

    # omissions ---------------------------------------------------------------
    head = ["chain_id", "hop", "reference_type", "reference_claim_id", "reference_claim", "model", "context", "omitted"]
    if omission_gold:
        head.append("gold omitted")
    rows = []
    for r in records:
        for o in r.get("omissions", []):
            row = [r["chain_id"], r["hop"], o["reference_type"], o["reference_claim_id"], o["reference_claim"],
                   r["model"], r["context"], o["omitted"]]
            if omission_gold:
                row.append(omission_gold.get((r["chain_id"], int(r["hop"]), o["reference_type"], o["reference_claim_id"])))
            rows.append(row)
    _sheet(wb, "omissions", head, rows, widths={"reference_claim": 60, "reference_claim_id": 22, "chain_id": 16},
           wrap_cols=("reference_claim",), score_cols=("omitted",))

    # messages ----------------------------------------------------------------
    rows = []
    seen_roots = set()
    for (cid, hop), it in sorted(by_key.items(), key=lambda kv: (CHAIN_ORDER.get(kv[1].chain_type, 9), kv[0])):
        if cid not in seen_roots:
            rows.append([CHAIN_NAME.get(it.chain_type, it.chain_type), cid, it.seed_id, 0, it.root_text])
            seen_roots.add(cid)
        rows.append([CHAIN_NAME.get(it.chain_type, it.chain_type), cid, it.seed_id, hop, it.child_text])
    _sheet(wb, "messages", ["chain", "chain_id", "seed_id", "hop", "text"], rows, widths={"text": 110, "chain_id": 16},
           wrap_cols=("text",))

    # about ---------------------------------------------------------------------
    about = [["generated", str(date.today())],
             ["chains included", f"first {first} of each chain type" if first > 0 else "all"],
             ["data", data_note or "standardized inputs as given"],
             ["labels", "parent_/root_ contradiction: the claim conflicts with the parent/root; "
                        "parent_/root_ addition: the claim adds something the parent/root does not support"],
             ["scores", "0-1, higher = more likely. Blank = the model cannot score this label (e.g. SBERT cosine "
                        "has no contradiction score)."],
             ["contexts", "parent = model saw only the parent; root = only the root; both = both. Zero-shot models "
                          "judge each label against its own reference in 'both'."],
             ["flagged", "score >= the model's decision threshold (0.5 unless tuned on training data)"],
             ["CI", "95% bootstrap interval, resampling seeds (source families), 10,000 resamples"]]
    for info in model_info or []:
        about.append([f"model {info.get('model')}", ", ".join(f"{k}={v}" for k, v in info.items() if k != "model")])
    _sheet(wb, "about", ["field", "value"], about, widths={"field": 22, "value": 120}, wrap_cols=("value",))
    wb.save(path)
    return {"chains": len(keep), "claims_rows": sum(len(r["claims"]) for r in records), "comparison": comparison}
