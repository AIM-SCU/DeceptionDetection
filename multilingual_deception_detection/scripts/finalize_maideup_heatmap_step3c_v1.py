#!/usr/bin/env python3
"""Validate frozen Step 3C ledgers and reconcile authoritative older metrics."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from build_maideup_heatmap_step3c_v1 import BACKENDS, LANGUAGES, METHODS, OUT, ROOT, STEP1, STEP2, STEP3A, STEP3B, cell_key, direct_f1, require, sha

FIELDS = ["metric_row_id", "method", "analysis_regime", "language", "cell_row_backend", "cell_col_backend",
          "classification", "legacy_artifact", "legacy_record", "reason", "legacy_value", "canonical_value",
          "absolute_difference", "tolerance", "result"]
TOL = 1e-15

def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)

def artifact(path):
    return {"path":path.relative_to(ROOT).as_posix(),"sha256":sha(path),"bytes":path.stat().st_size}

def main():
    primitive_path = OUT / "heatmap_step3c_primitive_metrics_v1.csv.gz"
    display_path = OUT / "heatmap_step3c_display_metrics_v1.csv.gz"
    validation_path = OUT / "heatmap_step3c_validation_v1.json"
    primitive = {}
    by_id = {}
    counts = Counter()
    for row in rows(primitive_path):
        key = cell_key(row)
        require(key not in primitive and row["metric_row_id"] not in by_id, "duplicate primitive key or ID")
        primitive[key] = row; by_id[row["metric_row_id"]] = row
        counts[(row["method"],row["analysis_regime"])] += 1
        n = {f:int(row[f]) for f in ("n_assigned","n_valid","n_invalid","n_human_assigned","n_ai_assigned","n_human_valid","n_ai_valid","tp_ai","fp_ai","tn_ai","fn_ai")}
        tp,fp,tn,fn = (n[f] for f in ("tp_ai","fp_ai","tn_ai","fn_ai"))
        require(all(v>=0 for v in n.values()) and n["n_assigned"]==n["n_valid"]+n["n_invalid"], f"invalid counts {key}")
        require(n["n_assigned"]==n["n_human_assigned"]+n["n_ai_assigned"] and n["n_valid"]==tp+fp+tn+fn, f"confusion counts {key}")
        require(n["n_ai_valid"]==tp+fn and n["n_human_valid"]==tn+fp, f"class counts {key}")
        require(abs(float(row["f1_ai"])-direct_f1(tp,fp,fn))<=TOL, f"F1 {key}")
    require(len(primitive)==3600 and all(counts[(m,r)]==num for m in METHODS for r,num in (("SEEN",80),("LOGO",80),("CROSS",560))), "primitive cardinality")
    display_counts = Counter()
    display_keys = set()
    for row in rows(display_path):
        key=(row["method"],row["figure_panel"],row["language"],row["cell_row_backend"],row["cell_col_backend"])
        require(key not in display_keys, f"duplicate display {key}"); display_keys.add(key)
        source=by_id[row["source_metric_row_id"]]
        method,panel,lang,r,c=key
        expected_regime = panel if panel!="CROSS_MATRIX" else ("SEEN" if r==c else "CROSS")
        require(row["cell_regime"]==expected_regime==source["analysis_regime"], f"display regime {key}")
        require((method,lang,r,c)==(source["method"],source["language"],source["cell_row_backend"],source["cell_col_backend"]) if panel=="CROSS_MATRIX" else
                (method,lang,c)==(source["method"],source["language"],source["cell_col_backend"]), f"display source {key}")
        require(row["f1_ai"]==source["f1_ai"] and all(row[f]==source[f] for f in ("n_assigned","n_valid","n_invalid")), f"display value {key}")
        require(int(row["language_index"])==LANGUAGES.index(lang) and int(row["col_backend_index"])==BACKENDS.index(c), f"display order {key}")
        if panel=="CROSS_MATRIX": require(int(row["row_backend_index"])==BACKENDS.index(r), f"row order {key}")
        else: require(r=="" and row["row_backend_index"]=="", f"null row {key}")
        display_counts[(method,panel)]+=1
    require(len(display_keys)==4000 and all(display_counts[(m,p)]==n for m in METHODS for p,n in (("SEEN",80),("LOGO",80),("CROSS_MATRIX",640))), "display cardinality")

    # Legacy references are opened only after the native ledgers have passed independent physical checks.
    old = {}
    ref_paths = []
    detector = ROOT / "data/evaluation/maideup_multigen_v2/detector_production_metrics_v1/logistic_regression"
    for regime in ("seen","logo","cross_generator"):
        for path in sorted((detector/regime).glob("*.json")):
            x=json.loads(path.read_text()); i=x["identity"]
            require(x["status"]=="completed_point_metrics_only" and i["classifier"]=="logistic_regression" and i["representation"]=="unmasked_primary", "detector provenance")
            reg={"seen":"SEEN","logo":"LOGO","cross_generator":"CROSS"}[regime]
            key=("TRADITIONAL",reg,i["language"],i["source_generator"] or "",i["target_generator"])
            require(key not in old, f"duplicate detector {key}")
            old[key]=(float(x["primary"]["generated_f1"]),path,"identity:"+x["metric_identity_sha256"],
                      (int(x["secondary"]["tp"]),int(x["secondary"]["fp"]),int(x["secondary"]["tn"]),int(x["secondary"]["fn"]),int(i["n_rows"])))
            ref_paths.append(path)
    fs = ROOT / "reports/maideup_llm_judge_final_v1/few_shot_heatmap_sources_v1/few_shot_heatmap_cells.csv"
    for index,x in enumerate(rows(fs),2):
        if x["heatmap_type"]=="CROSS" and x["source_generator"]==x["judge_backend"]:
            continue  # Legacy presentation duplicate of primitive Seen.
        reg={"SEEN":"SEEN","LOGO_NONSELF":"LOGO","CROSS":"CROSS"}[x["heatmap_type"]]
        key=(x["condition"],reg,x["language"],x["source_generator"],x["judge_backend"])
        require(key not in old, f"duplicate FS {key}")
        old[key]=(float(x["f1"]),fs,f"csv_line:{index}",(int(x["tp"]),int(x["fp"]),int(x["tn"]),int(x["fn"]),int(x["n_valid"])))
    ref_paths.append(fs)
    zs=ROOT / "reports/maideup_llm_judge_zero_shot_canonical_audit_v1/cell_metrics.csv"
    for index,x in enumerate(rows(zs),2):
        reg=x["analysis_relation"].upper()
        key=(x["condition"],reg,x["language"],x["generator_backend"],x["judge"])
        require(key not in old, f"duplicate ZS {key}")
        old[key]=(float(x["f1_ai_generated"]),zs,f"csv_line:{index}",(int(x["tp"]),int(x["fp"]),int(x["tn"]),int(x["fn"]),int(x["n_evaluated"])))
    ref_paths.append(zs)
    require(len(old)==3440, f"legacy comparable count {len(old)}")
    recon_path=OUT/"heatmap_step3c_reconciliation_v1.csv"
    classifications=Counter(); failures=[]; max_delta=0.0
    with recon_path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,FIELDS,lineterminator="\n"); writer.writeheader()
        for key,row in primitive.items():
            if key in old:
                value,path,locator,legacy_counts=old[key]
                canonical=float(row["f1_ai"]); delta=abs(value-canonical); max_delta=max(max_delta,delta)
                actual=tuple(int(row[f]) for f in ("tp_ai","fp_ai","tn_ai","fn_ai","n_valid"))
                passed=delta<=TOL and actual==legacy_counts
                if not passed: failures.append({"cell":key,"legacy":value,"canonical":canonical,"legacy_counts":legacy_counts,"canonical_counts":actual})
                classification="EXPECTED_EXACT_MATCH"; reason="Same native assigned population, positive class, and valid-only confusion definition."
                result="PASS" if passed else "FAIL"
            else:
                require(key[0] in ("ZS_BINARY","ZS_CONFIDENCE") and key[1]=="LOGO", f"unclassified {key}")
                value=delta=None; path=None; locator=""; result="NOT_APPLICABLE"
                classification="NOT_EXPECTED_TO_MATCH"
                reason="Final ZS LOGO selection is a post-inference canonical amendment; no frozen historical selection proves population equivalence."
            classifications[classification]+=1
            writer.writerow({"metric_row_id":row["metric_row_id"],"method":key[0],"analysis_regime":key[1],"language":key[2],
                             "cell_row_backend":key[3],"cell_col_backend":key[4],"classification":classification,
                             "legacy_artifact":path.relative_to(ROOT).as_posix() if path else "",
                             "legacy_record":locator,"reason":reason,"legacy_value":value if value is not None else "",
                             "canonical_value":row["f1_ai"],"absolute_difference":delta if delta is not None else "",
                             "tolerance":TOL if value is not None else "","result":result})
    require(classifications==Counter({"EXPECTED_EXACT_MATCH":3440,"NOT_EXPECTED_TO_MATCH":160}), "reconciliation classification")
    status="PASS" if not failures else "FAIL"
    validation=json.loads(validation_path.read_text())
    validation.update({"status":status,"physical_primitive_and_display_recheck":True,
                       "reconciliation_classification_counts":dict(classifications),"expected_exact_match_failures":failures[:20],
                       "expected_exact_match_failure_count":len(failures),"max_legacy_f1_absolute_difference":max_delta,
                       "legacy_f1_tolerance":TOL,"all_referenced_outputs_hashed":True})
    validation_path.write_text(json.dumps(validation,indent=2,sort_keys=True)+"\n")
    audit_path=OUT/"heatmap_step3c_audit_v1.md"
    audit_path.write_text(f"""# MAIDE-UP heatmap Step 3C audit

**STEP 3C: {status}.** Protocol-native AI-positive F1 was computed directly from the five frozen Step-2 canonical tables. Legacy metrics were opened only after the 3,600-cell native ledger and 4,000-value display ledger had passed their initial validation.

## Metric and identity

Positive: `AI GENERATED`; negative: `HUMAN`. Only valid predictions enter TP/FP/TN/FN; invalid calls remain assigned and counted as invalid. `F1_AI = 2TP/(2TP+FP+FN)`, `precision = TP/(TP+FP)`, and `recall = TP/(TP+FN)`; each zero denominator returns 0, following the frozen Step-1 contract and judge protocol. Values retain Python double precision in CSV text.

Each prediction-population SHA-256 is over lexicographically sorted UTF-8 compact JSON arrays `[language,target_id,review_id,true_label,pred_label]`, with `ensure_ascii=False` and one LF per valid record. Backend roles are fixed in the primitive cell key; paths and call provenance are excluded. Step-3A assigned, HUMAN, AI, and valid hashes and all seven population counts were reproduced exactly from an on-disk sorted observation index. Observation identities and labels came only from canonical Step-2 tables.

The primary metric path increments integer confusion counts while streaming rows. A separate path encodes each sorted valid truth/prediction pair into a 0–3 code, tabulates codes, and computes harmonic precision/recall F1. The maximum independent F1 difference was {validation['max_independent_f1_absolute_difference']:.17g}, under the {TOL:g} tolerance. A second physical pass verified all ledger counts, identities, display source references, numeric values, and canonical order indices. No Cross diagonal was created as a primitive Cross cell.

## Cardinality and legacy reconciliation

Every method has 80 Seen, 80 LOGO, and 560 true Cross primitive cells; its display has 80 Seen, 80 LOGO, and 640 Cross matrix values. All 4,000 display values trace to primitive metric row IDs, with Seen diagonal and Cross off diagonal.

Before value comparison, 3,440 cells were classified `EXPECTED_EXACT_MATCH`: 720 traditional detector LR cells, 1,440 few-shot cells, and 1,280 zero-shot Seen/Cross cells. The detector references are per-cell `generated_f1` records with frozen production/prediction/metric identities; few-shot references are the audited canonical cell source table; zero-shot references are the canonical production audit's paired Seen/Cross cells. Legacy confusion counts and valid totals were compared in addition to F1. Legacy few-shot Cross diagonal presentation rows duplicate Seen and were not counted twice. All expected exact comparisons {"passed" if not failures else "had failures"}; maximum F1 difference {max_delta:.17g}, tolerance {TOL:g}.

The 160 zero-shot LOGO cells are `NOT_EXPECTED_TO_MATCH`: the final assigned reviews came from the documented post-inference Step-1D allocation. The historical aggregate audit has no LOGO cells and cannot prove equivalent allocation. No alternative selection was searched. These cells are valid native outputs, but no exact legacy F1 claim is made.

The reconciliation ledger records each classification, reference path and record locator, reason, values, difference, tolerance, and result. No matched sensitivity metric, inference, heatmap, or Step 3D output was produced.
""")
    manifest_path=OUT/"heatmap_step3c_manifest_v1.json"
    contracts=[STEP1/"heatmap_contract_v1.yaml",STEP2/"heatmap_step2_manifest_v1.json",STEP3A/"heatmap_step3a_manifest_v1.json",
               STEP3B/"heatmap_step3b_metric_population_contract_v1.yaml"]
    step2=json.loads((STEP2/"heatmap_step2_manifest_v1.json").read_text())
    manifest={"schema_version":"maideup_heatmap_step3c_manifest_v1","status":status,"analysis_namespace":"PROTOCOL_NATIVE",
              "positive_class":"AI GENERATED","validity_rule":"Step-2 valid_prediction True; terminal invalid excluded from confusion counts",
              "formulas":{"f1_ai":"2*tp_ai/(2*tp_ai+fp_ai+fn_ai)","precision_ai":"tp_ai/(tp_ai+fp_ai)","recall_ai":"tp_ai/(tp_ai+fn_ai)","zero_denominator":0},
              "primitive_rows":3600,"display_rows":4000,"governing_contracts":[artifact(p) for p in contracts],
              "canonical_step2_tables":step2["outputs"],"scripts":[artifact(ROOT/"scripts/build_maideup_heatmap_step3c_v1.py"),artifact(ROOT/"scripts/finalize_maideup_heatmap_step3c_v1.py")],
              "tests":[artifact(ROOT/"tests/test_maideup_heatmap_step3c_v1.py")],"legacy_references":[artifact(p) for p in sorted(set(ref_paths))],
              "calculation_validation":validation,"reconciliation_status":"PASS" if not failures else "FAIL",
              "outputs":{name:artifact(path) for name,path in (("primitive_metrics",primitive_path),("display_metrics",display_path),("reconciliation",recon_path),("validation",validation_path),("audit",audit_path))}}
    manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    checksums=OUT/"heatmap_step3c_checksums.sha256"
    checksums.write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.is_file() and p!=checksums))
    print(json.dumps({"status":status,"expected_exact":3440,"legacy_failures":len(failures),"max_legacy_delta":max_delta,"display_values":len(display_keys)},sort_keys=True))

if __name__=="__main__": main()
