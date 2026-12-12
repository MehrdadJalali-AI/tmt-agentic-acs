# Pre-registration — fill in BEFORE `python scripts/20_evaluate.py --final`

`20_evaluate.py --final` refuses to run while this file still contains `____`.
It evaluates `test` and `test_temporal` exactly once and then writes `results/main/final/LOCK`.

- Date: ____
- Code version (git commit or package zip SHA256): ____
- Primary outcome: ACS during the index encounter (`label_acs`; docs/01 §4)
- Primary horizon: T3
- Primary endpoint: AUPRC on `test` (patient-level bootstrap 95% CI)
- Primary comparison: full TMT (`main_T3`, 5-seed ensemble) vs best baseline on validation: ____
- Secondary endpoints: AUROC; Brier; calibration slope/intercept; NPV and % ruled out at sensitivity >= 0.99;
  PPV at specificity >= 0.95; net benefit 1–30 %
- Operating thresholds: fixed on the validation split (written in results/main/val/metrics.json)
- Secondary data: `test_temporal` (anchor_year_group ____)
- Subgroups: sex, age band, race group (reporting only), CKD
- Sensitivity analyses planned: ____
