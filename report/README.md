# Reports and presentation

Each report builds on the one before it: the later reports copy the earlier one and add new phases. The newest document is the most complete.

| Order | Document | Covers | Pages |
|---|---|---|---|
| 1 | [`honors_report.pdf`](honors_report.pdf) ([`.tex`](honors_report.tex)) | Honors report: Phases 1–6 (GAIL validation, CBF filter from pixels, IL comparison, diagnostics, remedies, locked-test evaluation) | 8 |
| 2 | [`progress_report.pdf`](progress_report.pdf) ([`.tex`](progress_report.tex)) | + Phase 7: why GAIL/AIRL fail on the lidar task, fixed recipe, demo-scaling study | 11 |
| 3 | [`progress_report2.pdf`](progress_report2.pdf) ([`.tex`](progress_report2.tex)) | + Phase 8: visual GAIL diagnosis and fix; + Phase 9: equal-budget visual DAgger v2 | 14 |
| — | [`honors_presentation_dec2026.pptx`](honors_presentation_dec2026.pptx) ([PDF](honors_presentation_dec2026.pdf)) | Advisor talk on the whole journey (Phases 1–9), with speaker notes | 30 slides |

Other files:
- `2024122004_honors_report.pdf`: an earlier 7-page export of the honors report, named for submission. It was built before the last edits to `honors_report.tex`.
- `refs.bib` is the bibliography for the honors report; `progress_refs.bib` is for both progress reports (it adds the adversarial-IL references).
- `figures/`: every figure used by the reports. Their generating scripts are in `../summer2/scripts/` and `../gail_airl_fixed/scripts/`.

The presentation PDF was exported before the last edits to the `.pptx`. Re-export it from PowerPoint or Keynote before sharing.

Build any report with `tectonic <name>.tex`, or upload the `.tex`, its `.bib` and `figures/` to Overleaf.
