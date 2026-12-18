# E0 report, Ganna's parts: DRAFT text (not the report)

**What this file is:** a working draft of the data parts of `docs/reports/E0_report.md` (PR #73): the **Data** and
**Twins** paragraphs of section 1, section 6, and the data lines of section 7. It is meant to be pasted into the
report after review, then deleted. Nothing here is a result. Every `{{...}}` is filled from the table or file named
in it; no number is typed from memory. Numbers that are written out come from the files named in the
"Sources" line of each block (checked 18 Dec 2026).

**ملاحظات بالمصري:** كل بلوك تحت فيه (١) الجملة الإنجليزي اللي تتحط في التقرير، (٢) ملاحظة عربي لك: إيه اللي
اتاخد منين وإيه اللي لسه لازم يتملّي. الأرقام المكتوبة جاية من تقرير DATA-4 وPREREG_E0 وDECISIONS.
أي حاجة فيها `{{...}}` مستنية نتايج الـ grid أو قرار الفريق.

---

## Block 1: section 1, "Data" paragraph (replaces the paragraph in the skeleton only if the team agrees)

**Purpose:** Gate 1 report, section 1. The skeleton's paragraph is already close; this version adds the duplicate
and conflict facts that explain why twins and a ceiling are reported.

> **Data.** CICIoT2023 after cleaner v1 (D8): 46,775,660 network-flow records in 33 attack types and benign
> traffic (34 labels), grouped into 8 classes (Benign, DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai). Duplicate
> records are marked, not deleted. On the 35 model inputs 73.9% of records have at least one exact copy in the
> file, and 39.2% sit in a group of identical rows that carries labels of more than one family. Because of that, no
> model on these features can exceed 0.955 8-class and 0.997 7-class macro-F1 on protocol A test folds (DATA-4
> ceiling). Two of the dataset's 37 features are never model inputs: `IAT` (D9) and `Number` ... {{keep the
> skeleton's sentences on `IAT` and `Number` unchanged}}.

**Sources:** `results/data/ciciot2023_quality_v1.md` sections 1-3 (rows, duplicates 73.9% with `no_iat`, cross-family
conflicts 39.2%, ceiling 0.955 / 0.997).

**ملاحظة:** الـ 73.9% والـ 39.2% هما لـ 36 feature (`no_iat`)؛ DATA-4 بيقول إن 35 feature (من غير `Number`) تدّي
نفس الأرقام بالظبط، فمينفعش أكتب إنها أرقام الـ 35 إلا لو Kareem وافق على الصياغة. **تأكدي من Kareem** (reviewer DATA-4).

---

## Block 2: section 1, "Twins" paragraph

**Purpose:** section 1, last paragraph before "Runs".

> **Twins.** A test record whose 35 feature values equal a record anywhere in the fold's training block (all
> training rows, not only the training sample) is a *twin*; twin status is computed with the DATA-4 feature keys
> (`fqml.data.quality.feature_set_keys`). {{log `test_twin_share`, range over A folds, from t11 of #93}} of protocol A
> test records have one (DATA-4: 67-73%). Every score is also given on records without a twin (section 6), since
> those measure learning rather than recall.

**Sources:** PREREG_E0 section 2 (definition), DATA-4 (67-73%), #93 `t11_twin_share.csv` for the E0 number.

**ملاحظة:** الرقم النهائي لازم ييجي من `t11` في `scripts/make_e0_tables.py` على الـ log النهائي، مش من DATA-4.
#93 لسه عليه تعديل مطلوب من Nouran (`best_variant` بيختار بـ test)، فمستنيين الـ head الجديد.

---

## Block 3: section 6, "Scores with and without twins"

**Purpose:** replaces the three paragraphs of section 6 once t10 / t10b / t11 exist.

> ## 6. Scores with and without twins
>
> A twin is a test row whose 35 feature values equal a row in the fold's training block. {{t11: range over A folds}}
> of protocol A test rows have a twin (DATA-4: 67-73%). Scores on rows without a twin measure what a model learned
> rather than recalled.
>
> **Table 5.** 8-class macro-F1, protocol A, mean +- sd over folds. {{paste t10 from `results/e0_tables/`}}
>
> {{One sentence from t10b: does any comparison in Table 1 change sign or size on no-twin rows? Say "no
> comparison changes sign" only if the column "same sign as all rows" is "yes" for all six.}} (7-class in the appendix.)
>
> **Protocol C** has no no-twin scores in this report. Its twin is a CICIoMT2024 row equal on the 35 features to a
> CICIoT2023 training row of the scored model's fold (DATA-8b spec section 6); the runner's protocol C path does not
> mark these rows yet, so every protocol C score is on all test rows. {{Cross-dataset twin share per fold and
> family from `results/data/ciciomt2024_cross_dataset_twins.json`, once PR #104's script has run on the
> workstation; otherwise write "not measured".}}

**Sources:** PREREG_E0 section 2; DATA-8b spec section 6; #93 tables t10, t10b, t11; PR #104 (script, not run on real data).

**ملاحظة:** الجزء الخاص بـ protocol C مكتوب بنفس صياغة الـ skeleton. لو سكربت #104 اتشغّل قبل Gate 1 (محتاج إذن
Nouran للملف)، املي الـ placeholder؛ لو لأ، اكتبي "not measured" ولا تحطّي أي رقم تقديري.

---

## Block 4: section 7, data lines (limitations)

**Purpose:** two bullets for section 7. Both are descriptions of the data, not of results.

> - **Duplicates and conflicts cap every model.** Identical feature rows carry different labels (cross-family
>   conflicts in 39.2% of rows on the model inputs; DoS 61.1%, DDoS 39.6%), so on protocol A test folds no model on
>   these features can exceed 0.955 8-class and 0.997 7-class macro-F1 (the DATA-4 reference; for macro-F1 it is the
>   agreed reference, not a strict maximum). Scores are therefore read against that ceiling and, in section 6, on
>   rows with no twin.
> - **One lab, one capture per attack, row order assumed.** Every attack type is one contiguous capture, so a time
>   block is a block of that capture; row order is assumed, not proven (DATA-1b: `IAT` is not a clock). Window-correlated
>   features are kept (`Tot sum`, `Rate`; see the first bullet).
> - **Protocol C status.** {{choose one, with the date: run / run on "C-features" / moved to Phase 2}}. Facts on
>   18 Dec 2026: DATA-8b spec v2 (#100) and the protocol C code (#101) are approved and still open; the feature
>   stability audit DATA-9 has not been run (draft script in #105, no thresholds written down yet); the cross-dataset
>   twin report has not been run (#104); the cut-off moved from 11 Dec to 16 Dec 12:00 and has passed, and the new
>   date is pending from Nouran. If C is not run, write "Protocol C moved to Phase 2" and say why; do not report
>   partial C numbers.

**Sources:** `results/data/ciciot2023_quality_v1.md` (conflicts per family, ceiling), `results/data/` DATA-1b note,
PR status read from GitHub on 18 Dec 2026.

**ملاحظة:** الـ "Protocol C status" هو الوحيد اللي قراره عند الفريق (Nouran بتحدد التاريخ الجديد). الحقايق اللي
فوق مأخوذة من حالة الـ PRs النهاردة، فأعيدي فحصها قبل ما تحطّيها في التقرير.

---

## Open points before this goes into #73
1. Kareem confirms the 36- versus 35-feature wording of the duplicate and conflict numbers (Block 1).
2. #93's final head, so t10, t10b and t11 exist for the final log.
3. The C status line (Block 4) after Nouran sets the new date.
4. Nothing from the protocol A fold 0 first pass goes in (skeleton rule).
