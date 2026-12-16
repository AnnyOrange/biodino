"""Write curated label-candidate and eval-overlap tables (numbers pulled from study_table.csv / join_key_parse.csv)."""
import csv, pandas as pd
BASE = "/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_curation_inventory_20261113"
st = pd.read_csv(BASE + "/study_table.csv").set_index("study")
jk = pd.read_csv(BASE + "/join_key_parse.csv").set_index("study")
def est(s): return int(st.loc[s, "est_total_4TB_15TB"]) if s in st.index else 0
def mix(s): return float(st.loc[s, "mix_share"]) if s in st.index else 0.0
def pr(k): return jk.loc[k, "parse_rate"] if k in jk.index else ""
TC = ["TCGA/TCGA-COAD", "TCGA/TCGA-READ", "TCGA/TCGA-LUAD", "TCGA/TCGA-LUSC"]
# verdict: SAFE / CAUTION (same label type as an eval task but different source; or strong shortcut) / FORBIDDEN
C = [
 # study, label, join key, local table?, parse_rate key, est coverage frac of study, shortcut, eval relation, verdict
 ("TCGA (15TB r9) COAD/READ/LUAD/LUSC", TC, "TCGA project = organ+cancer type (4 cls); slide/patient barcode -> GDC clinical (MSI, stage, survival, mutations)", "meta.project / meta.slide (100% of pathology records)", "project: in meta (local). clinical: GDC, not local, api.gdc.cancer.gov unreachable from zxr", None, 1.0,
  "project label is constant within slide; slide/site (TSS code) & scanner batch shortcuts; COAD vs READ largely site-defined", "LC25000 (lung aca/scc, colon aca) = same label type, different source; MoNuSeg: 10/51 patients are in our TCGA set (measured by barcode); PanNuke/CoNIC contain TCGA-derived tiles (not identifiable)", "CAUTION"),
 ("idr0043 HPA tissue atlas (IHC, 3000px RGB)", ["idr0043-uhlen-humanproteinatlas"], "tissue/organ, normal vs cancer, antibody/gene, staining level/location", "path: <batch>/<dir id>/norm_<image id>_<A|B>_<x>_<y> -> IDR idr0043 annotation (image-level)", "not local (IDR idr-metadata on GitHub; GitHub unreachable from zxr; IDR web reachable, JSON API timed out)", "idr0043", None,
  "antibody/gene constant per directory; batch (ftp drop) ~ acquisition era", "HPA is the source of CHAMMI-HPA and hpa-subcellular (Cell Atlas IF, different images); subcellular-location annotation = forbidden label type; gene/antibody identity = same source org (forbidden); tissue/organ & cancer labels: no direct eval task", "SAFE for tissue/organ/cancer-type only; FORBIDDEN for gene/antibody & subcellular location"),
 ("JUMP cpg0016 (Cell Painting, U2OS)", ["0-large-model-dataset/58-cpg0016"], "perturbation (JCP compound ID / ORF gene / CRISPR gene), negcon/poscon", "path: source_N/<batch>/images/<plate barcode>__<ts>/Images/rRRcCCfFF -> JUMP plate.csv/well.csv/compound|orf|crispr.csv", "not local (jump-cellpainting/datasets on GitHub; cellpainting-gallery S3 root answered HTTP 200 but listing timed out)", "58-cpg0016", None,
  "very strong plate/batch/source & well-position effects; most wells single-dose compounds with tiny effect; needs plate-held-out", "same label type as CHAMMI-CP (LINCS compounds, cpg0004) and rxrx3-core/rxrx1 (gene perturbation), different sources", "CAUTION"),
 ("CPJUMP1 (Cell Painting pilot)", ["0-large-model-dataset/57-CPJUMP1"], "compound / ORF / CRISPR with matched target genes; cell line (U2OS/A549); timepoint", "path: source_4/images/<batch>/images/<plate BR...>__<ts>/Images/rRRcCCfFF -> CPJUMP1 platemaps (GitHub 2024_Chandrasekaran)", "not local", "57-CPJUMP1", None,
  "timepoint & cell line are plate-level (batch name in path)", "same as cpg0016", "CAUTION"),
 ("idr0006 Fong nuclear bodies (genome-scale screen)", ["idr0006-fong-nuclearbodies"], "tagged/screened gene and its nuclear-body localization (study design to verify in idr0006 description)", "plate <id>_.../TimePoint_1/<plate>_<well>_s<f>_w<c> -> IDR screen annotation", "not local", "idr0006", None,
  "plate effects", "localization label type = CHAMMI-HPA / hpa-subcellular; gene identity ~ perturbation label type", "FORBIDDEN for localization; CAUTION for gene"),
 ("idr0061 Wolf spindle positioning (RNAi screen)", ["idr0061-wolf-spindlepositioning"], "siRNA/gene", "BSF plate + 'H - 1' well + fld -> IDR annotation", "not local", "idr0061", None, "plate effects", "rxrx1 label type", "CAUTION"),
 ("idr0017 Breinig drug screen (LOPAC x KRAS isogenic HCT116)", ["idr0017-breinig-drugscreen"], "compound, cell-line genotype", "plate dir (X-Man_LOPAC_Xnn) + well 'L - 21' -> IDR annotation", "not local", "idr0017", None, "genotype & library plate are plate-level", "compound identity ~ CHAMMI-CP label type", "CAUTION"),
 ("idr0003 Breker yeast GFP library", ["idr0003-breker-plasticity"], "ORF (GFP-tagged protein), localization change", "SDx/pN/<well>--W<nnn> -> IDR annotation", "not local", "idr0003", None, "plate effects", "CyCLoPs = yeast GFP-collection protein localization (same label type, same strain-collection family); ORF identity implies localization", "FORBIDDEN"),
 ("idr0011 Ledesma-Fernandez yeast deletion x kinetochore reporter", ["idr0011-ledesmafernandez-dad4"], "deleted gene", "PlateN/... _<well>_ -> IDR annotation", "not local", "idr0011", None, "plate effects; parse rate only ~54% with current regex", "yeast imaging like CyCLoPs but label = deletion gene, not localization", "CAUTION"),
 ("idr0116 nPOD pancreas (STEM nanotomy)", ["idr0116-deboer-npod"], "donor disease status (T1D / autoAb+ / control)", "filename norm_<case id>-... -> IDR annotation", "not local", "idr0116", None, "donor-level label with only 25 donors in sample (n_distinct case) -> donor-identity shortcut", "no eval overlap", "SAFE (weak, donor-held-out only)"),
 ("idr0109 Zaritsky melanoma PDX", ["idr0109-zaritsky-melanoma"], "metastatic efficiency high/low", "path .../png/<high|low>/<mNNN>/", "path-derived (local)", "idr0109", None, "6 PDX lines in sample -> label == line identity", "no eval overlap", "SAFE but near-useless (6 groups)"),
 ("idr0107 Morgan HEI10 (Arabidopsis)", ["idr0107-morgan-hei10"], "genotype WT / HEI10 OX / hei10+-", "path dir name", "path-derived (local)", "idr0107", None, "genotype confounded with slide/plant", "no eval overlap", "SAFE (small)"),
 ("idr0033 Rohban ORF (BBBC037)", ["idr0033-rohban-pathways"], "ORF overexpressed gene/pathway", "5-digit plate dir + well + site -> IDR/BBBC037 metadata", "not local", "idr0033", None, "plate effects", "gene-perturbation label type (rxrx3-core)", "CAUTION"),
 ("idr0035 Caie = BBBC021 (MCF7 compounds)", ["idr0035-caie-drugresponse"], "compound, concentration, MoA", "Week plate + well -> BBBC021_v1_image.csv (+moa.csv)", "LOCAL: benchmark/Generation/BBBC021/BBBC021_v1_{image,compound,moa}.csv; measured join 419/453=92.5% to compound, 107/453=23.6% to MoA", "idr0035", None, "plate/week batch effects", "BBBC021 is in the benchmark (Generation/channel-reconstruction) and a standard MoA benchmark", "FORBIDDEN"),
 ("idr0016/idr0036 BBBC022 compounds", ["idr0016-wawer-bioactivecompoundprofiling5", "idr0036-gustafsdottir-cellpainting"], "compound", "plate + well -> IDR/BBBC022 metadata", "not local", None, None, "plate effects", "CHAMMI-CP label type", "CAUTION"),
 ("Ounkomol (Allen Cell hiPSC)", ["0-large-model-dataset/4-Ounkomol et al"], "tagged structure (zo1, sec61_beta, ...)", "archive name in path", "path-derived (local)", None, None, "", "same source (Allen Institute hiPSC) as chammi-allen-task1/2 and allen-cell-volume", "FORBIDDEN"),
 ("LIVECell / Cellpose / DSB(BBBC038) / CTC / DeepCell / BioSR / FMD (0-large-model-dataset)", ["0-large-model-dataset/9-LIVECell", "0-large-model-dataset/11-Cellpose", "0-large-model-dataset/30-DSB", "0-large-model-dataset/25-CTC", "0-large-model-dataset/10-DeepCell_new", "0-large-model-dataset/17-BioSR", "0-large-model-dataset/2-FMD"], "cell line (LIVECell filename), structure (BioSR), etc.", "path", "path-derived", None, None, "", "these ARE eval datasets (livecell seg/count incl. livecell_test_images seen in pool paths; cellpose; bbbc038; ctc; tissuenet-family; BioSR/FMD generation)", "FORBIDDEN"),
 ("idr0072 / idr0078 / idr0145 subcellular-localization studies", ["idr0072-schormann-subcellref", "idr0078-mattiazziusaj-endocyticcomp", "idr0145-ho-replicationstress"], "compartment / localization", "path", "not local", None, None, "", "localization label type = CHAMMI-HPA, hpa-subcellular, cyclops", "FORBIDDEN"),
 ("Imaging modality (15TB method_label / imaging_modality)", None, "modality (widefield, brightfield, light-sheet, STEM, ...)", "meta field (100% in 15TB r0; 100% in r9 via method_label|imaging_modality)", "in meta (local)", None, None, "assigned per dataset by rule (method_confidence=oid_rule_dataset_declared) -> equals study identity", "no eval task on modality", "SAFE (low value, = study ID)"),
 ("Organism / imaging method per study (studies.xlsx)", None, "organism, imaging method", "study name -> /mnt/deepcad_nfs/000-LM-dataset-preprocessed/studies.xlsx (130 rows)", "LOCAL (study-level; some rows look misaligned, verify)", None, None, "study-level -> equals study identity", "no direct eval", "SAFE (low value)"),
 ("idr0015 Tara Oceans / idr0090 malaria / idr0099 beetle", ["idr0015-colin-taraoceans", "idr0090-ashdown-malaria", "idr0099-jain-beetlelightsheet"], "sample station / experiment / timepoint only", "plate/experiment dir", "not local", None, None, "labels would be batch/sample-type -> pure shortcut", "no eval overlap", "NOT USEFUL"),
 ("1TB pool (webds_micro_100k)", None, "none", "original_path /data/webds_micro_100k... (0/200 exist); dataset_name empty 100%; oid matched 4TB oids for only 200/44,586 sampled", "none", None, None, "", "unknown composition", "UNUSABLE"),
]
rows = []
for name, studies, label, key, table, pk, _, shortcut, evrel, verdict in C:
    rows.append({"candidate": name, "label_columns": label, "join_key": key, "label_table": table,
                 "path_parse_rate_sampled": pr(pk) if pk else "",
                 "est_samples_4TB_15TB": sum(est(s) for s in studies) if studies else "",
                 "train_mix_share": round(sum(mix(s) for s in studies), 5) if studies else "",
                 "shortcut_risk": shortcut, "eval_relation": evrel, "verdict": verdict})
with open(BASE + "/label_candidates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
OV = [
 ("chammi-hpa-task1/2, hpa-subcellular", "HPA Cell Atlas IF, subcellular location", "idr0043 (HPA tissue IHC, 14.4% mix); idr0025/20-HPA not seen in sample", "subcellular location & gene/antibody from HPA", "FORBIDDEN"),
 ("chammi-cp-task1-3", "Cell Painting LINCS (cpg0004) compound", "cpg0016 (20.0% mix), CPJUMP1 (3.7%), BBBC022 idr0016/0036, idr0033", "compound identity in Cell Painting", "CAUTION (different source; disclose; prefer excluding compound labels or report CHAMMI-CP as non-independent)"),
 ("rxrx1-cross, rxrx3-core", "Recursion siRNA / CRISPR gene perturbation", "JUMP ORF/CRISPR plates, idr0006/0061 siRNA, idr0033 ORF", "gene-perturbation identity", "CAUTION (no Recursion images found in pools)"),
 ("chammi-allen-task1/2, allen-cell-volume", "Allen Institute hiPSC", "0-large-model-dataset/4-Ounkomol et al (0.24% mix)", "any Allen-derived label", "FORBIDDEN"),
 ("cyclops-protein-loc", "yeast GFP collection localization", "idr0003 (1.6% mix), idr0078, idr0145/0140", "yeast ORF identity / localization", "FORBIDDEN"),
 ("bbbc048-cellcycle", "Jurkat imaging-flow cell-cycle phase", "none found; idr0041 mitotic atlas not in sample", "cell-cycle/mitotic-stage labels", "FORBIDDEN if added"),
 ("bbbc005, bbbc013", "synthetic / U2OS counts, translocation", "none found in sample", "-", "n/a"),
 ("bbbc038 (seg/det)", "DSB2018", "0-large-model-dataset/30-DSB (images in pool, tiny share)", "any DSB label/mask", "FORBIDDEN"),
 ("livecell seg/count", "LIVECell", "0-large-model-dataset/9-LIVECell incl. livecell_test_images", "cell line / masks / counts", "FORBIDDEN"),
 ("cellpose, tissuenet, multimodal_cellseg", "Cellpose / DeepCell", "11-Cellpose, 10-DeepCell_new (DynamicNuclearNet)", "masks / labels", "FORBIDDEN"),
 ("ctc (tracking)", "Cell Tracking Challenge", "0-large-model-dataset/25-CTC (0.1% mix)", "any CTC label", "FORBIDDEN"),
 ("monuseg, pannuke, conic (+ conic count/det)", "TCGA-derived H&E (MoNuSeg), Lizard/PanNuke", "TCGA COAD/READ/LUAD/LUSC (9.6% mix); 10/51 MoNuSeg patients present", "nucleus masks/types; any label on those 10 patients", "FORBIDDEN for nucleus-level labels; exclude those patients from any slide-level SFT"),
 ("lc25000, nct-crc-he(-1k/-100, crc-val-he-7k), pathmnist", "H&E lung/colon cancer type, CRC tissue class", "TCGA COAD/READ/LUAD/LUSC", "cancer type / organ (LUAD vs LUSC vs COAD)", "CAUTION (same label type, different source)"),
 ("pcam, midog25-atypical, nucls_qc", "Camelyon breast LN, mitosis, TCGA-BRCA", "TCGA tiles have no BRCA (manifest only COAD/READ/LUAD/LUSC)", "metastasis / mitosis labels", "n/a (none in pool)"),
 ("MedMNIST (blood/breast/chest/derma/oct/organ*/pneumonia/retina/tissue)", "non-microscopy & pathology", "pathmnist=NCT-CRC (see above); others none", "-", "n/a"),
 ("BBBC021 / BioSR / FMD / DeepLIIF (Generation)", "benchmark Generation folder", "idr0035=BBBC021 (0.13%), 17-BioSR, 2-FMD", "compound/MoA, structure", "FORBIDDEN"),
]
with open(BASE + "/eval_overlap.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["eval_task", "eval_source_label_type", "training_study_in_pool", "label_affected", "verdict"]); w.writerows(OV)
print(pd.read_csv(BASE + "/label_candidates.csv")[["candidate", "est_samples_4TB_15TB", "train_mix_share", "path_parse_rate_sampled", "verdict"]].to_string())
