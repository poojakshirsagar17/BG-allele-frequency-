import re
import time
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ENSEMBL_SERVER = "https://rest.ensembl.org"
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def parse_input_excel(filepath: str) -> pd.DataFrame:
    """Reads gyp.xlsx, forward-fills blood group system names, and parses hg38 coordinates."""
    df = pd.read_excel(filepath)
    first_col = df.columns[0]  # e.g., 'n=2002'
    df["System"] = df[first_col].ffill()
    df["Cohort_Label"] = f"Study Cohort ({first_col})"

    coords = df["hg38"].astype(str).str.extract(r"chr(?P<chrom>[\w]+):(?P<pos>\d+)")
    df["chrom"] = coords["chrom"]
    df["pos"] = coords["pos"].astype(int)

    def extract_cdna_base(dna_str: str) -> str:
        dna_str = str(dna_str).strip()
        if ">" in dna_str:
            return dna_str.split(">")[-1].upper()
        match = re.search(r"([ACGT])$", dna_str, re.IGNORECASE)
        return match.group(1).upper() if match else ""

    df["cdna_base"] = df["DNA change"].apply(extract_cdna_base)
    return df


def fetch_ensembl_strand_and_rsid(chrom: str, pos: int) -> tuple[str, int]:
    """Finds the overlapping SNP rsID (including multiallelic SNPs) and gene strand at GRCh38."""
    url = f"{ENSEMBL_SERVER}/overlap/region/human/{chrom}:{pos}-{pos}?feature=variation;feature=gene"
    resp = requests.get(url, headers={"Content-Type": "application/json"}, timeout=30)
    resp.raise_for_status()
    items = resp.json()

    strand = 1
    rsid = None
    for item in items:
        if item.get("feature_type") == "gene" and item.get("biotype") == "protein_coding":
            strand = item.get("strand", 1)
        elif item.get("feature_type") == "variation" and str(item.get("id", "")).startswith("rs"):
            alleles = item.get("alleles", [])
            # Accept any single-nucleotide SNP (biallelic or triallelic)
            if len(alleles) >= 2 and all(len(a) == 1 for a in alleles):
                rsid = item["id"]
    print(f"Resolved chr{chrom}:{pos} -> {rsid} (strand={strand})")
    return rsid, strand


def fetch_population_frequencies(rsid: str) -> pd.DataFrame:
    """Downloads population-level allele frequencies for an rsID from Ensembl."""
    url = f"{ENSEMBL_SERVER}/variation/human/{rsid}?pops=1"
    resp = requests.get(url, headers={"Content-Type": "application/json"}, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    rows = []
    for pop_entry in data.get("populations", []):
        rows.append({
            "population": pop_entry["population"],
            "genomic_allele": pop_entry["allele"].upper(),
            "frequency": float(pop_entry["frequency"]),
        })
    df_pops = pd.DataFrame(rows)
    print(f"  Downloaded {len(df_pops)} population frequency records for {rsid}")
    return df_pops


def lookup_freq(pop_df: pd.DataFrame, candidate_codes: list[str], genomic_base: str) -> float:
    """Finds the allele frequency using the first matching Ensembl population code."""
    if pop_df.empty:
        return np.nan
    for code in candidate_codes:
        sub = pop_df[
            (pop_df["population"] == code)
            & (pop_df["genomic_allele"] == genomic_base)
        ]
        if not sub.empty:
            return float(sub["frequency"].iloc[0])
    return np.nan


def build_benchmark_matrix(df: pd.DataFrame, target_databases: dict[str, list[str]]) -> pd.DataFrame:
    """Maps cohort alleles to genomic alleles and aggregates frequencies across selected databases."""
    cohort_col = df["Cohort_Label"].iloc[0]
    matrix_rows = []

    pos_cache = {}
    for chrom, pos in df[["chrom", "pos"]].drop_duplicates().itertuples(index=False):
        rsid, strand = fetch_ensembl_strand_and_rsid(chrom, pos)
        pop_df = fetch_population_frequencies(rsid) if rsid else pd.DataFrame()
        pos_cache[(chrom, pos)] = (rsid, strand, pop_df)
        time.sleep(0.15)

    for _, row in df.iterrows():
        rsid, strand, pop_df = pos_cache[(row["chrom"], row["pos"])]
        genomic_base = COMPLEMENT[row["cdna_base"]] if strand == -1 else row["cdna_base"]

        record = {
            "System": row["System"],
            "rsID": rsid,
            "Allele": f"{row['allele']} ({row['DNA change']})",
            cohort_col: row["frequency"],
        }

        for display_name, pop_codes in target_databases.items():
            record[display_name] = lookup_freq(pop_df, pop_codes, genomic_base)

        matrix_rows.append(record)

    return pd.DataFrame(matrix_rows)


def plot_benchmark_heatmap(matrix_df: pd.DataFrame, output_path: str = "allele_frequency_heatmap.png"):
    """Generates a publication-ready annotated allele frequency heatmap."""
    plot_df = matrix_df.set_index("Allele").drop(columns=["System", "rsID"])
    # Clean column headers for plot readability
    plot_df.columns = [c.replace(" (", "\n(") for c in plot_df.columns]

    plt.figure(figsize=(13, max(4.5, len(plot_df) * 0.9)))
    sns.set_theme(style="white", font_scale=1.0)

    ax = sns.heatmap(
        plot_df,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=1.2,
        linecolor="white",
        cbar_kws={"label": "Allele Frequency", "shrink": 0.85},
    )

    ax.set_title("Blood Group Allele Frequency Benchmark Across Global & Regional Databases", fontsize=13, pad=16, fontweight="bold")
    ax.set_xlabel("Population Databases", fontsize=11, labelpad=10, fontweight="bold")
    ax.set_ylabel("Blood Group Allele", fontsize=11, labelpad=10, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved heatmap to {output_path}")


if __name__ == "__main__":
    # Each column checks primary and fallback Ensembl population identifiers
    DATABASES = {
        "1000G Global": ["1000GENOMES:phase_3:ALL"],
        "1000G South Asian": ["1000GENOMES:phase_3:SAS"],
        "1000G East Asian": ["1000GENOMES:phase_3:EAS"],
        "1000G European": ["1000GENOMES:phase_3:EUR"],
        "1000G African": ["1000GENOMES:phase_3:AFR"],
        "1000G American": ["1000GENOMES:phase_3:AMR"],
        "gnomAD Global": ["gnomADg:ALL", "gnomADe:ALL"],
        "gnomAD South Asian": ["gnomADg:sas", "gnomADe:sas"],
        "TOPMed": ["TOPMed"],
        "ALFA Global": ["ALFA:SAMN10492695", "ALFA:SAMN10492705"],
    }

    input_df = parse_input_excel("gyp.xlsx")
    benchmark_df = build_benchmark_matrix(input_df, DATABASES)
    benchmark_df.to_excel("benchmarked_frequencies.xlsx", index=False)
    plot_benchmark_heatmap(benchmark_df, "allele_frequency_heatmap.png")