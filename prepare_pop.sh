#!/bin/bash
set -euo pipefail

INPUT=$1
OUTPUT=$2
THREADS=${3:-16}

REF="$INPUT/reference.fa"

mkdir -p "$OUTPUT"/{focal,outgroups,vcf,bed,estsfs}

shopt -s nullglob

FOCAL_BAMS=()
OUTGROUP_BCFS=()


# Task 1: Index the reference genome

samtools faidx "$REF"

minimap2 -x asm20 -I 32G \
    -d "$OUTPUT/reference.mmi" "$REF"


# Task 2: Align focal genomes

for fasta in "$INPUT"/focal/*.{fa,fasta,fna}; do

    name=$(basename "$fasta")
    name="focal_${name%.*}"

    minimap2 -ax asm20 \
        --secondary=no \
        -t "$THREADS" \
        -R "@RG\tID:$name\tSM:$name" \
        "$OUTPUT/reference.mmi" "$fasta" \
    | samtools view -u -F 0x104 - \
    | samtools sort -@ "$THREADS" \
        -o "$OUTPUT/focal/$name.bam"

    samtools index -c "$OUTPUT/focal/$name.bam"

    FOCAL_BAMS+=("$OUTPUT/focal/$name.bam")

done

if (( ${#FOCAL_BAMS[@]} < 2 )); then
    echo "ERROR: At least two focal genomes required."
    exit 1
fi


# Task 3: Create focal population all-sites VCF

bcftools mpileup \
    --threads "$THREADS" \
    -f "$REF" \
    -q 30 -Q 0 \
    -B -I \
    -a FORMAT/DP \
    -Ou "${FOCAL_BAMS[@]}" \
| bcftools call \
    -m --ploidy 1 \
    -Ou \
| bcftools +setGT \
    -Ou -- -t q -n . -i 'FMT/DP!=1' \
| bcftools +fill-tags \
    -Oz -o "$OUTPUT/vcf/population.all_sites.vcf.gz" \
    -- -t AC,AN,AF,NS

bcftools index -f "$OUTPUT/vcf/population.all_sites.vcf.gz"


# Task 4: Retain polymorphic SNPs
# Keep biallelic and multiallelic nucleotide sites.

bcftools view \
    -v snps \
    -i 'AN>0 && SUM(AC)>0 && MAX(AC)<AN' \
    -Oz -o "$OUTPUT/vcf/population.vcf.gz" \
    "$OUTPUT/vcf/population.all_sites.vcf.gz"

bcftools index -f "$OUTPUT/vcf/population.vcf.gz"


# Task 5: Create BED file of focal SNP coordinates

bcftools query \
    -f '%CHROM\t%POS0\t%POS\n' \
    "$OUTPUT/vcf/population.vcf.gz" \
    > "$OUTPUT/bed/sites.bed"

if [[ ! -s "$OUTPUT/bed/sites.bed" ]]; then
    echo "ERROR: No polymorphic SNPs found."
    exit 1
fi


# Task 6: Align outgroup genomes

for fasta in "$INPUT"/outgroups/*.{fa,fasta,fna}; do

    name=$(basename "$fasta")
    name="outgroup_${name%.*}"

    minimap2 -ax asm20 \
        --secondary=no \
        -t "$THREADS" \
        -R "@RG\tID:$name\tSM:$name" \
        "$OUTPUT/reference.mmi" "$fasta" \
    | samtools view -u -F 0x104 - \
    | samtools sort -@ "$THREADS" \
        -o "$OUTPUT/outgroups/$name.bam"

    samtools index -c "$OUTPUT/outgroups/$name.bam"


    # Task 7: Recover outgroup nucleotides at focal SNPs

    bcftools mpileup \
        --threads "$THREADS" \
        -f "$REF" \
        -R "$OUTPUT/bed/sites.bed" \
        -q 30 -Q 0 \
        -B -I \
        -a FORMAT/DP \
        -Ou "$OUTPUT/outgroups/$name.bam" \
    | bcftools call \
        -m --ploidy 1 \
        -Ou \
    | bcftools +setGT \
        -Ob -o "$OUTPUT/outgroups/$name.bcf" \
        -- -t q -n . -i 'FMT/DP!=1'

    bcftools index -f "$OUTPUT/outgroups/$name.bcf"

    OUTGROUP_BCFS+=("$OUTPUT/outgroups/$name.bcf")


    # Task 8: Create outgroup BED files

    bcftools query \
        -f '%CHROM\t%POS0\t%POS[\t%TGT]\n' \
        "$OUTPUT/outgroups/$name.bcf" \
        > "$OUTPUT/bed/$name.bed"

done

if (( ${#OUTGROUP_BCFS[@]} == 0 )); then
    echo "ERROR: No outgroup genomes found."
    exit 1
fi


# Task 9: Combine focal and outgroup genotypes

bcftools merge \
    --threads "$THREADS" \
    -m all \
    -Ou \
    "$OUTPUT/vcf/population.vcf.gz" \
    "${OUTGROUP_BCFS[@]}" \
| bcftools view \
    -T "$OUTPUT/bed/sites.bed" \
    -Oz -o "$OUTPUT/vcf/combined.vcf.gz"

bcftools index -f "$OUTPUT/vcf/combined.vcf.gz"


# Task 10: Create nucleotide genotype matrix

bcftools query \
    -f '%CHROM\t%POS\t%REF\t%ALT[\t%TGT]\n' \
    "$OUTPUT/vcf/combined.vcf.gz" \
    > "$OUTPUT/estsfs/nucleotides.tsv"


# Task 11: Extract focal population allele counts

bcftools query \
    -f '%CHROM\t%POS\t%REF\t%ALT\t%AC\t%AN\n' \
    "$OUTPUT/vcf/population.vcf.gz" \
    > "$OUTPUT/estsfs/population_counts.tsv"


# Task 12: Record focal and outgroup sample order

bcftools query -l "$OUTPUT/vcf/population.vcf.gz" \
    > "$OUTPUT/estsfs/focal_samples.txt"

bcftools query -l "$OUTPUT/vcf/combined.vcf.gz" \
    > "$OUTPUT/estsfs/all_samples.txt"

for bcf in "${OUTGROUP_BCFS[@]}"; do
    bcftools query -l "$bcf"
done > "$OUTPUT/estsfs/outgroup_samples.txt"


# Task 13: Create complete biallelic focal subset
# For comparison against original EST-SFS.

bcftools view \
    -m2 -M2 -v snps \
    -i 'F_MISSING=0' \
    -Oz -o "$OUTPUT/vcf/population.biallelic.complete.vcf.gz" \
    "$OUTPUT/vcf/population.vcf.gz"

bcftools index -f \
    "$OUTPUT/vcf/population.biallelic.complete.vcf.gz"

bcftools query \
    -f '%CHROM\t%POS0\t%POS\n' \
    "$OUTPUT/vcf/population.biallelic.complete.vcf.gz" \
    > "$OUTPUT/bed/biallelic.complete.bed"

bcftools query \
    -R "$OUTPUT/bed/biallelic.complete.bed" \
    -f '%CHROM\t%POS\t%REF\t%ALT[\t%TGT]\n' \
    "$OUTPUT/vcf/combined.vcf.gz" \
    > "$OUTPUT/estsfs/nucleotides.biallelic.tsv"


# Task 14: Generate summary statistics

bcftools stats "$OUTPUT/vcf/population.vcf.gz" \
    > "$OUTPUT/vcf/population.stats.txt"

bcftools stats "$OUTPUT/vcf/combined.vcf.gz" \
    > "$OUTPUT/vcf/combined.stats.txt"

echo "Focal genomes: ${#FOCAL_BAMS[@]}"
echo "Outgroup genomes: ${#OUTGROUP_BCFS[@]}"

echo "Total polymorphic SNPs:"
bcftools index -n "$OUTPUT/vcf/population.vcf.gz"

echo "Complete biallelic SNPs:"
bcftools index -n \
    "$OUTPUT/vcf/population.biallelic.complete.vcf.gz"

echo "Combined sites:"
bcftools index -n "$OUTPUT/vcf/combined.vcf.gz"

echo "Finished."
