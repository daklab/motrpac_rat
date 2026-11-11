#!/bin/bash
# Extract splice junctions (regtools) from the MoTrPAC PASS1B RNA-seq BAMs on a GCP VM
# in the bucket's region, so that only junction files leave GCP.
# Usage on the VM:
#   bash 15_bam_junctions_vm.sh setup
#   bash 15_bam_junctions_vm.sh run bam_urls.txt      # one gs:// URL per line
# The VM's service account cannot read the MoTrPAC bucket; the user's access token is
# written to /scratch/token from the local machine and refreshed every 30 min.
set -euo pipefail
BILL=knowles-comp-d-ee4e
STRAND=${STRAND:-FR}   # regtools -s; FR: 97% of chr1 junctions have GT-AG on the assigned strand (2% for RF)

case "$1" in
setup)
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential cmake git zlib1g-dev samtools mdadm parallel >/dev/null
  sudo mdadm --create /dev/md0 --level=0 --raid-devices=2 /dev/nvme0n1 /dev/nvme0n2 --run
  sudo mkfs.ext4 -q -F /dev/md0 && sudo mkdir -p /scratch && sudo mount /dev/md0 /scratch && sudo chmod 777 /scratch
  cd ~ && git clone -q https://github.com/griffithlab/regtools && mkdir -p regtools/build && cd regtools/build && cmake .. >/dev/null && make -j16 >/dev/null
  sudo cp ~/regtools/build/regtools /usr/local/bin/
  ;;
one)
  url=$2; v=$(basename "$url" _star_aligned.bam); out=/scratch/junc/$v.junc.gz
  [ -s "$out" ] && exit 0
  CLOUDSDK_AUTH_ACCESS_TOKEN_FILE=/scratch/token gcloud storage cp -q --billing-project=$BILL "$url" "${url%.bam}.bai" /scratch/bam/
  regtools junctions extract -a 8 -m 50 -M 500000 -s "$STRAND" /scratch/bam/$(basename "$url") | gzip > "$out.tmp"
  mv "$out.tmp" "$out"; rm -f /scratch/bam/${v}_star_aligned.ba?
  ;;
run)
  mkdir -p /scratch/bam /scratch/junc
  parallel -j 12 --joblog /scratch/joblog.tsv --retries 2 bash "$0" one {} :::: "$2"
  ;;
esac
