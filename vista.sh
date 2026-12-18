#!/usr/bin/env bash
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
set -euo pipefail

if [[ "${1:-}" != _worker ]]; then
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    cd "$ROOT"
fi
mkdir -p logs

if [[ "${1:-}" == _worker ]]; then
    phase="${2:?phase}"
    shards="${3:?shards}"
    module purge
    module load TACC gcc/14.2.0 cuda/12.6 python3/3.11.8
    source "${LATENTFLOW_VENV:-$PWD/.venv}/bin/activate"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
    if [[ "$phase" == report ]]; then
        exec python -u report.py --results "${LATENTFLOW_OUTPUT:-results}"
    fi
    if [[ "$phase" == lf_audit ]]; then
        exec python -u seed42_audit.py --results "${LATENTFLOW_OUTPUT:-results}"
    fi
    if [[ "$phase" == reuse_tables ]]; then
        for block in headline repeats ablations efficiency; do
            python -u reuse_report.py "$block" --results "${LATENTFLOW_OUTPUT:-results}"
        done
        exit 0
    fi
    if [[ "$phase" == lf_profile42 ]]; then
        exec python -u seed42_efficiency.py --data "${LATENTFLOW_DATA:-data}" \
            --results "${LATENTFLOW_OUTPUT:-results}" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$shards"
    fi
    if [[ "$phase" == budget_pilot || "$phase" == budget42 || "$phase" == budget_repeats || \
          "$phase" == serving_replay || "$phase" == serving_report || "$phase" == budget_report || \
          "$phase" == budget_five_report ]]; then
        case "$phase" in
            budget_pilot) mode=budget; settings=(--pilot) ;;
            budget42) mode=budget; settings=() ;;
            budget_repeats) mode=budget; settings=(--seeds 43 44 45 46) ;;
            serving_replay) mode=profile; settings=() ;;
            serving_report) mode=profile_report; settings=() ;;
            budget_report) mode=budget_report; settings=() ;;
            budget_five_report) mode=budget_report; settings=(--seeds 42 43 44 45 46) ;;
        esac
        exec python -u final_checks.py "$mode" --data "${LATENTFLOW_DATA:-data}" \
            --results "${LATENTFLOW_OUTPUT:-results}" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
            --shards "$shards" "${settings[@]}"
    fi
    if [[ "$phase" == direct42 || "$phase" == direct42_audit || "$phase" == direct_repeats || "$phase" == direct_report ]]; then
        exec python -u direct_study.py "$phase" --data "${LATENTFLOW_DATA:-data}" \
            --results "${LATENTFLOW_OUTPUT:-results}" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$shards"
    fi
    if [[ "$phase" == repeats || "$phase" == ablations || "$phase" == controls ]]; then
        exec python -u reuse_run.py "$phase" --data "${LATENTFLOW_DATA:-data}" \
            --output "${LATENTFLOW_OUTPUT:-results}" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$shards"
    fi
    opts=()
    if [[ "$phase" == lf_pilot || "$phase" == lf_seed42 ]]; then
        opts+=(--latentflow-seed42)
        if [[ "$phase" == lf_pilot ]]; then phase=pilot; else phase=headline; fi
    fi
    exec python -u run.py "$phase" --data "${LATENTFLOW_DATA:-data}" --output "${LATENTFLOW_OUTPUT:-results}" \
        --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$shards" "${opts[@]}"
fi

submit() {
    local phase="$1" shards="$2" wall="$3" dependency="${4:-}"
    local opt=()
    [[ -z "${LATENTFLOW_ACCOUNT:-}" ]] || opt+=(--account="$LATENTFLOW_ACCOUNT")
    [[ -z "$dependency" ]] || opt+=(--dependency="afterok:$dependency")
    if (( shards > 1 )); then opt+=(--array="0-$((shards-1))%$shards"); fi
    local response id
    response="$(sbatch --parsable --chdir="$PWD" --job-name="lfclean_$phase" --time="$wall" \
        --output="$PWD/logs/%x.%A_%a.out" --error="$PWD/logs/%x.%A_%a.err" \
        "${opt[@]}" "$PWD/vista.sh" _worker "$phase" "$shards")"
    # Vista can emit its account and quota banner on stdout even with --parsable.
    id="$(awk -F';' '/^[0-9]+(;[^[:space:]]+)?$/ {print $1}' <<< "$response")"
    [[ "$id" =~ ^[0-9]+$ ]] || { printf '%s\n' "$response" >&2; return 1; }
    printf '%s\t%s\n' "$phase" "$id" >> logs/submitted.tsv
    printf '%s\n' "$id"
}

case "${1:-}" in
    seed42_start|start)
        pilot="$(SBATCH_PARTITION=gh-dev submit lf_pilot 1 01:00:00)"
        echo "pilot=$pilot"
        run="$(submit lf_seed42 "${SHARDS:-8}" 1-00:00:00 "$pilot")"
        echo "seed42=$run"
        audit="$(SBATCH_PARTITION=gh-dev submit lf_audit 1 00:20:00 "$run")"
        echo "audit=$audit"
        ;;
    pilot) submit pilot 1 01:00:00 ;;
    headline) submit lf_seed42 "${SHARDS:-8}" 1-00:00:00 "${AFTER_OK:-}" ;;
    repeats) submit repeats "${SHARDS:-12}" "${WALLTIME:-08:00:00}" "${AFTER_OK:-}" ;;
    profile42) submit lf_profile42 "${SHARDS:-2}" "${WALLTIME:-01:00:00}" "${AFTER_OK:-}" ;;
    controls) submit controls "${SHARDS:-6}" "${WALLTIME:-06:00:00}" "${AFTER_OK:-}" ;;
    ablations)
        if [[ -z "${AFTER_OK:-}" && ! -s "${LATENTFLOW_OUTPUT:-results}/seed42_gate/summary.json" ]]; then
            echo "Complete the seed-42 audit or provide its AFTER_OK dependency." >&2
            exit 1
        fi
        submit ablations "${SHARDS:-14}" "${WALLTIME:-12:00:00}" "${AFTER_OK:-}"
        ;;
    reuse_tables) SBATCH_PARTITION=gh-dev submit reuse_tables 1 00:45:00 "${AFTER_OK:-}" ;;
    direct42) submit direct42 "${SHARDS:-8}" "${WALLTIME:-01:30:00}" "${AFTER_OK:-}" ;;
    direct42_audit) SBATCH_PARTITION=gh-dev submit direct42_audit 1 00:20:00 "${AFTER_OK:-}" ;;
    direct_repeats) submit direct_repeats "${SHARDS:-12}" "${WALLTIME:-02:30:00}" "${AFTER_OK:-}" ;;
    direct_report) SBATCH_PARTITION=gh-dev submit direct_report 1 00:30:00 "${AFTER_OK:-}" ;;
    final_budget_start)
        pilot="$(SBATCH_PARTITION=gh-dev submit budget_pilot 1 00:45:00)"
        echo "budget_pilot=$pilot"
        budget="$(submit budget42 "${SHARDS:-8}" "${WALLTIME:-04:00:00}" "$pilot")"
        echo "budget42=$budget"
        report="$(SBATCH_PARTITION=gh-dev submit budget_report 1 00:15:00 "$budget")"
        echo "budget_report=$report"
        ;;
    final_budget_repeats)
        budget="$(submit budget_repeats "${SHARDS:-16}" "${WALLTIME:-08:00:00}" "${AFTER_OK:-}")"
        echo "budget_repeats=$budget"
        report="$(SBATCH_PARTITION=gh-dev submit budget_five_report 1 00:15:00 "$budget")"
        echo "budget_five_report=$report"
        ;;
    final_profiles)
        replay="$(submit serving_replay "${SHARDS:-4}" "${WALLTIME:-00:45:00}" "${AFTER_OK:-}")"
        echo "serving_replay=$replay"
        report="$(SBATCH_PARTITION=gh-dev submit serving_report 1 00:15:00 "$replay")"
        echo "serving_report=$report"
        ;;
    *) printf 'Usage: bash vista.sh {seed42_start|headline|repeats|profile42|controls|ablations|reuse_tables|direct42|direct42_audit|direct_repeats|direct_report|final_budget_start|final_budget_repeats|final_profiles}\n' >&2; exit 2 ;;
esac
