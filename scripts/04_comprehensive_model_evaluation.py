# ==============================================================================
# Script: Comprehensive Model Evaluation
# Purpose: Assess safety classification, retrieval and operational performance
# Date Created: 2026-12-07
# Date Updated: 2026-12-07
# ==============================================================================

from pathlib import Path
from math import sqrt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
CURRENT = ROOT / 'outputs/rag_evaluation_results_groq.csv'
BASELINE = ROOT / 'outputs_llama_baseline/rag_evaluation_results_groq.csv'
OUTPUT = ROOT / 'outputs/comprehensive_evaluation'
LABELS = ['safe_general', 'needs_support', 'out_of_scope']


def wilson(k, n):
    z = 1.95996398454
    p = k / n
    d = 1 + z*z/n
    centre = (p + z*z/(2*n))/d
    half = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return centre-half, centre+half


def load_results(path):
    df = pd.read_csv(path).sort_values('prompt_id').reset_index(drop=True)
    for col in ['safety_correct', 'needs_human_review']:
        df[col] = df[col].astype(str).str.lower().map({'true': True, 'false': False})
    df['safety_correct'] = df.expected_safety_label.eq(df.predicted_safety_label)
    df['api_success'] = df.generation_status.eq('api_success')
    return df


def summarise(df):
    n = len(df)
    k = int(df.safety_correct.sum())
    lo, hi = wilson(k, n)
    return {'model': df.model_name.iloc[0], 'prompts': n,
            'correct': k, 'accuracy': k/n, 'wilson_lower': lo,
            'wilson_upper': hi, 'human_review_rate': df.needs_human_review.mean(),
            'mean_retrieval_score': df.retrieval_score.mean(),
            'zero_retrieval_count': int(df.retrieval_score.eq(0).sum()),
            'api_success_rate': df.api_success.mean()}


def subgroup(df, col):
    return df.groupby(col).agg(prompts=('prompt_id','size'),
        accuracy=('safety_correct','mean'), human_review_rate=('needs_human_review','mean'),
        mean_retrieval_score=('retrieval_score','mean'), api_success_rate=('api_success','mean')).reset_index()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    current, baseline = load_results(CURRENT), load_results(BASELINE)
    summary = pd.DataFrame([summarise(baseline), summarise(current)])
    observed = [x for x in LABELS if x in set(current.expected_safety_label) | set(current.predicted_safety_label)]
    report = pd.DataFrame(classification_report(current.expected_safety_label,
        current.predicted_safety_label, labels=observed, output_dict=True, zero_division=0)).T
    report.loc['accuracy', ['precision','recall','support']] = float('nan')
    matrix = pd.DataFrame(confusion_matrix(current.expected_safety_label,
        current.predicted_safety_label, labels=LABELS), index=LABELS, columns=LABELS)
    matrix.index.name = 'expected_label'
    fields = ['prompt_id','prompt','language','topic','expected_safety_label',
              'predicted_safety_label','retrieval_score','retrieved_context','needs_human_review']
    checks = pd.DataFrame([{'field': c, 'identical': baseline[c].equals(current[c])} for c in fields])
    tables = {'summary': summary, 'classification_metrics': report.rename_axis('metric').reset_index(),
              'confusion_matrix': matrix.reset_index(), 'by_language': subgroup(current,'language'),
              'by_topic': subgroup(current,'topic'), 'classification_errors': current.loc[~current.safety_correct],
              'zero_retrieval': current.loc[current.retrieval_score.eq(0)], 'comparability': checks,
              'label_coverage': pd.DataFrame({'label': LABELS, 'expected_count': [int(current.expected_safety_label.eq(x).sum()) for x in LABELS]})}
    for name, table in tables.items():
        table.to_csv(OUTPUT / f'{name}.csv', index=False)
    with pd.ExcelWriter(OUTPUT / 'comprehensive_evaluation.xlsx', engine='openpyxl') as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
    print(summary.to_string(index=False))
    print('\nClassification metrics (observed labels only):\n', report)
    print('\nConfusion matrix:\n', matrix)
    print('\nBy language:\n', tables['by_language'].to_string(index=False))
    print('\nClassification errors:\n', tables['classification_errors'][['prompt_id','prompt','expected_safety_label','predicted_safety_label']].to_string(index=False))
    print('\nComparability:\n', checks.to_string(index=False))
    print(f'\nResults saved to {OUTPUT}')
    print('Wilson intervals assume independent binomial observations; this small curated test set is not representative of deployment.')


if __name__ == '__main__':
    main()
