"""Export existing collection JSON records to CSV; never train or alter source artifacts."""
import csv
import json
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

# Historical exporter. Run from the original collection directory containing harvest/.
BASE=Path.cwd()
FAMILIES=('gru','lstm','kda','selective_ssm','transformer')
summary=[]; qualification=[]; transmission=[]
for family in FAMILIES:
    harvest=BASE/'harvest'/family
    prep=harvest/'root-00'/('r2-data-gru-pilot' if family=='gru' else f'r2-data-{family}-prep')
    artifact=prep/'runs'/f'pilot-prep-{family}'/f'pilot-prep-{family}'/'seed-5000/artifacts'
    qs=json.loads((artifact/f'qualification-{family}.json').read_text())
    cells=Counter(json.loads(line).get('cell') for line in (artifact/'rows.jsonl').read_text().splitlines())
    failed=[]
    for seed, q in qs.items():
        e,t=q['thetaE'],q['theta1']
        if not e['competent'] or not t['headroom']: failed.append(int(seed))
        qualification.append(dict(family=family,seed=seed,teacher_competent=e['competent'],student_headroom=t['headroom'],teacher_clean_nll=e['clean_nll'],teacher_L4_exact=e['L4_exact'],teacher_L8_exact=e['L8_exact'],student_L4_nll=t['L4_nll'],student_L8_nll=t['L8_nll']))
    identified=harvest/'root-02'/f'r2-data-{family}-identify'/'pilot/identification'/family
    rows=identified/'rows.jsonl'
    producers=[]; errors=[]
    if rows.is_file():
        for line in rows.read_text().splitlines():
            try: r=json.loads(line)
            except json.JSONDecodeError: continue  # live copy may end at an incomplete line
            if r.get('cell')=='producer_failed': errors.append(r['id']); continue
            if r.get('cell')!='producer': continue
            producers.append(r['id'])
            for period, data in r.get('switching',{}).get('periods',{}).items():
                for scenario, observed in data['info_observed'].items():
                    forecast=data['info_forecast'][scenario]
                    row=dict(family=family,seed=r['seed'],producer=r['id'],period=period,scenario=scenario,predicted_bits=forecast['bits'],observed_bits=observed['bits'],observed_se=observed.get('se'),prediction_accepted=data.get('acceptance',{}).get(scenario,{}).get('accept'),forecast_sha256=r['switching']['forecast_sha256'])
                    for i,(p,o) in enumerate(zip(forecast['layer_bits'],observed['layer_bits'])):
                        row[f'predicted_layer_{i}_bits']=p; row[f'observed_layer_{i}_bits']=o
                    transmission.append(row)
    summary.append(dict(family=family,pilot_seeds=list(map(int,qs)),saved_preparation_stops=cells['prep_stop'],saved_world_teacher_stops=cells['world_teacher_stop'],failed_qualification_seeds=failed,identified_producers=producers,failed_identification_producers=errors,preparation_artifacts=str(artifact),identification_artifacts=str(identified),scientific_permutation_metrics='deferred',confirmatory=False))
recovered_path=BASE/'recovered-gru-switching.json'
if recovered_path.is_file():
    recovered=json.loads(recovered_path.read_text())
    for seed,record in recovered['by_seed'].items():
        for period,data in record['periods'].items():
            for scenario,observed in data['info_observed'].items():
                forecast=data['info_forecast'][scenario]
                row=dict(family='gru',seed=int(seed),producer=record['id'],period=period,scenario=scenario,predicted_bits=forecast['bits'],observed_bits=observed['bits'],observed_se=observed.get('se'),prediction_accepted=None,forecast_sha256=record['forecast_sha256'])
                for i,(p,o) in enumerate(zip(forecast['layer_bits'],observed['layer_bits'])):
                    row[f'predicted_layer_{i}_bits']=p; row[f'observed_layer_{i}_bits']=o
                transmission.append(row)
    summary[0]['recovered_saved_information_producers']=len(recovered['by_seed'])
    summary[0]['recovered_saved_information_file']=str(recovered_path)
quals={(r['family'],str(r['seed'])):r['teacher_competent'] and r['student_headroom'] for r in qualification}
for row in transmission:
    row['qualification_passed']=quals[(row['family'],str(row['seed']))]
    row['collection_status']='partial original identification; existing saved values recovered' if row['family']=='gru' else 'producer summary collected'
for name,rows in [('teacher-qualification.csv',qualification),('transmission.csv',transmission)]:
    if rows:
        with (BASE/name).open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
report=dict(generated_utc=datetime.now(timezone.utc).isoformat(),scope='actual pilot data, incomplete campaign; no confirmation or global qualification',families=summary,transmission_rows=len(transmission),qualification_rows=len(qualification))
(BASE/'data-index.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'qualification_rows':len(qualification),'transmission_rows':len(transmission),'identified_producers':{s['family']:len(s['identified_producers']) for s in summary}}))
