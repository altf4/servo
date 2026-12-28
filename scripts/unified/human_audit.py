"""Check retrieved training evidence and summarize active GPU telemetry."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import statistics

from assets import check, load, sha, write


def telemetry(paths, rows):
    spans = [(r['started'], r['ended']) for r in rows]
    samples = []
    for path in paths:
        with (path/'telemetry.csv').open() as stream:
            samples.extend(r for r in csv.DictReader(stream) if r['phase']=='sample'
                           and any(t0 <= float(r['unix_s']) <= t1 for t0,t1 in spans))
    check(samples,'missing training telemetry')
    summary = {}
    for k in ('gpu_util_pct','gpu_power_w','gpu_memory_used_mib','gpu_temperature_c',
              'cpu_cores','memory_anon_bytes'):
        values = [float(r[k]) for r in samples if r[k]]
        if values:
            summary[k] = dict(mean=statistics.mean(values), peak=max(values), count=len(values))
    return summary


def audit(paths):
    run = paths[-1]
    done = load(run/'finished.json')
    pilot = done['probe']
    check((run/'exit').read_text().strip()=='0' and done['rounds']==0 and
          ('Verified cleanup '+(run/'scratch').read_text().strip()) in (run/'log').read_text(),
          'unclean phase')
    models = run/'pilot' if pilot else run.parent/'imitation'
    lock = load(models/'lock.json')
    check(sha(models/'lock.json')==done['lock'] and lock['mode']=='human imitation only'
          and lock['settings']['seed']==42 and lock['settings']['epochs']==10,
          'different initialization protocol')
    starts = lock['starting']
    check(starts['identical_actors'] and set(starts['identical_BC'])==
          {'actor','value','family','copies','hand'},'unmatched initial predictions')
    report = dict(probe=pilot, phases=[p.name for p in paths], lock=done['lock'], arms={})
    rows = []
    for a in 'ABC':
        folder = models/a
        epochs = [load(folder/f'epoch-{i:02}/complete.json') for i in range(1,done['epochs']+1)]
        for i,r in enumerate(epochs,1):
            check(r['arm']==a and r['round']==0 and r['epoch']==i and r['lock']==done['lock']
                  and r['budget']==r['steps'] and r['ended']>r['started']
                  and r['value_per_view']==lock['values']['rows'][0],'missing epoch or invalid data budget')
            if not pilot:
                check(r['steps']==38404 and r['policy']['samples']==9533366 and
                      r['histories']==2372696 and r['development']['policy']['samples']>0,
                      'incomplete human epoch')
            if a!='A':
                check(all(r['gradients'][0][k]['trunk']>0 for k in ('actor','value','reader')),
                      'missing task gradient')
        rows.extend(epochs)
        model = load(folder/'round-00/complete.json')
        check(model['player']==load(folder/'round-00/model/receipt.json') and
              model['digest']==epochs[-1]['digest'] and model['arm']==a and model['round']==0 and
              model['values']['visible']['n']==lock['values']['rows'][1], 'wrong final model')
        report['arms'][a] = dict(digest=model['digest'], parameters=starts['arms'][a]['unique_parameters'],
            parity=model['parity']['max_abs'], temperature=model['temperature'],
            decisions=sum(r['policy']['samples'] for r in epochs),
            histories=sum(r['histories'] for r in epochs),
            outcomes=sum(r['value_per_view'] for r in epochs))
        if not pilot:
            evaluation = folder/'evaluation'
            test = load(evaluation/'complete.json')
            check(test['model']==sha(folder/'round-00/model/receipt.json') and
                  test['table']==sha(evaluation/'test.npz') and
                  test['policy']['samples']==1206632 and test['dev_policy']['samples']==1209272 and
                  test['value']['n']==lock['values']['rows'][2] and test['prefixes']==301678,
                  'incomplete test or development scores')
            check(all(sha(evaluation/'reader'/k)==v for k,v in test['native_files'].items()) and
                  load(evaluation/'reader/report.json')['manifest_sha256']==model['player']['manifest'],
                  'changed native evaluation')
    if pilot:
        benchmark = load(run/'parallel.json')
        concurrent = benchmark['concurrent']['epochs']
        check(benchmark['equal_weights'] and [r['digest'] for r in rows]==
              [r['digest'] for r in concurrent], 'concurrent and serial weights differ')
        report.update(serial=telemetry(paths,rows),speedup=benchmark['speedup'])
        rows = concurrent
    else:
        check(done['epochs']==10 and len(rows)==30,'incomplete training')
    report['training'] = telemetry(paths,rows)
    # Count overlapping workers once and omit pauses, startup, development
    # scoring and interrupted passes that did not produce a checkpoint.
    wall = end = 0.
    for r in sorted(rows, key=lambda e:e['started']):
        wall += max(0., r['ended']-max(end,r['started']))
        end = max(end,r['ended'])
    report.update(training_seconds=wall, elapsed_with_pauses=end-min(r['started'] for r in rows),
                  decisions_per_second=sum(r['policy']['samples'] for r in rows)/wall)
    return report


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phases',type=Path,nargs='+')
    args=parser.parse_args()
    result=audit(args.phases)
    write(args.phases[-1]/'audit.json',result)
    print('Verified', result['phases'],result['decisions_per_second'], result['training']['gpu_util_pct'])
